"""Keep the exit status of one vLLM run and export it in /metrics of the next run.

Docker clears a container's exit code when it restarts the container, and the guest keeps no
container output. Without this record, nobody can tell why the container exited.

Three parts:
- Recorder: `python3 -I -m kimi_exit_record vllm serve ...`. It runs vLLM as a child, relays
  SIGTERM and SIGINT, writes RECORD_DIR/last-exit when the child ends, and exits with the child's
  status. RECORD_DIR is a Docker volume, so the file stays when Docker restarts the container.
- Notes: vLLM calls `note_*` when an engine process or a worker process dies. Each call writes one
  small file to the recorder's scratch directory.
- Metrics: vLLM calls `register_metrics` once at start. It exports the record of the last run as
  gauges.

Only range-checked integers are stored and exported: /metrics leaves the guest, and text from vLLM
can hold user data. Every function that vLLM calls catches its own errors, because a failure here
must not change serving.

Standard library only. `prometheus_client` is imported in `register_metrics`, where vLLM has it.
"""

import os
import re
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time

RECORD_DIR = "/var/lib/kimi-exit"
RECORD_NAME = "last-exit"
SCRATCH_ENV = "KIMI_EXIT_SCRATCH"
METRIC_PREFIX = "kimi_last_exit_"
MAX_BYTES = 512

# Key: (lowest value, highest value, metric help). The key is also the metric name suffix.
FIELDS = {
    "code": (0, 255, "Exit status of the vLLM API process. 128 + signal number after a signal."),
    "signal": (0, 64, "Signal that ended the vLLM API process. 0 for none."),
    "stop_signal": (0, 64, "Last signal that was relayed to vLLM before the exit. 0 for none."),
    "time_seconds": (0, 4102444800, "Unix time of the exit."),
    "oom_kills": (0, 2**31 - 1, "Processes of the container that the OOM killer killed."),
    "engine_code": (0, 255, "Exit status of the engine process. 128 + signal after a signal."),
    "engine_signal": (0, 64, "Signal that ended the engine process. 0 for none."),
    "engine_dead_message": (1, 1, "1 when the engine reported a fatal error to the API process."),
    "worker_code": (0, 255, "Exit status of the first worker process that died."),
    "worker_signal": (0, 64, "Signal that ended the first worker process that died. 0 for none."),
}
REQUIRED = ("code", "signal", "time_seconds")
# Scratch file name: the keys it must hold.
NOTES = {
    "engine": ("engine_code", "engine_signal"),
    "worker": ("worker_code", "worker_signal"),
    "dead": ("engine_dead_message",),
}
OOM_FILES = ("/sys/fs/cgroup/memory.events", "/sys/fs/cgroup/memory/memory.oom_control")

_LINE = re.compile(rb"([a-z_]{1,32}) (0|[1-9][0-9]{0,9})\n")
_OOM_LINE = re.compile(rb"^oom_kill ([0-9]{1,10})$", re.MULTILINE)


def parse(data: bytes, keys) -> dict[str, int] | None:
    """Return the integers in `data`. Return None when one byte is not as expected."""
    if len(data) > MAX_BYTES:
        return None
    values: dict[str, int] = {}
    position = 0
    while position < len(data):
        match = _LINE.match(data, position)
        if match is None:
            return None
        key, value = match[1].decode("ascii"), int(match[2])
        if key not in keys or key in values:
            return None
        if not FIELDS[key][0] <= value <= FIELDS[key][1]:
            return None
        values[key] = value
        position = match.end()
    return values


def parse_record(data: bytes) -> dict[str, int] | None:
    values = parse(data, FIELDS)
    if values is None or any(key not in values for key in REQUIRED):
        return None
    return values


def _serialize(values: dict[str, int]) -> bytes:
    return "".join(f"{key} {value}\n" for key, value in values.items()).encode("ascii")


def _read(path: str) -> bytes:
    # O_NONBLOCK and the file type check: a FIFO or a device at this path must not block the caller.
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise OSError("not a regular file")
        return os.read(fd, MAX_BYTES + 1)
    finally:
        os.close(fd)


def _write(directory: str, name: str, data: bytes) -> None:
    """Replace `directory/name` in one step: a reader sees the old file or the complete new file."""
    temporary = os.path.join(directory, f"{name}.{os.getpid()}.tmp")
    try:
        os.unlink(temporary)
    except FileNotFoundError:
        pass
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC, 0o600)
    try:
        os.write(fd, data)
        os.fsync(fd)
    finally:
        os.close(fd)
    os.replace(temporary, os.path.join(directory, name))


def _warn(what: str, error: Exception) -> None:
    # The class name only: the text of an error can hold a path or user data.
    try:
        print(f"kimi_exit_record: {what}: {type(error).__name__}", file=sys.stderr, flush=True)
    except Exception:
        pass


def _status(exitcode: int) -> tuple[int, int]:
    """Exit status and signal of a `Popen` or `multiprocessing` exit code, where -N is signal N."""
    signal_number = -exitcode if exitcode < 0 else 0
    return (128 + signal_number if signal_number else exitcode), signal_number


# Notes.


def _note(name: str, values: dict[str, int]) -> None:
    scratch = os.environ.get(SCRATCH_ENV)
    if not scratch:
        return
    data = _serialize(values)
    if parse(data, NOTES[name]) is not None:
        _write(scratch, name, data)


def note_engine_exit(pid: int) -> None:
    """Note how the child process `pid` ended. Never raises.

    WNOWAIT: vLLM's own shutdown must stay the only reaper of the engine process.
    """
    try:
        info = os.waitid(os.P_PID, pid, os.WEXITED | os.WNOWAIT | os.WNOHANG)
        if info is None:
            return
        exited = info.si_code == os.CLD_EXITED
        code, signal_number = _status(info.si_status if exited else -info.si_status)
        _note("engine", {"engine_code": code, "engine_signal": signal_number})
    except Exception as error:
        _warn("no engine note", error)


def note_exit_code(kind: str, exitcode) -> None:
    """Note a `multiprocessing` exit code. `kind`: engine or worker. Never raises."""
    try:
        if kind not in ("engine", "worker") or type(exitcode) is not int:
            return
        code, signal_number = _status(exitcode)
        _note(kind, {f"{kind}_code": code, f"{kind}_signal": signal_number})
    except Exception as error:
        _warn("no exit code note", error)


def note_engine_dead() -> None:
    """Note that the engine reported a fatal error to the API process. Never raises."""
    try:
        _note("dead", {"engine_dead_message": 1})
    except Exception as error:
        _warn("no engine dead note", error)


# Metrics.

_registered = False


def last_exit() -> dict[str, int] | None:
    """The record of the last run, as the recorder passed it to this run. None when there is none."""
    scratch = os.environ.get(SCRATCH_ENV)
    if not scratch:
        return None
    try:
        return parse_record(_read(os.path.join(scratch, RECORD_NAME)))
    except FileNotFoundError:
        return None


def register_metrics(registry) -> None:
    """Export the record of the last run as gauges in `registry`. Never raises.

    With no valid record, it exports no series.
    """
    global _registered
    try:
        if _registered:
            return
        _registered = True
        values = last_exit()
        if not values:
            return
        from prometheus_client.core import GaugeMetricFamily

        class LastExit:
            def collect(self):
                for key, value in values.items():
                    yield GaugeMetricFamily(METRIC_PREFIX + key, FIELDS[key][2], value=value)

        registry.register(LastExit())
    except Exception as error:
        _warn("no metrics", error)


# Recorder.


def _oom_kills() -> int | None:
    for path in OOM_FILES:
        try:
            with open(path, "rb") as file:
                match = _OOM_LINE.search(file.read(4096))
        except OSError:
            continue
        if match is not None:
            return int(match[1])
    return None


def _take_last_record(record_dir: str, scratch: str | None) -> None:
    """Move the record of the last run to the scratch directory. Delete all of `record_dir`'s content.

    The volume is empty before vLLM starts. An exit that writes no record, for example a SIGKILL
    of the container, then shows no values in place of the values of an older exit. And the
    volume is the only place that a container restart does not clear, so nothing else stays in it.
    """
    try:
        values = parse_record(_read(os.path.join(record_dir, RECORD_NAME)))
    except OSError:
        values = None
    try:
        with os.scandir(record_dir) as entries:
            for entry in entries:
                if entry.is_dir(follow_symlinks=False):
                    shutil.rmtree(entry.path, ignore_errors=True)
                else:
                    os.unlink(entry.path)
    except OSError as error:
        _warn("the volume is not empty", error)
    if scratch and values:
        _write(scratch, RECORD_NAME, _serialize(values))


def _write_record(record_dir: str, scratch: str | None, returncode: int, stop_signal: int) -> None:
    code, signal_number = _status(returncode)
    values = {
        "code": code,
        "signal": signal_number,
        "stop_signal": stop_signal,
        "time_seconds": int(time.time()),
    }
    oom_kills = _oom_kills()
    if oom_kills is not None and oom_kills <= FIELDS["oom_kills"][1]:
        values["oom_kills"] = oom_kills
    if scratch:
        for name, keys in NOTES.items():
            try:
                note = parse(_read(os.path.join(scratch, name)), keys)
            except OSError:
                continue
            if note is not None and len(note) == len(keys):
                values.update(note)
    data = _serialize(values)
    # The recorder writes only what the reader accepts.
    if parse_record(data) is None:
        return
    _write(record_dir, RECORD_NAME, data)
    fd = os.open(record_dir, os.O_RDONLY | os.O_CLOEXEC)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def main(argv: list[str], record_dir: str = RECORD_DIR) -> int:
    if not argv:
        print("usage: python3 -I -m kimi_exit_record COMMAND [ARGUMENT ...]", file=sys.stderr)
        return 2

    scratch = None
    try:
        scratch = tempfile.mkdtemp(prefix="kimi-exit-")
        _take_last_record(record_dir, scratch)
    except Exception as error:
        _warn("no record of the last run", error)

    environment = dict(os.environ)
    environment.pop(SCRATCH_ENV, None)
    if scratch:
        environment[SCRATCH_ENV] = scratch

    child = None
    early: list[int] = []
    stop_signal = 0

    def relay(signal_number, _frame):
        nonlocal stop_signal
        stop_signal = signal_number
        if child is None:
            early.append(signal_number)
            return
        try:
            child.send_signal(signal_number)
        except OSError:
            pass

    for signal_number in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signal_number, relay)

    try:
        child = subprocess.Popen(argv, env=environment)
    except OSError as error:
        _warn("the command did not start", error)
        return 127
    for signal_number in early:
        child.send_signal(signal_number)
    returncode = child.wait()

    try:
        _write_record(record_dir, scratch, returncode, stop_signal)
    except Exception as error:
        _warn("no record", error)
    if scratch:
        shutil.rmtree(scratch, ignore_errors=True)
    return _status(returncode)[0]


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
