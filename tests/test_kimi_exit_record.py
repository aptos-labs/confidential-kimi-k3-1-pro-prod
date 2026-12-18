"""Tests of patches/kimi_exit_record.py. Standard library only.

Run:  python3 -m unittest discover -s tests -v
"""

import os
import signal
import subprocess
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest import mock

PATCHES = str(Path(__file__).resolve().parent.parent / "patches")
sys.path.insert(0, PATCHES)

import kimi_exit_record as ker  # noqa: E402

IMPORT = f"import sys; sys.path.insert(0, {PATCHES!r}); import kimi_exit_record as ker; "
RECORDER = IMPORT + "raise SystemExit(ker.main(sys.argv[2:], record_dir=sys.argv[1]))"


def child(code: str) -> list[str]:
    """A child command that runs `code` with kimi_exit_record imported as `ker`."""
    return [sys.executable, "-I", "-c", IMPORT + code]


class RecorderCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.volume = self.root / "volume"
        self.volume.mkdir()
        self.scratch_parent = self.root / "tmp"
        self.scratch_parent.mkdir()
        self.record = self.volume / ker.RECORD_NAME

    def start(self, command: list[str], volume: Path | None = None) -> subprocess.Popen:
        environment = dict(os.environ, TMPDIR=str(self.scratch_parent))
        environment.pop(ker.SCRATCH_ENV, None)
        process = subprocess.Popen(
            [sys.executable, "-I", "-c", RECORDER, str(volume or self.volume), *command],
            env=environment,
        )
        self.addCleanup(process.wait)
        self.addCleanup(lambda: process.poll() is None and process.kill())
        return process

    def run_recorder(self, command: list[str], volume: Path | None = None) -> int:
        return self.start(command, volume).wait(timeout=30)

    def read_record(self) -> dict[str, int]:
        values = ker.parse_record(self.record.read_bytes())
        self.assertIsNotNone(values, self.record.read_bytes())
        return values

    def wait_for(self, path: Path) -> None:
        deadline = time.monotonic() + 30
        while not path.exists():
            self.assertLess(time.monotonic(), deadline, f"{path} did not appear")
            time.sleep(0.02)


class RecorderTest(RecorderCase):
    def test_normal_exit(self):
        before = int(time.time())
        self.assertEqual(self.run_recorder(child("raise SystemExit(3)")), 3)
        values = self.read_record()
        self.assertEqual(values["code"], 3)
        self.assertEqual(values["signal"], 0)
        self.assertEqual(values["stop_signal"], 0)
        self.assertGreaterEqual(values["time_seconds"], before)
        self.assertLessEqual(values["time_seconds"], int(time.time()))
        for key in values:
            self.assertFalse(key.startswith(("engine", "worker")), key)

    def test_exit_zero(self):
        self.assertEqual(self.run_recorder(child("pass")), 0)
        self.assertEqual(self.read_record()["code"], 0)

    def test_child_killed_by_signal(self):
        code = "import os, signal; os.kill(os.getpid(), signal.SIGKILL)"
        self.assertEqual(self.run_recorder(child(code)), 128 + signal.SIGKILL)
        values = self.read_record()
        self.assertEqual(values["code"], 128 + signal.SIGKILL)
        self.assertEqual(values["signal"], signal.SIGKILL)
        self.assertEqual(values["stop_signal"], 0)

    def test_sigterm_relay_to_a_child_that_handles_it(self):
        ready = self.root / "ready"
        code = (
            "import signal, time, pathlib\n"
            "def stop(*_): raise SystemExit(5)\n"
            "signal.signal(signal.SIGTERM, stop)\n"
            f"pathlib.Path({str(ready)!r}).touch()\n"
            "time.sleep(60)\n"
        )
        recorder = self.start(child(code))
        self.wait_for(ready)
        recorder.send_signal(signal.SIGTERM)
        self.assertEqual(recorder.wait(timeout=30), 5)
        values = self.read_record()
        self.assertEqual((values["code"], values["signal"]), (5, 0))
        self.assertEqual(values["stop_signal"], signal.SIGTERM)

    def test_sigint_relay_to_a_child_that_dies_of_it(self):
        ready = self.root / "ready"
        code = (
            "import signal, time, pathlib\n"
            "signal.signal(signal.SIGINT, signal.SIG_DFL)\n"
            f"pathlib.Path({str(ready)!r}).touch()\n"
            "time.sleep(60)\n"
        )
        recorder = self.start(child(code))
        self.wait_for(ready)
        recorder.send_signal(signal.SIGINT)
        self.assertEqual(recorder.wait(timeout=30), 128 + signal.SIGINT)
        values = self.read_record()
        self.assertEqual((values["code"], values["signal"]), (128 + signal.SIGINT, signal.SIGINT))
        self.assertEqual(values["stop_signal"], signal.SIGINT)

    def test_arguments_reach_the_child(self):
        out = self.root / "argv"
        command = [
            sys.executable,
            "-I",
            "-c",
            f"import sys, pathlib; pathlib.Path({str(out)!r}).write_text(repr(sys.argv[1:]))",
            "serve",
            "--port",
            "8001",
            "--host",
            "127.0.0.1",
            "--port",
            "18001",
        ]
        self.assertEqual(self.run_recorder(command), 0)
        self.assertEqual(
            out.read_text(), repr(["serve", "--port", "8001", "--host", "127.0.0.1", "--port", "18001"])
        )

    def test_notes_go_into_the_record(self):
        code = (
            "ker.note_exit_code('worker', -11); ker.note_exit_code('engine', 1); "
            "ker.note_engine_dead(); raise SystemExit(1)"
        )
        self.assertEqual(self.run_recorder(child(code)), 1)
        values = self.read_record()
        self.assertEqual((values["worker_code"], values["worker_signal"]), (139, 11))
        self.assertEqual((values["engine_code"], values["engine_signal"]), (1, 0))
        self.assertEqual(values["engine_dead_message"], 1)

    def test_malformed_note_is_ignored(self):
        bad_notes = {
            "text": b"engine_code 1\nengine_signal 0\nCUDA error: user prompt\n",
            "out of range": b"engine_code 999\nengine_signal 0\n",
            "wrong key": b"code 1\nsignal 0\n",
            "one key only": b"engine_code 1\n",
            "binary": bytes(range(256)),
            "too long": b"engine_code 1\n" * 100,
        }
        for name, data in bad_notes.items():
            with self.subTest(name):
                code = (
                    "import os, pathlib\n"
                    f"pathlib.Path(os.environ[ker.SCRATCH_ENV], 'engine').write_bytes({data!r})\n"
                    "ker.note_exit_code('worker', 2)\n"
                    "raise SystemExit(4)\n"
                )
                self.assertEqual(self.run_recorder(child(code)), 4)
                values = self.read_record()
                self.assertEqual(values["code"], 4)
                self.assertEqual(values["worker_code"], 2)
                self.assertNotIn("engine_code", values)
                self.assertNotIn("engine_signal", values)
                self.assertNotIn(b"CUDA", self.record.read_bytes())

    def test_record_holds_integer_lines_only(self):
        self.run_recorder(child("ker.note_exit_code('worker', -9); raise SystemExit(1)"))
        for line in self.record.read_bytes().split(b"\n")[:-1]:
            self.assertRegex(line, rb"^[a-z_]+ [0-9]+$")

    def test_no_volume_does_not_stop_the_child(self):
        out = self.root / "ran"
        code = f"import pathlib; pathlib.Path({str(out)!r}).touch(); raise SystemExit(6)"
        self.assertEqual(self.run_recorder(child(code), volume=self.root / "absent"), 6)
        self.assertTrue(out.exists())

    def test_volume_path_is_a_file(self):
        not_a_directory = self.root / "file"
        not_a_directory.write_text("x")
        self.assertEqual(self.run_recorder(child("raise SystemExit(6)"), volume=not_a_directory), 6)
        self.assertEqual(not_a_directory.read_text(), "x")

    @unittest.skipIf(os.geteuid() == 0, "root writes to a read-only directory")
    def test_read_only_volume_does_not_stop_the_child(self):
        self.volume.chmod(0o500)
        self.addCleanup(self.volume.chmod, 0o700)
        self.assertEqual(self.run_recorder(child("raise SystemExit(6)")), 6)
        self.assertEqual(list(self.volume.iterdir()), [])

    def test_command_that_does_not_start(self):
        self.assertEqual(self.run_recorder([str(self.root / "no-such-command")]), 127)
        self.assertFalse(self.record.exists())

    def test_no_command(self):
        self.assertEqual(self.run_recorder([]), 2)

    def test_scratch_directory_is_removed(self):
        self.run_recorder(child("pass"))
        self.assertEqual(list(self.scratch_parent.iterdir()), [])

    def test_child_does_not_get_an_outer_scratch_variable(self):
        out = self.root / "scratch"
        code = f"import os, pathlib; pathlib.Path({str(out)!r}).write_text(os.environ[ker.SCRATCH_ENV])"
        with mock.patch.dict(os.environ, {ker.SCRATCH_ENV: "/outer"}):
            environment = dict(os.environ, TMPDIR=str(self.scratch_parent))
            status = subprocess.run(
                [sys.executable, "-I", "-c", RECORDER, str(self.volume), *child(code)],
                env=environment,
                timeout=30,
            ).returncode
        self.assertEqual(status, 0)
        self.assertTrue(out.read_text().startswith(str(self.scratch_parent)))


class LastRecordTest(RecorderCase):
    """The record of one run reaches the next run once, and only when it is valid."""

    def seen_by_child(self) -> str:
        out = self.root / "seen"
        code = (
            "import os, pathlib\n"
            f"volume = pathlib.Path({str(self.volume)!r})\n"
            f"pathlib.Path({str(out)!r}).write_text(repr((ker.last_exit(), sorted(os.listdir(volume)))))\n"
        )
        self.assertEqual(self.run_recorder(child(code)), 0)
        return out.read_text()

    def test_next_run_gets_the_record_and_the_volume_is_empty_meanwhile(self):
        self.run_recorder(child("ker.note_exit_code('worker', -9); raise SystemExit(3)"))
        first = self.read_record()
        self.assertEqual(self.seen_by_child(), repr((first, [])))
        # The second run ended with status 0, and its record replaced the first one.
        self.assertEqual(self.read_record()["code"], 0)
        self.assertNotIn("worker_code", self.read_record())

    def test_no_record(self):
        self.assertEqual(self.seen_by_child(), repr((None, [])))

    def test_malformed_record_is_ignored_and_removed(self):
        bad_records = {
            "text": b"code 1\nsignal 0\ntime_seconds 5\nTraceback: user prompt\n",
            "out of range": b"code 256\nsignal 0\ntime_seconds 5\n",
            "missing required key": b"code 1\nsignal 0\n",
            "empty": b"",
            "binary": bytes(range(256)),
            "too long": b"code 1\nsignal 0\ntime_seconds 5\n" + b"oom_kills 1\n" * 100,
        }
        for name, data in bad_records.items():
            with self.subTest(name):
                self.record.write_bytes(data)
                self.assertEqual(self.seen_by_child(), repr((None, [])))

    def test_symlink_is_not_followed(self):
        target = self.root / "target"
        target.write_bytes(b"code 1\nsignal 0\ntime_seconds 5\n")
        self.record.symlink_to(target)
        self.assertEqual(self.seen_by_child(), repr((None, [])))
        self.assertEqual(target.read_bytes(), b"code 1\nsignal 0\ntime_seconds 5\n")

    def test_fifo_does_not_block(self):
        os.mkfifo(self.record)
        self.assertEqual(self.seen_by_child(), repr((None, [])))

    def test_everything_else_in_the_volume_is_removed(self):
        outside = self.root / "outside"
        outside.mkdir()
        (outside / "keep").write_text("x")
        (self.volume / (ker.RECORD_NAME + ".123.tmp")).write_bytes(b"code 1\n")
        (self.volume / "planted").write_bytes(b"#!/bin/sh\n")
        (self.volume / "directory" / "deeper").mkdir(parents=True)
        (self.volume / "directory" / "deeper" / "file").write_text("x")
        (self.volume / "link-to-directory").symlink_to(outside)
        self.record.write_bytes(b"code 3\nsignal 0\ntime_seconds 5\n")
        expected = {"code": 3, "signal": 0, "time_seconds": 5}
        self.assertEqual(self.seen_by_child(), repr((expected, [])))
        self.assertEqual((outside / "keep").read_text(), "x")

    def test_killed_recorder_leaves_no_old_record(self):
        self.record.write_bytes(b"code 3\nsignal 0\ntime_seconds 5\n")
        ready = self.root / "ready"
        pid_file = self.root / "pid"
        code = (
            "import os, time, pathlib\n"
            f"pathlib.Path({str(pid_file)!r}).write_text(str(os.getpid()))\n"
            f"pathlib.Path({str(ready)!r}).touch()\n"
            "time.sleep(60)\n"
        )
        recorder = self.start(child(code))
        self.wait_for(ready)
        self.assertFalse(self.record.exists())
        recorder.kill()
        recorder.wait(timeout=30)
        os.kill(int(pid_file.read_text()), signal.SIGKILL)
        self.assertFalse(self.record.exists())


class ScratchFailureTest(RecorderCase):
    def test_no_scratch_directory(self):
        """The child runs and the record is written when the scratch directory cannot be made."""
        handlers = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGINT)}
        self.addCleanup(lambda: [signal.signal(s, h) for s, h in handlers.items()])
        out = self.root / "env"
        code = (
            "import os, pathlib; "
            f"pathlib.Path({str(out)!r}).write_text(repr(ker.SCRATCH_ENV in os.environ)); "
            "ker.note_exit_code('worker', -9); raise SystemExit(7)"
        )
        with (
            mock.patch.object(ker.tempfile, "mkdtemp", side_effect=OSError("no space")),
            mock.patch.object(ker, "_warn"),
            # A scratch variable from outside the recorder must not reach the child.
            mock.patch.dict(os.environ, {ker.SCRATCH_ENV: str(self.root)}),
        ):
            self.assertEqual(ker.main(child(code), record_dir=str(self.volume)), 7)
        self.assertEqual(out.read_text(), "False")
        values = self.read_record()
        self.assertEqual(values["code"], 7)
        self.assertNotIn("worker_code", values)


class ParseTest(unittest.TestCase):
    GOOD = b"code 137\nsignal 9\nstop_signal 0\ntime_seconds 1797550435\noom_kills 1\n"

    def test_valid_record(self):
        self.assertEqual(
            ker.parse_record(self.GOOD),
            {"code": 137, "signal": 9, "stop_signal": 0, "time_seconds": 1797550435, "oom_kills": 1},
        )

    def test_every_key_at_its_limits(self):
        for key, (low, high, _help) in ker.FIELDS.items():
            for value in (low, high):
                self.assertEqual(ker.parse(f"{key} {value}\n".encode(), ker.FIELDS), {key: value})
            self.assertIsNone(ker.parse(f"{key} {high + 1}\n".encode(), ker.FIELDS))
            if low > 0:
                self.assertIsNone(ker.parse(f"{key} {low - 1}\n".encode(), ker.FIELDS))

    def test_longest_valid_record_fits_in_one_read(self):
        """`_read` returns MAX_BYTES + 1 bytes at most, so a cut file must never parse as valid."""
        longest = "".join(f"{key} {high}\n" for key, (_low, high, _help) in ker.FIELDS.items())
        self.assertIsNotNone(ker.parse_record(longest.encode()))
        self.assertLess(len(longest), ker.MAX_BYTES)
        self.assertIsNone(ker.parse(b"code 1\n" * 74, ker.FIELDS))

    def test_malformed_input_gives_none(self):
        bad = {
            "unknown key": b"secret 1\n",
            "duplicate key": b"code 1\ncode 1\n",
            "negative": b"code -1\n",
            "leading zero": b"code 01\n",
            "plus sign": b"code +1\n",
            "float": b"code 1.0\n",
            "hex": b"code 0x1\n",
            "no final newline": b"code 1",
            "empty line": b"code 1\n\n",
            "two spaces": b"code  1\n",
            "tab": b"code\t1\n",
            "trailing space": b"code 1 \n",
            "carriage return": b"code 1\r\n",
            "leading space": b" code 1\n",
            "text after": b"code 1\nRuntimeError: prompt text\n",
            "text before": b"hello\ncode 1\n",
            "upper case": b"CODE 1\n",
            "non-ASCII": "code 1\ncodé 1\n".encode(),
            "non-ASCII digit": "code ١\n".encode(),
            "NUL": b"code 1\n\x00",
            "eleven digits": b"time_seconds 10000000000\n",
            "too long": b"code 1\n" + b"\n" * ker.MAX_BYTES,
        }
        for name, data in bad.items():
            with self.subTest(name):
                self.assertIsNone(ker.parse(data, ker.FIELDS))
                self.assertIsNone(ker.parse_record(self.GOOD + data))

    def test_record_needs_the_required_keys(self):
        self.assertIsNone(ker.parse_record(b""))
        self.assertIsNone(ker.parse_record(b"oom_kills 1\n"))
        for key in ker.REQUIRED:
            lines = [line for line in self.GOOD.splitlines(True) if not line.startswith(key.encode())]
            self.assertIsNone(ker.parse_record(b"".join(lines)), key)

    def test_keys_limit_what_a_note_can_hold(self):
        self.assertIsNone(ker.parse(b"code 1\n", ker.NOTES["engine"]))
        self.assertEqual(
            ker.parse(b"engine_code 1\nengine_signal 0\n", ker.NOTES["engine"]),
            {"engine_code": 1, "engine_signal": 0},
        )

    def test_metric_names_are_plain(self):
        for key in ker.FIELDS:
            self.assertRegex(ker.METRIC_PREFIX + key, r"^[a-z_]+$")
        for keys in ker.NOTES.values():
            for key in keys:
                self.assertIn(key, ker.FIELDS)


class ScratchCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.scratch = Path(self.tmp.name)
        patcher = mock.patch.dict(os.environ, {ker.SCRATCH_ENV: str(self.scratch)})
        patcher.start()
        self.addCleanup(patcher.stop)
        warn = mock.patch.object(ker, "_warn")
        self.warn = warn.start()
        self.addCleanup(warn.stop)

    def files(self) -> dict[str, bytes]:
        return {path.name: path.read_bytes() for path in self.scratch.iterdir()}


class NoteTest(ScratchCase):
    def fork(self, action) -> int:
        pid = os.fork()
        if pid == 0:
            try:
                action()
            finally:
                os._exit(99)
        return pid

    def wait_without_reaping(self, pid: int) -> None:
        os.waitid(os.P_PID, pid, os.WEXITED | os.WNOWAIT)

    def test_engine_exit_status_and_no_reap(self):
        pid = self.fork(lambda: os._exit(7))
        self.wait_without_reaping(pid)
        ker.note_engine_exit(pid)
        self.assertEqual(self.files(), {"engine": b"engine_code 7\nengine_signal 0\n"})
        # The child is still there for vLLM's own shutdown to reap.
        reaped, status = os.waitpid(pid, 0)
        self.assertEqual((reaped, os.waitstatus_to_exitcode(status)), (pid, 7))
        self.warn.assert_not_called()

    def test_engine_killed_by_signal(self):
        pid = self.fork(lambda: os.kill(os.getpid(), signal.SIGKILL))
        self.wait_without_reaping(pid)
        ker.note_engine_exit(pid)
        self.assertEqual(self.files(), {"engine": b"engine_code 137\nengine_signal 9\n"})
        self.assertEqual(os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]), -signal.SIGKILL)

    def test_engine_still_running(self):
        pid = self.fork(lambda: time.sleep(60))
        self.addCleanup(os.waitpid, pid, 0)
        self.addCleanup(os.kill, pid, signal.SIGKILL)
        ker.note_engine_exit(pid)
        self.assertEqual(self.files(), {})

    def test_engine_pid_that_is_not_a_child(self):
        ker.note_engine_exit(1)
        ker.note_engine_exit("not a pid")
        ker.note_engine_exit(None)
        self.assertEqual(self.files(), {})

    def test_exit_codes(self):
        ker.note_exit_code("worker", -signal.SIGSEGV)
        self.assertEqual(self.files()["worker"], b"worker_code 139\nworker_signal 11\n")
        ker.note_exit_code("worker", 1)
        self.assertEqual(self.files()["worker"], b"worker_code 1\nworker_signal 0\n")
        ker.note_exit_code("engine", 0)
        self.assertEqual(self.files()["engine"], b"engine_code 0\nengine_signal 0\n")

    def test_values_that_are_not_exit_codes_write_nothing(self):
        for kind, value in [
            ("worker", None),
            ("worker", True),
            ("worker", "1"),
            ("worker", 1.0),
            ("worker", 256),
            ("worker", -65),
            ("worker", 10**30),
            ("other", 1),
            ("dead", 1),
            ("../x", 1),
        ]:
            ker.note_exit_code(kind, value)
        self.assertEqual(self.files(), {})

    def test_engine_dead(self):
        ker.note_engine_dead()
        self.assertEqual(self.files(), {"dead": b"engine_dead_message 1\n"})

    def test_no_scratch_variable(self):
        with mock.patch.dict(os.environ):
            del os.environ[ker.SCRATCH_ENV]
            ker.note_exit_code("worker", 1)
            ker.note_engine_dead()
        self.assertEqual(self.files(), {})
        self.warn.assert_not_called()

    def test_hooks_never_raise(self):
        """vLLM calls the hooks in the threads that handle a dead engine. An error must stay here."""
        pid = self.fork(lambda: os._exit(1))
        self.wait_without_reaping(pid)
        self.addCleanup(os.waitpid, pid, 0)
        (self.scratch / ker.RECORD_NAME).write_bytes(b"code 1\nsignal 0\ntime_seconds 5\n")
        for target in ("_write", "_serialize", "parse", "_read"):
            with (
                self.subTest(target),
                mock.patch.object(ker, target, side_effect=RuntimeError("bug")),
                mock.patch.object(ker, "_registered", False),
            ):
                ker.note_engine_exit(pid)
                ker.note_exit_code("worker", -9)
                ker.note_engine_dead()
                ker.register_metrics(mock.Mock())

    def test_scratch_directory_is_gone(self):
        with mock.patch.dict(os.environ, {ker.SCRATCH_ENV: str(self.scratch / "absent")}):
            ker.note_exit_code("worker", 1)
            ker.note_engine_dead()
        self.assertEqual(self.warn.call_count, 2)


class FakeGauge:
    def __init__(self, name, documentation, value):
        self.name, self.documentation, self.value = name, documentation, value


class FakeRegistry:
    def __init__(self):
        self.collectors = []

    def register(self, collector):
        self.collectors.append(collector)

    def samples(self) -> dict[str, int]:
        return {g.name: g.value for collector in self.collectors for g in collector.collect()}


class MetricsTest(ScratchCase):
    def setUp(self):
        super().setUp()
        core = types.ModuleType("prometheus_client.core")
        core.GaugeMetricFamily = FakeGauge
        package = types.ModuleType("prometheus_client")
        package.core = core
        modules = mock.patch.dict(sys.modules, {"prometheus_client": package, "prometheus_client.core": core})
        modules.start()
        self.addCleanup(modules.stop)
        registered = mock.patch.object(ker, "_registered", False)
        registered.start()
        self.addCleanup(registered.stop)
        self.registry = FakeRegistry()

    def test_gauges(self):
        (self.scratch / ker.RECORD_NAME).write_bytes(
            b"code 137\nsignal 9\nstop_signal 0\ntime_seconds 1797550435\nworker_code 139\nworker_signal 11\n"
        )
        ker.register_metrics(self.registry)
        self.assertEqual(
            self.registry.samples(),
            {
                "kimi_last_exit_code": 137,
                "kimi_last_exit_signal": 9,
                "kimi_last_exit_stop_signal": 0,
                "kimi_last_exit_time_seconds": 1797550435,
                "kimi_last_exit_worker_code": 139,
                "kimi_last_exit_worker_signal": 11,
            },
        )
        self.warn.assert_not_called()

    def test_second_call_registers_nothing(self):
        (self.scratch / ker.RECORD_NAME).write_bytes(b"code 1\nsignal 0\ntime_seconds 5\n")
        ker.register_metrics(self.registry)
        ker.register_metrics(self.registry)
        self.assertEqual(len(self.registry.collectors), 1)

    def test_no_record_gives_no_metric(self):
        ker.register_metrics(self.registry)
        self.assertEqual(self.registry.collectors, [])
        self.warn.assert_not_called()

    def test_no_scratch_variable_gives_no_metric(self):
        with mock.patch.dict(os.environ):
            del os.environ[ker.SCRATCH_ENV]
            ker.register_metrics(self.registry)
        self.assertEqual(self.registry.collectors, [])

    def test_malformed_record_gives_no_metric(self):
        for data in (
            b"code 1\nsignal 0\ntime_seconds 5\nprompt: hello\n",
            b"code 999\nsignal 0\ntime_seconds 5\n",
            b"code 1\n",
            b"",
        ):
            with self.subTest(data), mock.patch.object(ker, "_registered", False):
                (self.scratch / ker.RECORD_NAME).write_bytes(data)
                ker.register_metrics(self.registry)
                self.assertEqual(self.registry.collectors, [])

    def test_symlink_gives_no_metric(self):
        target = self.scratch / "target"
        target.write_bytes(b"code 1\nsignal 0\ntime_seconds 5\n")
        (self.scratch / ker.RECORD_NAME).symlink_to(target)
        ker.register_metrics(self.registry)
        self.assertEqual(self.registry.collectors, [])

    def test_registry_error_does_not_raise(self):
        (self.scratch / ker.RECORD_NAME).write_bytes(b"code 1\nsignal 0\ntime_seconds 5\n")
        self.registry.register = mock.Mock(side_effect=ValueError("Duplicated timeseries"))
        ker.register_metrics(self.registry)
        self.warn.assert_called_once()

    def test_missing_prometheus_client_does_not_raise(self):
        (self.scratch / ker.RECORD_NAME).write_bytes(b"code 1\nsignal 0\ntime_seconds 5\n")
        with mock.patch.dict(sys.modules, {"prometheus_client": None, "prometheus_client.core": None}):
            ker.register_metrics(self.registry)
        self.assertEqual(self.registry.collectors, [])
        self.warn.assert_called_once()


class RealPrometheusTest(ScratchCase):
    def test_exposition_text(self):
        try:
            import prometheus_client
        except ImportError:
            self.skipTest("prometheus_client is not installed")
        (self.scratch / ker.RECORD_NAME).write_bytes(b"code 137\nsignal 9\ntime_seconds 5\n")
        registry = prometheus_client.CollectorRegistry(auto_describe=True)
        with mock.patch.object(ker, "_registered", False):
            ker.register_metrics(registry)
        text = prometheus_client.generate_latest(registry).decode()
        self.assertIn("kimi_last_exit_code 137.0\n", text)
        self.assertIn("kimi_last_exit_signal 9.0\n", text)


class WarnTest(unittest.TestCase):
    def test_warning_has_the_class_name_and_not_the_text(self):
        with mock.patch.object(sys, "stderr") as stderr:
            ker._warn("no record", OSError("/secret/path: user text"))
        written = "".join(call.args[0] for call in stderr.write.call_args_list)
        self.assertIn("OSError", written)
        self.assertNotIn("secret", written)


if __name__ == "__main__":
    unittest.main()
