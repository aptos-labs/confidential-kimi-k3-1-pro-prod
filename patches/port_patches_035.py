"""Port the confidential-computing patches for Kimi K3.1 Pro onto vLLM v0.35.0.

Method: exact string replacement, a hash check of every source file first, and a failure when an
anchor does not occur exactly once.

Edit groups:
- tail-fusion-env: envs.py and latent_moe_runner.py. Add VLLM_KIMI_K3_LATENT_MOE_TAIL_FUSION
  (default 1). Tail fusion runs only when it is 1. Tail fusion maps NVLS multicast memory, and
  multi-GPU CC has none.
- tail-fusion-fallback: latent_moe_runner.py. Probe NVLS multicast on every TP rank and use the
  default path when a rank has none. Same logic as vLLM PR #65664, which is not in v0.35.0.
- flashinfer-allreduce-gate: latent_moe_runner.py. The fused all-reduce + RMSNorm runs only when
  VLLM_ALLREDUCE_USE_FLASHINFER=1.
- mamba-block-size: scheduler.py. Prefill chunks end on the recurrent-state block size, not on
  cache_config.block_size. Rewritten for v0.35.0: KVCacheGroup has block_size and manager_config
  there, not kv_cache_spec.
- kda-warmup-zero: kda.py. Zero the KDA output when a warmup step has no attention metadata.
- d2h-thread-device: conf_compute_utils.py. The device-to-host copy thread selects the worker's
  GPU first. A new thread starts on device 0, and v0.35.0 switches back to device 0 when the thread
  leaves its stream block. That creates a device 0 context in every TP rank: 698 MiB each under
  CC, 4.9 GiB on GPU 0 with 8 ranks. GPU 0 then runs out of memory at 32 streams.
- exit-record: engine/utils.py, core_client.py, multiproc_executor.py and instrumentator/metrics.py.
  Call kimi_exit_record (a file of this directory, which the Dockerfile installs) when an engine
  process or a worker process dies, and export the record of the last run in /metrics. The calls
  pass integers only, and kimi_exit_record catches its own errors.
- uva-env (only with --with uva-env): envs.py and platform_utils.py. Add VLLM_DISABLE_UVA.
  v0.35.0 already disables UVA under CC (VLLM_CONFIDENTIAL_COMPUTE), so this only keeps the old
  variable name meaningful.

Run inside the image:  python3 port_patches_035.py
Test a source tree:    python3 port_patches_035.py --check DIR   (reads only, changes nothing)
"""

import argparse
import hashlib
import sysconfig
from pathlib import Path

VERSION = "v0.35.0"

ORIGINAL_SHA256 = {
    "envs.py": "991a87d8b37aa28be30925be2aa3300119ce2c2da09ff5c17b658d3beb1ce605",
    "utils/platform_utils.py": "19ddb21f8c7e21b07a23a55cc7aaf2dab87ee903671d050ae18d1de35c8ca1a3",
    "models/kimi_k3/nvidia/latent_moe_runner.py": "8ac25d3a494e85c5ca8f986c2771ae921ed4fb685b160e4f1cea98a2d502b995",
    "v1/core/sched/scheduler.py": "8a16b4f3f01c341efb5944aaf35dc62a7d97eb7394fa81e28cb52ddb69ef548b",
    "models/kimi_k3/nvidia/kda.py": "f1858ba1839f2e349dfe608a985acddbeed458d830c962443af0610dce883d63",
    "v1/conf_compute_utils.py": "63147d0c349538b67439b8c9d0984e3ddfa411dceca7a3ea376167aa46feeebe",
    "v1/engine/utils.py": "f653951f2ad7f84b43147ae886aebcdc274bc10dbe4c18374faf6a42c5f2313f",
    "v1/engine/core_client.py": "94a7f54a3ed0e4a7e0ac406c885b2c896547efab8f88148c55e13fbc9372e173",
    "v1/executor/multiproc_executor.py": "db7a098805c586c9f1c06c939bb919d1804010b501177997e9d74dba9a47bbf9",
    "entrypoints/serve/instrumentator/metrics.py": "b351fdb9124a781655fa43048d642784519e900917db3e4166e4a00e2a0e39bd",
}

ENVS_TYPE_ANCHOR = "    VLLM_ROCM_FP8_MFMA_PAGE_ATTN: bool = False\n"
ENVS_DICT_ANCHOR = (
    "    # Whether to use FlashInfer allreduce\n"
    '    "VLLM_ALLREDUCE_USE_FLASHINFER": lambda: bool(\n'
)
RUNNER = "models/kimi_k3/nvidia/latent_moe_runner.py"
TAIL_INIT_ANCHOR = (
    "        if self.enable_k3_latent_moe_tail_fusion and use_fused_path:\n"
    "            vllm_config = get_current_vllm_config()\n"
)
SHARED_PREFIX_ANCHOR = (
    "        self.mamba_shared_prefix_checkpoint = (\n"
    "            self.mamba_partial_cache_hit\n"
    "            and self.kv_cache_manager.mamba_shared_prefix_checkpoint\n"
    "        )\n"
)

# Every replacement keeps its anchor text, so two groups can share one anchor.
EDITS = {
    "tail-fusion-env": {
        "envs.py": [
            (
                ENVS_TYPE_ANCHOR,
                ENVS_TYPE_ANCHOR + "    VLLM_KIMI_K3_LATENT_MOE_TAIL_FUSION: bool = True\n",
            ),
            (
                ENVS_DICT_ANCHOR,
                '    "VLLM_KIMI_K3_LATENT_MOE_TAIL_FUSION": lambda: bool(\n'
                '        int(os.getenv("VLLM_KIMI_K3_LATENT_MOE_TAIL_FUSION", "1"))\n'
                "    ),\n" + ENVS_DICT_ANCHOR,
            ),
        ],
        RUNNER: [
            (
                "        self.enable_k3_latent_moe_tail_fusion = (\n"
                "            current_platform.is_cuda()\n",
                "        self.enable_k3_latent_moe_tail_fusion = (\n"
                "            envs.VLLM_KIMI_K3_LATENT_MOE_TAIL_FUSION\n"
                "            and current_platform.is_cuda()\n",
            ),
        ],
    },
    "tail-fusion-fallback": {
        RUNNER: [
            (
                "logger = init_logger(__name__)\n\n\nclass LatentTailTier(IntEnum):\n",
                "logger = init_logger(__name__)\n"
                "\n"
                "\n"
                "def _tp_group_has_multicast_support() -> bool:\n"
                '    """Whether every TP rank can allocate NVLS multicast memory.\n'
                "\n"
                "    Collective over the TP CPU group: every rank must call it.\n"
                '    """\n'
                "    from vllm.distributed.device_communicators.custom_all_reduce import (\n"
                "        _all_ranks_true,\n"
                "        _has_local_multicast_support,\n"
                "    )\n"
                "\n"
                "    device = torch.device(\n"
                "        current_platform.device_type, torch.accelerator.current_device_index()\n"
                "    )\n"
                "    return _all_ranks_true(\n"
                "        get_tp_group().cpu_group, _has_local_multicast_support(device)\n"
                "    )\n"
                "\n"
                "\n"
                "class LatentTailTier(IntEnum):\n",
            ),
            (
                TAIL_INIT_ANCHOR,
                "        if (\n"
                "            self.enable_k3_latent_moe_tail_fusion\n"
                "            and use_fused_path\n"
                "            and not _tp_group_has_multicast_support()\n"
                "        ):\n"
                "            logger.warning_once(\n"
                '                "K3 latent-MoE tail fusion needs NVLS multicast memory on "\n'
                '                "every TP rank, and at least one rank has none. Falling "\n'
                '                "back to the default path."\n'
                "            )\n"
                "            self.enable_k3_latent_moe_tail_fusion = False\n"
                "\n" + TAIL_INIT_ANCHOR,
            ),
        ],
    },
    "flashinfer-allreduce-gate": {
        RUNNER: [
            (
                "        if flashinfer_trtllm_fused_allreduce_norm is not None:\n",
                "        if (\n"
                "            envs.VLLM_ALLREDUCE_USE_FLASHINFER\n"
                "            and flashinfer_trtllm_fused_allreduce_norm is not None\n"
                "        ):\n",
            ),
        ],
    },
    "mamba-block-size": {
        "v1/core/sched/scheduler.py": [
            (
                SHARED_PREFIX_ANCHOR,
                SHARED_PREFIX_ANCHOR + "\n"
                "        mamba_state_block_sizes = {\n"
                "            group.block_size\n"
                "            for group in kv_cache_config.kv_cache_groups\n"
                "            if isinstance(group.manager_config.params, MambaManager.Params)\n"
                "        }\n"
                "        assert len(mamba_state_block_sizes) <= 1, (\n"
                '            "Mamba prefill split requires one recurrent state block size"\n'
                "        )\n"
                "        self.mamba_state_block_size = next(\n"
                "            iter(mamba_state_block_sizes), self.cache_config.block_size\n"
                "        )\n",
            ),
            (
                "        block_size = self.cache_config.block_size\n"
                "        ckpt_block_size = (\n",
                "        block_size = self.mamba_state_block_size\n"
                "        ckpt_block_size = (\n",
            ),
        ],
    },
    "kda-warmup-zero": {
        "models/kimi_k3/nvidia/kda.py": [
            (
                "        if attn_metadata_raw is None:\n            return\n",
                "        if attn_metadata_raw is None:\n"
                "            core_attn_out.zero_()\n"
                "            return\n",
            ),
            (
                "        if attn_metadata_narrowed is None:\n            return\n",
                "        if attn_metadata_narrowed is None:\n"
                "            core_attn_out.zero_()\n"
                "            return\n",
            ),
        ],
    },
    "d2h-thread-device": {
        "v1/conf_compute_utils.py": [
            (
                "    def run() -> None:\n"
                "        # Sleep until the producer is done, so the host-synchronous copy only\n",
                "    def run() -> None:\n"
                "        # A new thread starts on device 0. Leaving the stream block below\n"
                "        # would switch back to it and create a device 0 context.\n"
                "        torch.cuda.set_device(src.device)\n"
                "        # Sleep until the producer is done, so the host-synchronous copy only\n",
            ),
        ],
    },
    "exit-record": {
        "v1/engine/utils.py": [
            ("import msgspec\nimport zmq\n", "import kimi_exit_record\nimport msgspec\nimport zmq\n"),
            (
                "                    self.failed_proc_name = proc.name\n",
                "                    self.failed_proc_name = proc.name\n"
                "                    kimi_exit_record.note_engine_exit(proc.pid)\n",
            ),
            (
                "                finished = launch.engine_manager.finished_procs()\n",
                "                finished = launch.engine_manager.finished_procs()\n"
                "                for exitcode in finished.values():\n"
                '                    kimi_exit_record.note_exit_code("engine", exitcode)\n',
            ),
        ],
        "v1/engine/core_client.py": [
            (
                "import msgspec\nimport msgspec.msgpack\n",
                "import kimi_exit_record\nimport msgspec\nimport msgspec.msgpack\n",
            ),
            (
                "        if len(frames) == 1 and (frames[0].buffer == EngineCoreProc.ENGINE_CORE_DEAD):\n"
                "            self.engine_dead = True\n",
                "        if len(frames) == 1 and (frames[0].buffer == EngineCoreProc.ENGINE_CORE_DEAD):\n"
                "            self.engine_dead = True\n"
                "            kimi_exit_record.note_engine_dead()\n",
            ),
        ],
        "v1/executor/multiproc_executor.py": [
            (
                "import cloudpickle\nimport torch\n",
                "import cloudpickle\nimport kimi_exit_record\nimport torch\n",
            ),
            (
                "            proc = next(h.proc for h in workers if h.proc.sentinel == died[0])\n",
                "            proc = next(h.proc for h in workers if h.proc.sentinel == died[0])\n"
                '            kimi_exit_record.note_exit_code("worker", proc.exitcode)\n',
            ),
        ],
        "entrypoints/serve/instrumentator/metrics.py": [
            (
                "import prometheus_client\nimport regex as re\n",
                "import kimi_exit_record\nimport prometheus_client\nimport regex as re\n",
            ),
            (
                "    registry = get_prometheus_registry()\n",
                "    registry = get_prometheus_registry()\n"
                "    kimi_exit_record.register_metrics(registry)\n",
            ),
        ],
    },
    "uva-env": {
        "envs.py": [
            (ENVS_TYPE_ANCHOR, ENVS_TYPE_ANCHOR + "    VLLM_DISABLE_UVA: bool = False\n"),
            (
                ENVS_DICT_ANCHOR,
                '    "VLLM_DISABLE_UVA": lambda: bool(int(os.getenv("VLLM_DISABLE_UVA", "0"))),\n'
                + ENVS_DICT_ANCHOR,
            ),
        ],
        "utils/platform_utils.py": [
            (
                "import regex as re\nimport torch\n",
                "import regex as re\nimport torch\n\nimport vllm.envs as envs\n",
            ),
            (
                '    """Check if Unified Virtual Addressing (UVA) is available."""\n'
                "    from vllm.platforms import current_platform\n",
                '    """Check if Unified Virtual Addressing (UVA) is available."""\n'
                "    if envs.VLLM_DISABLE_UVA:\n"
                "        return False\n"
                "    from vllm.platforms import current_platform\n",
            ),
        ],
    },
}

OPT_IN = {"uva-env"}


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def run(pkg: Path, groups: list[str], check: bool) -> int:
    failures = 0

    def fail(message: str) -> None:
        nonlocal failures
        if not check:
            raise SystemExit(message)
        failures += 1
        print("FAIL  ", message)

    def ok(message: str) -> None:
        if check:
            print("ok    ", message)

    originals: dict[str, str | None] = {}
    texts: dict[str, str] = {}
    for group in groups:
        for name, edits in EDITS[group].items():
            if name not in originals:
                path = pkg / name
                if not path.is_file():
                    originals[name] = None
                    fail(f"file is absent: {path}")
                else:
                    data = path.read_bytes()
                    if sha256(data) == ORIGINAL_SHA256[name]:
                        ok(f"hash    {name} is {VERSION}")
                    else:
                        fail(f"source differs from {VERSION}: {name} {sha256(data)}")
                    originals[name] = texts[name] = data.decode("utf-8")
            original = originals[name]
            for old, new in edits:
                label = f"[{group}] {name}: {old.strip().splitlines()[0][:60]!r}"
                if original is None:
                    fail(f"anchor not tested, file is absent {label}")
                    continue
                n = texts[name].count(old)
                if n != 1:
                    fail(f"anchor found {n} times {label}")
                    continue
                texts[name] = texts[name].replace(old, new)
                at = original[: original.index(old)].count("\n") + 1 if old in original else 0
                ok(f"anchor  line {at} {label}")

    for name, text in texts.items():
        try:
            compile(text, name, "exec")
        except SyntaxError as error:
            fail(f"patched text does not compile: {name}: {error}")
        else:
            ok(f"syntax  {name} compiles after the edits")

    if check:
        print(f"result: {failures} failure(s) in {pkg}. No file was changed.")
        return 1 if failures else 0
    for name, text in texts.items():
        (pkg / name).write_bytes(text.encode("utf-8"))
        print("patched", name, sha256(text.encode("utf-8")))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--check",
        metavar="DIR",
        type=Path,
        help="test every anchor of every group against a source tree (the directory that "
        "contains vllm/, or the vllm package directory itself) and change nothing",
    )
    parser.add_argument(
        "--pkg",
        metavar="DIR",
        type=Path,
        help="vllm package directory to patch (default: <platlib>/vllm of this interpreter)",
    )
    parser.add_argument("--skip", action="append", default=[], choices=sorted(EDITS))
    parser.add_argument(
        "--with", dest="extra", action="append", default=[], choices=sorted(OPT_IN)
    )
    args = parser.parse_args()

    if args.check is not None:
        root = args.check
        pkg = root / "vllm" if (root / "vllm" / "envs.py").is_file() else root
        return run(pkg, list(EDITS), check=True)

    pkg = args.pkg or Path(sysconfig.get_path("platlib")) / "vllm"
    groups = [
        group
        for group in EDITS
        if group not in args.skip and (group not in OPT_IN or group in args.extra)
    ]
    return run(pkg, groups, check=False)


if __name__ == "__main__":
    raise SystemExit(main())
