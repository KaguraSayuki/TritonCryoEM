"""Reproduce the EMPIAR-10335 4 px experiment, from polished stacks to FSC."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from . import paths

STAGES = ("prepare", "p1", "p2", "p3", "post")
PACKAGE = "benchmarks.cryoem.repro10335"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Experiment workspace on a local SSD")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--source", type=Path, help="EMPIAR 10335/data with run_data.star and Polish/")
    source.add_argument("--download", action="store_true", help="Fetch the public particle stacks and STAR")
    parser.add_argument("--from-step", choices=STAGES, default="prepare", help="Start at a fresh stage")
    parser.add_argument("--through", choices=STAGES, default="post", help="Finish after this stage")
    parser.add_argument("--plan", action="store_true", help="Show commands without writing or computing")
    args = parser.parse_args(argv)
    if STAGES.index(args.from_step) > STAGES.index(args.through):
        parser.error("--through must be at or after --from-step")
    if args.from_step == "prepare" and not (args.download or args.source):
        parser.error("Preparation needs --source or --download")
    if args.from_step != "prepare" and (args.download or args.source):
        parser.error("--source and --download apply only to preparation")
    args.data = args.data.expanduser().resolve()
    if args.source:
        args.source = args.source.expanduser().resolve()
    return args


def commands(args):
    for step in STAGES[STAGES.index(args.from_step) : STAGES.index(args.through) + 1]:
        module = "benchmarks.cryoem.pf10335_inputs" if step == "prepare" else f"{PACKAGE}.{step}"
        cmd = [sys.executable, "-m", module, "--data", str(args.data)]
        if step == "prepare":
            cmd += ["--download"] if args.download else ["--source", str(args.source)]
        yield step, cmd


def run(args):
    dirs = paths(args.data)
    plan = list(commands(args))
    if args.plan:
        for step, cmd in plan:
            print(step, json.dumps(cmd, ensure_ascii=False))
            print("  ->", dirs[step])
        return
    if not __debug__:
        raise RuntimeError("Run without -O to keep the numerical checks enabled")
    for step, _ in plan:
        if dirs[step].exists():
            raise FileExistsError(f"{dirs[step]} already exists. Choose a fresh stage or workspace.")
    if any(stage in ("p1", "p2", "p3") for stage, _ in plan):
        import torch

        if not torch.version.hip or not torch.cuda.is_available():
            raise RuntimeError("This benchmark requires ROCm PyTorch with an accessible GPU")
        arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
        if arch != "gfx1201":
            raise RuntimeError(f"The benchmark's WMMA path requires gfx1201, found {arch}")
    root = args.data
    root.mkdir(parents=True, exist_ok=True)
    env = dict(
        os.environ,
        TRITON_CRYOEM_DATA=str(root),
        TQDM_DISABLE="1",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONIOENCODING="utf-8",
        PYTHONUNBUFFERED="1",
    )
    env.setdefault("TRITON_CACHE_DIR", str(root / "triton-cache"))
    env.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
    env.setdefault("HIP_LAUNCH_BLOCKING", "0")
    env.setdefault("AMD_SERIALIZE_KERNEL", "0")
    env.setdefault("AMD_SERIALIZE_COPY", "0")
    if os.name == "nt" and "CC" not in env:
        tcc = Path(sys.prefix) / "Lib/site-packages/triton/runtime/tcc/tcc.exe"
        if tcc.is_file():
            env["CC"] = str(tcc)
    for step, cmd in plan:
        transcript = root / f"{step}.txt"
        print(f"Running {step}  {transcript}", flush=True)
        start = time.monotonic()
        with transcript.open("a", encoding="utf-8") as output:
            proc = subprocess.run(cmd, env=env, stdout=output, stderr=subprocess.STDOUT)
        if proc.returncode:
            raise SystemExit(f"{step} failed ({proc.returncode}). See {transcript}")
        print(f"Finished {step} in {time.monotonic() - start:.1f} s", flush=True)
    if plan[-1][0] == "post":
        print(dirs["post"] / "j3_native_masked.mrc")
        print(dirs["post"] / "summary.json")


if __name__ == "__main__":
    run(parse_args())
