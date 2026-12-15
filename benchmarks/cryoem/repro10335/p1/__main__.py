"""Run the 600-step EMPIAR-10335 Phase 1 benchmark on prepared jittered images."""

import argparse
import os
from pathlib import Path
import sys

from . import JITTER, RUN, load_inputs
from .. import guard_evaluation


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="Root containing inputs/")
    parser.add_argument("--check-only", action="store_true",
                        help="Check input shapes, types and noise curves without a GPU")
    args = parser.parse_args(argv)
    root = args.data.expanduser().resolve()
    source = root / JITTER / "jittered"
    output = root / RUN
    if not args.check_only and output.exists():
        parser.error(f"Refusing to replace {output}. Choose a fresh work directory.")
    if not args.check_only:
        if not __debug__:
            parser.error("Run without -O to keep the numerical checks enabled")
        sys.addaudithook(guard_evaluation)
    arrays = load_inputs(source)
    if args.check_only:
        print(f"Phase 1 inputs OK: {len(arrays[0])} particles, box 128, Q49, 600 steps")
        return

    # The shared blind guard captures the data root when imported.
    os.environ["TRITON_CRYOEM_DATA"] = str(root)
    os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
    os.environ.setdefault("HIP_LAUNCH_BLOCKING", "0")
    os.environ.setdefault("AMD_SERIALIZE_KERNEL", "0")
    os.environ.setdefault("AMD_SERIALIZE_COPY", "0")

    from .runner import run
    run(source, output, arrays)


if __name__ == "__main__":
    main()
