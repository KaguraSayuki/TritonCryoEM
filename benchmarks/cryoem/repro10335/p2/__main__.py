"""Run the six-pass D2 search for the 4 px EMPIAR-10335 experiment."""
import argparse
import os
from pathlib import Path
import sys

from . import Paths
from .. import guard_evaluation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Root containing blind/, inputs/ and phase1/")
    parser.add_argument("--symmetry", choices=("D2",), default="D2", help="Must match the Phase 1 verification")
    parser.add_argument("--check-only", action="store_true", help="Check input paths and D2 verification without GPU work")
    args = parser.parse_args()
    paths = Paths(args.data)
    os.environ["TRITON_CRYOEM_DATA"] = str(paths.root)
    sys.addaudithook(guard_evaluation)
    verification = paths.validate()
    if args.check_only:
        print(f"Phase 2 inputs found. Phase 1 verified D2 at step {verification['t']}.")
        return
    if not __debug__:
        parser.error("Run without -O to keep the numerical checks enabled")
    paths.require_fresh_output()
    # The fused driver reads TRITON_CRYOEM_DATA at import time.
    from ._run import run
    run(paths, verification)


if __name__ == "__main__":
    main()
