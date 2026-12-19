"""Apple GPU entry point for the shared EMPIAR-10335 Phase 1 runner."""

from .run_portable import (
    _checkpoint as _checkpoint,
    _portable_screen as _portable_screen,
    check_step as check_step,
    main as _main,
    run as run,
)


def main():
    _main(metal_only=True)


if __name__ == "__main__":
    main()
