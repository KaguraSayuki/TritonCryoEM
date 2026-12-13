"""Backward-compatible alias for the packaged Cryo-EM kernel implementation."""
import sys as _sys
from triton_cryoem import _kernels_impl as _impl
from triton_cryoem._kernels_impl import *  # noqa: F401,F403
from triton_cryoem._kernels_impl import _ctf_at, _prepare_ctf  # noqa: F401

# Preserve private helpers, shared caches, and legacy module monkeypatches.
_sys.modules[__name__] = _impl
