"""Single-batch checks against both the original reducer and direct FP64 residuals."""

import pytest
import torch

pytest.importorskip("triton")
from benchmarks.cryoem.benchmark_defocus_paired import make_case
from triton_cryoem import triton_refine_defocus_1d


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")


@pytest.mark.parametrize("offsets,mixed", [
    (None, False),
    ([150., 0., -350., -150., 350.], True),
    ([-200., 400., 200., -400.], False),
])
def test_sign_order_and_optics(offsets, mixed):
    args, ref = make_case(5, 32, offsets=offsets, mixed=mixed)
    baseline = triton_refine_defocus_1d(*args, chunk_size=3, method="baseline")
    torch.testing.assert_close(baseline.double(), ref, rtol=3e-5, atol=3e-4)
    for method in ("paired", "paired_shell"):
        out = triton_refine_defocus_1d(*args, chunk_size=3, method=method)
        torch.testing.assert_close(out.double(), ref, rtol=3e-5, atol=3e-4)
        torch.testing.assert_close(out, baseline, rtol=3e-6, atol=1e-4)
        torch.testing.assert_close(out.argmin(1), ref.argmin(1))


@pytest.mark.parametrize("offsets", [[-150., 0., 120.], [0.], [-75., 0., 75.]])
def test_shared_weights_and_nonpaired_fallback(offsets):
    args, _ = make_case(3, 32, offsets=offsets)
    args = (*args[:8], args[8][0], args[9])
    baseline = triton_refine_defocus_1d(*args, method="baseline")
    for method in ("paired", "paired_shell"):
        out = triton_refine_defocus_1d(*args, method=method)
        if offsets[-1] == 75.:
            torch.testing.assert_close(out, baseline, rtol=3e-6, atol=1e-4)
        else:
            torch.testing.assert_close(out, baseline, rtol=0, atol=0)
    with pytest.raises(ValueError, match="method"):
        triton_refine_defocus_1d(*args, method="unknown")
