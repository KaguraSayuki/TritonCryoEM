"""Tiled kernels for the compensated 128-point polar shift on gfx1201."""

import triton
import triton.language as tl


@triton.jit(do_not_specialize=['Q0'])
def _fold_tiles(F, W, O, S, N: tl.constexpr, R: tl.constexpr, A: tl.constexpr,
                Q0, WIDTH: tl.constexpr, TOTAL: tl.constexpr, CHUNK: tl.constexpr,
                H: tl.constexpr, BR: tl.constexpr, BH: tl.constexpr, DEST=None,
                REAL_FFT: tl.constexpr = False):
    # Keep adjacent harmonics of the same angular FFT on the same CU.
    n = tl.program_id(1)
    q = Q0 + n % WIDTH
    if DEST is not None:
        q = tl.load(DEST + n)
        if q < 0:
            return
    h = tl.program_id(0) * BH + tl.arange(0, BH)
    r = tl.arange(0, BR)
    stride: tl.constexpr = A // 2 + 1 if REAL_FFT else A
    pos = F + (n * R + r[:, None]) * (2 * stride)
    valid = (r[:, None] < R) & (h[None, :] < H)
    p = pos + h[None, :] * 2
    pr, pi = tl.load(p, valid, 0.), tl.load(p + 1, valid, 0.)
    w = tl.load(W + r, r < R, 0.)
    if REAL_FFT:
        real, imag = pr * w[:, None], -pi * w[:, None]
    else:
        m = pos + ((A - h[None, :]) % A) * 2
        nr, ni = tl.load(m, valid, 0.), tl.load(m + 1, valid, 0.)
        even = h[None, :] % 2 == 0
        real = tl.where(even, .5 * (pr + nr), .5 * (pi + ni)) * w[:, None]
        imag = tl.where(even, .5 * (ni - pi), .5 * (pr - nr)) * w[:, None]
    peak = tl.maximum(tl.max(tl.abs(real), 0), tl.max(tl.abs(imag), 0))
    scale = (peak.to(tl.int32, bitcast=True) & 0x7f800000).to(tl.float32, bitcast=True)
    scale = tl.where(peak == 0, 1., tl.maximum(scale / 16384., 1.1754943508222875e-38))
    real = (real / scale[None, :]).to(tl.float16)
    imag = (imag / scale[None, :]).to(tl.float16)
    base = (q // CHUNK) * CHUNK
    batch = N // WIDTH
    span = tl.minimum(CHUNK, TOTAL - base)
    row = base * batch * H + (h * batch + n // WIDTH) * span + (q - base)
    addr = O + row[None, :] * (2 * R) + r[:, None]
    tl.store(addr, tl.where(tl.abs(real) < 6.103515625e-5, 0., real), valid)
    tl.store(addr + R, tl.where(tl.abs(imag) < 6.103515625e-5, 0., imag), valid)
    # Empty harmonics must not inflate max_h(scale) for compressed outputs.
    tl.store(S + row, tl.where(peak == 0, 1.1754943508222875e-38, scale), h < H)
