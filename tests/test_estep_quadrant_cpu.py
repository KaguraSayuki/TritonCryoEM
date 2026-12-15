"""Host-only validation of actual Triton row synthesis, selection and replay."""
import os

import numpy as np
import pytest

if os.environ.get("TRITON_INTERPRET") != "1":
    pytest.skip("requires a fresh CPU interpreter process", allow_module_level=True)

import torch
import triton
import triton.language as tl

from triton_cryoem import _polar_row_topk as rt
from triton_cryoem.polar_ring_fft import _polar_summary_reduce_kernel, _polar_split_reduce_kernel, PolarRingScorer


@pytest.fixture(autouse=True, scope="module")
def cpu_only():
    assert not torch.cuda.is_initialized()
    assert type(rt._row_stats).__name__ == "InterpretedFunction"
    yield
    assert not torch.cuda.is_initialized()


@triton.jit
def _scores(C, E, F, P, O, QUADRANT: tl.constexpr):
    rows = tl.program_id(0)*64 + tl.arange(0, 64)
    score = rt._synthesize(C, E, F, P, 0, rows, 0, 4, 64, 256, 256, .75,
                           True, 4, 1, False, QUADRANT)
    tl.store(O + rows[:, None]*256 + tl.arange(0, 256)[None, :], score)


def _basis():
    from types import SimpleNamespace
    # Exercise the scorer's actual basis, including the sign of the sine.
    g = SimpleNamespace(bandlimit=63, n_phi=256, coords=torch.empty(0))
    scorer = SimpleNamespace(grid=g)
    PolarRingScorer._prepare_synthesis_basis(scorer)
    return torch.nn.functional.pad(scorer._synthesis_basis.half(), (0, 0, 0, 1))


def _operands(c):
    val = torch.cat((c[..., 0], c[1:, :, 1], torch.zeros_like(c[:1, :, 0])), 0).T
    peak = val.abs().amax(dim=-1, keepdim=True)
    scale = torch.where(peak == 0, 1., torch.exp2(peak.log2().floor()-14).clamp_min(
        torch.finfo(torch.float32).tiny))
    return val, scale


def _relative(value, ref):
    return float((value.double() - ref).norm() / ref.norm())


def test_four_quadrants_vs_direct_sum():
    gen = torch.Generator().manual_seed(2112)
    c = torch.randn(64, 256, 2, generator=gen)
    c[:, :128] = 0.
    # Every harmonic separately, including the unused imaginary DC term.
    c[torch.arange(64), torch.arange(64), 0] = 1.
    c[torch.arange(64), 64+torch.arange(64), 1] = -1.
    c[:, 128:] *= torch.exp2(torch.linspace(-12., 12., 128))[None, :, None]
    f = _basis()
    e = torch.randn(64, 128, generator=gen)
    p = torch.tensor([0., -1., 2., .5])
    full = e.repeat(1, 2)
    old = torch.empty(256, 256)
    new = torch.empty_like(old)
    _scores[(4,)](c, full, f, p, old, False)
    _scores[(4,)](c, e, f, p, new, True)
    vals, scale = _operands(c)
    # First isolate FP32 reduction error at identical quantized operands.
    quantized = (vals/scale).half().double() * scale.double()
    k = 2*np.pi/256**2
    bias = p.double().repeat_interleave(64)[:, None]
    def score(cross):
        return (cross*k - full.double().repeat(4, 1)/2)/.75 + bias
    ref = score(quantized @ f.double())
    # Independent dense FP64 Fourier series before either FP16 rounding.
    h = torch.arange(64, dtype=torch.float64)[:, None]
    phase = h*(torch.arange(256, dtype=torch.float64)*(2*np.pi/256))
    basis = torch.cat((torch.ones_like(phase[:1]), 2*phase[1:].cos(),
                       -2*phase[1:].sin(), torch.zeros_like(phase[:1])))
    direct = score(vals.double() @ basis)
    print("angular relative L2 old/new, quantized", _relative(old, ref), _relative(new, ref),
          "unquantized", _relative(old, direct), _relative(new, direct))
    for out in old, new:
        torch.testing.assert_close(out.double(), ref, rtol=2e-5, atol=5e-6)
        assert _relative(out, direct) < 5e-4
    # Removing the energy term isolates the basis from multiply-add
    # contraction in the epilogue. A pure harmonic must then agree exactly.
    _scores[(4,)](c, full.zero_(), f, p, old, False)
    _scores[(4,)](c, e.zero_(), f, p, new, True)
    assert torch.equal(old[:128], new[:128])


@pytest.mark.parametrize("case", ["random", "ties", "near"])
def test_group_top16_and_lse(case):
    n, q, v, w, vlo, qlo, fullv = 2, 3, 256, 64, 256, 2, 768
    gen = torch.Generator().manual_seed(112)
    c = torch.randn(64, n*q*v, 2, generator=gen) * 1200
    e = torch.randn(n, v, 128, generator=gen)
    p = torch.randn(n, q+qlo, generator=gen)
    if case != "random":
        c.zero_()
        p.zero_()
        e.zero_()
        if case == "near":
            # Interleaved winners in several (q,view) groups with close scores.
            e[:, :, 0] = -1.
            e[:, 60:200:9, 0] -= 2**-21
            p[:, qlo+1] += 2**-23
    f = _basis()
    coeff = torch.view_as_complex(c).permute(1, 0).reshape(n, q, v, 64)
    z = torch.empty(n, q, v)
    # A partial tile has empty splits with LSE = log(0) = -inf.
    with np.errstate(divide="ignore"):
        top, ids, lse = rt.row_summary(coeff, e, f, .75, qlo, vlo, fullv, w, p, z, None, quadrant=True)
    vals, scale = _operands(c)
    ref = ((vals/scale).half().double() @ f.double()) * scale.double()
    ref = (ref.view(n, q, v, 256)*(2*np.pi/256**2) -
           .5*e.double().repeat(1, 1, 2)[:, None])/.75 + p[:, qlo:, None, None].double()
    expected = ref.flatten(1).argsort(dim=1, descending=True, stable=True)[:, :16]
    s = ref.flatten(1).gather(1, expected)
    global_ids = ((expected//(256*v)+qlo)*fullv+vlo)*256 + expected%(256*v)
    assert torch.equal(ids[:, 0].long(), global_ids)
    assert torch.isneginf(top[:, 1:]).all()
    assert (ids[:, 1:] == torch.iinfo(torch.int32).max).all()
    torch.testing.assert_close(top[:, 0].double(), s, rtol=2e-6, atol=2e-6)
    torch.testing.assert_close(z.double(), ref.logsumexp(-1), rtol=2e-6, atol=2e-6)
    grouped = ref.reshape(n, q, v//w, w, 256).logsumexp((1, 3, 4))
    torch.testing.assert_close(lse.double(), grouped, rtol=2e-6, atol=2e-6)


def test_compressed_zero_harmonics_preserve_weak_dc():
    from triton_cryoem.polar_ring_fft import _quadrant_coefficients
    from triton_cryoem._polar_shift_wmma_v2 import _fold_tiles

    # A placeholder scale of one on any inactive harmonic would round
    # the only nonzero product, 1/64, to zero after the block scaling.
    h, r, v = 64, 64, 2
    fft = torch.zeros(1,r,129,2)
    fft[0,0,0,0] = .125
    a = torch.empty(h,1,2*r,dtype=torch.float16)
    sa = torch.empty(h,1)
    _fold_tiles[(4,1)](fft,torch.ones(r),a,sa,1,r,256,0,1,1,1,h,r,16,REAL_FFT=True)
    # Same real DC in view 0, view 1 entirely zero.
    b = torch.zeros(h,r,2*v,dtype=torch.float16)
    b[:,:,0] = a[:,0,:r]
    sb = torch.full((h,v), torch.finfo(torch.float32).tiny)
    sb[:,0] = sa[:,0]
    dy = dict(packed=a,scale=sa,shape=(h,1,r))
    bank = dict(packed=b,scale=sb,compact=True,views=v)
    buf, ra, rb = _quadrant_coefficients(dy,bank,0,v,"fp16")
    result = buf.float()*(ra[:,None]*rb)[...,None]
    assert result[0,0,0,0] == 1/64 and result.count_nonzero() == 1


def test_compressed_radial_and_angular_replay():
    from triton_cryoem.polar_ring_fft import _quadrant_coefficients
    # Odd radial count, offset view slice, four genuinely different scales,
    # unused columns, and a close-to-maximal dot in the first row.
    gen = torch.Generator().manual_seed(452)
    h, n, q, r, v, vlo = 64, 2, 2, 9, 128, 3
    full = vlo+v+1
    a = torch.randint(-127, 128, (h,n*q,2*r), generator=gen).half()*128
    b = torch.randint(-127, 128, (h,r,2*full), generator=gen).half()*128
    a[0,0] = 32768.
    b[0,:,2*vlo] = 32768.
    b[0,:,2*vlo+1] = -32768.
    sa = torch.exp2(torch.randint(-13, -9, (h,n*q), generator=gen).float())
    sb = torch.exp2(torch.randint(-13, -9, (h,full), generator=gen).float())
    sa[0,0] = sb[0,vlo] = 2.**-10
    dy = dict(packed=a, scale=sa, shape=(h,n*q,r))
    bank = dict(packed=b, scale=sb, compact=True, views=full)
    packed, ra, rb = _quadrant_coefficients(dy, bank, vlo, vlo+v, "fp16")
    assert packed.isfinite().all() and packed.dtype == torch.float16
    x = torch.complex(a[...,:r].double(), a[...,r:].double()) * sa[...,None]
    y = torch.view_as_complex(b.double().reshape(h,r,full,2)) * sb[:,None,:]
    exact = torch.view_as_real(x @ y[:,:,vlo:vlo+v])
    scale = ra[None,:,None,None]*rb[None,None,:,None]
    torch.testing.assert_close(packed, (exact/scale).half(), rtol=0, atol=0)
    other, _, _ = _quadrant_coefficients(dy, bank, vlo, vlo+v, "fp16", shift_contiguous=True)
    assert torch.equal(other, packed.permute(0,2,3,1))
    c = packed.permute(1,2,0,3).reshape(n,q,v,h,2)
    f = _basis()
    e = torch.randn(n,v,128,generator=gen)
    z = torch.empty(n,q,v)
    with np.errstate(divide="ignore"):
        top, ids, lse = rt.row_summary(c, e, f, 1., 0, vlo, full, 64, None, z, None,
                                       quadrant=True, ra=ra, rb=rb)
    val, _ = _operands((packed*scale).reshape(h,-1,2))
    ref = (val.double() @ f.double()).reshape(n,q,v,256)*(2*np.pi/256**2)
    ref -= .5*e[:,None].repeat(1,1,1,2)
    values, idx = ref.flatten(1).topk(16)
    assert torch.equal(ids[:,0].long(), ((idx//(v*256))*full + vlo)*256 + idx%(v*256))
    torch.testing.assert_close(top[:,0].double(), values, rtol=2e-6, atol=2e-6)
    torch.testing.assert_close(z.double(), ref.logsumexp(3), rtol=2e-6, atol=2e-6)
    torch.testing.assert_close(lse.double(), ref.reshape(n,q,2,64,256).logsumexp((1,3,4)),
                               rtol=2e-6, atol=2e-6)


def test_physical_top16_across_sparse_logical_leaves():
    # Eight groups and eight shift shards. A split can see only sentinel
    # entries for Top-16 while all of its LSE leaves are valid.
    n, groups, shards = 1, 8, 8
    c = torch.zeros(64, n*groups*64, dtype=torch.complex64)
    coeff = c.T.reshape(n, 1, groups*64, 64)
    e = torch.zeros(n, groups*64, 128)
    top, ids, lse = rt.row_summary(coeff, e, _basis(), 1., 0, 0, groups*64, 64,
                                   None, None, None, quadrant=True)
    top = top.repeat_interleave(shards, dim=1)
    ids = ids.repeat_interleave(shards, dim=1)
    offset = torch.arange(shards).repeat(groups).view(1, -1, 1)*groups*64*256
    ids = torch.where(top.isfinite(), ids + offset, ids).int()
    lse = lse.repeat_interleave(shards, dim=1)
    ps = torch.empty(1, 8, 16)
    pi = torch.empty_like(ps, dtype=torch.int32)
    pz = torch.empty(1, 8)
    _polar_split_reduce_kernel[(1, 8)](top, ids, lse, ps, pi, pz, 64, 16, 16, 8, 8, 256, 16)
    winners = torch.empty(1, 16, dtype=torch.int64)
    total = torch.empty(1, dtype=torch.float64)
    _polar_summary_reduce_kernel[(1,)](ps, pi, pz, torch.empty(1, 16), winners, total,
                                       128, 8, 16, 128, 8)
    assert torch.equal(winners[0], torch.arange(16))
    assert abs(total.item()-np.log(groups*64*shards*256)) < 2e-6


@pytest.mark.parametrize("q", [1, 49])
def test_conditional_shift_replay(q):
    from benchmarks.cryoem.jitter4.conditional import _quadrant_shifts
    gen = torch.Generator().manual_seed(142)
    b, v, keep = 2, 5, 16
    c = torch.randn(64, b*q*v, 2, generator=gen)*1200
    e = torch.randn(b, v, 128, generator=gen)
    p = torch.randn(b, q, generator=gen).log_softmax(1)
    f = _basis()
    logits = torch.empty(b, q, v, 256)
    z = torch.empty(b, v, 256)
    config = (v, q, b*q*v, keep, 32)
    _quadrant_shifts[(b, v)](c, e, f, p, logits, z, None, *config)
    vals, scale = _operands(c)
    cross = ((vals/scale).half().double() @ f.double()) * scale.double()
    ref = (cross.view(b, q, v, 256)*(2*np.pi/256**2) -
           .5*e.double().repeat(1, 1, 2)[:, None] + p.double()[:, :, None, None])
    torch.testing.assert_close(logits.double(), ref, rtol=2e-6, atol=2e-6)
    torch.testing.assert_close(z.double(), ref.logsumexp(1), rtol=2e-6, atol=2e-6)
    # The ordinary pass writes no dense logits. Compare the K+1 retained
    # conditional vectors to gathering all logits with the same Gumbels.
    sparse_z = torch.empty_like(z)
    _quadrant_shifts[(v, b)](c, e, f, p, None, sparse_z, None, *config, True)
    assert torch.equal(z, sparse_z)
    gumbel = -(-torch.rand(b, v*256, generator=gen, dtype=torch.float64).log()).log()
    ids = (sparse_z.flatten(1).double()+gumbel).topk(keep, 1).indices
    assert torch.equal(ids, (ref.logsumexp(1)+gumbel.view_as(z)).flatten(1).topk(keep, 1).indices)
    selected = torch.empty(b, keep, q)
    _quadrant_shifts[(b, keep)](c, e, f, p, selected, None, ids, *config)
    expected = logits.flatten(2).transpose(1, 2)[torch.arange(b)[:, None], ids]
    assert torch.equal(selected, expected)
    ref_cond = ref.flatten(2).transpose(1, 2)[torch.arange(b)[:, None], ids]
    torch.testing.assert_close(selected.softmax(-1).double(), ref_cond.softmax(-1), rtol=2e-6, atol=1e-7)
    ra = torch.exp2(torch.randint(-2,3,(b*q,), generator=gen).float())
    rb = torch.exp2(torch.randint(0,3,(v,), generator=gen).float())
    packed = c.view(64,b*q,v,2).permute(0,2,3,1)
    packed = (packed / (rb[:,None,None]*ra)).half().contiguous()
    _quadrant_shifts[(v,b)](packed,e,f,p,None,sparse_z,None,*config,True,ra,rb,True)
    _quadrant_shifts[(b,keep)](packed,e,f,p,selected,None,ids,*config,False,ra,rb,True)
    torch.testing.assert_close(sparse_z.double(), ref.logsumexp(1), rtol=2e-6, atol=2e-6)
    torch.testing.assert_close(selected.double(), ref_cond, rtol=2e-6, atol=2e-6)
