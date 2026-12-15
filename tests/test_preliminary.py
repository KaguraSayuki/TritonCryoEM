import numpy as np
import pytest
import torch

from triton_cryoem.legacy.preliminary import pose_selection, RescueGrid, RescueCache


def test_selection_checks_shift_not_class():
    z = dict(shifts=np.zeros((4, 2)), class_id=np.zeros(4, dtype=int),
             class_prob=np.array([[.95,.05],[1.,0],[1.,0],[.94,.06]]),
             reliable=np.array([True, True, False, True]))
    d = dict(band_shift=np.zeros((4, 3, 2)))
    d["band_shift"][:2,0,0] = [4., 4.01]
    d["band_shift"][:,1] = 20
    selected, before, gap = pose_selection(z, d)
    assert selected.tolist() == [True, False, False, False]
    assert before.tolist() == [True, True, False, False]
    assert gap[1] > 4.
    d["band_shift"][0,0,0] = np.nan
    with pytest.raises(ValueError):
        pose_selection(z,d)


def test_wide_support_in_original_frame():
    base = torch.tensor([[21.,-18.],[-30.,31.],[0.,0.]])
    grid = RescueGrid(base)
    ids = torch.tensor([1,0])
    points = []
    for _ in range(12):
        sh, lp = grid.grid(ids)
        positions = sh+base[ids,None]
        assert sh.shape == (2,49,2) and positions.abs().max() <= 32
        torch.testing.assert_close(lp.logsumexp(1), torch.zeros(2), atol=1e-6, rtol=0)
        points.append(positions[:,25:])
        grid.update(ids,sh,lp.softmax(1))
    assert grid.visits.tolist() == [12,12,0]
    for mesh in torch.cat(points,1):
        assert torch.unique(mesh.round(decimals=3),dim=0).shape == (288,2)
        assert mesh[:,0].min() < -29 and mesh[:,0].max() > 29


def test_rescue_and_area_correction():
    start = torch.tensor([[18.,-15.]], dtype=torch.float64)
    grid = RescueGrid(start)
    ids = torch.tensor([0])
    sh, lp = grid.grid(ids)
    abs_pos = sh[0]+start
    den = 24/4096 + (sh[0].abs().amax(1)<5).double()*.25
    expected = (.9*torch.exp(-sh[0].square().sum(1)/24.5)/12.25
                +.1*torch.exp(-abs_pos.square().sum(1)/200)/100)/den
    torch.testing.assert_close(lp[0].exp(), expected/expected.sum())
    # Strong off-center peak must become a local candidate on the next visit.
    j = abs_pos.square().sum(1).argmin()
    weights = torch.zeros_like(lp)
    weights[0,j] = 1.
    grid.update(ids, sh, weights)
    other,_ = grid.grid(ids)
    torch.testing.assert_close(other[:,12], sh[:,j])
    assert grid.remote.item() == 1


def test_transport_matches_full_joint():
    torch.manual_seed(10)
    search = RescueGrid(torch.randn(3,2))
    cache = RescueCache(search)
    ids = torch.arange(3)
    sh,_ = search.grid(ids)
    rot = torch.linalg.qr(torch.randn(3,5,3,3)).Q
    post = torch.randn(3,5,49).softmax(-1)
    w = torch.randn(3,5).softmax(-1)
    joint = w[...,None]*post
    cache.put(ids,rot,sh,w,post)
    est = (joint.sum(1)[...,None]*sh).sum(1)
    frame = torch.eye(3)
    center = torch.tensor([1.,-2.,.25])
    offset = (rot.transpose(-1,-2)@center)[...,[1,0]]
    expected = (joint[...,None]*(sh[:,None]+offset[:,:,None])).sum((1,2))
    old_s = torch.zeros_like(est)
    cache.transport(frame,center,rot[:,0].clone(),old_s,est,None,None)
    torch.testing.assert_close(est,expected)
    torch.testing.assert_close(old_s,offset[:,0])
    torch.testing.assert_close(search.anchor,(joint.sum(2)[...,None]*offset).sum(1))


def test_one_cpu_estep():
    from benchmarks.cryoem.jitter4.conditional import marginal_draw
    from triton_cryoem.polar_ring_fft import PolarRingGrid, PolarRingScorer
    rng = torch.Generator().manual_seed(42)
    grid = PolarRingGrid(128,radius=8,n_rings=16,bandlimit=63,n_phi=256)
    v = torch.fft.rfftn(torch.randn(128,128,128,generator=rng),norm="ortho")
    model = PolarRingScorer(v,grid=grid,n_views=128,matrix_dtype=torch.float32)
    raw = torch.fft.rfft2(torch.randn(1,128,128,generator=rng),norm="ortho")
    ct = torch.tensor([[8000.,8000.,0.,.02,2.7e7,.1,1.072,0.,0.]])
    search = RescueGrid(torch.tensor([[18.,-16.]]))
    sh, lp = search.grid(torch.tensor([0]))
    rot, post, ht = marginal_draw(model,raw,ct,sh,lp,torch.ones(65),rng,factorized=False)
    assert post.shape == (1,15,49) and rot.shape == (1,15,3,3)
    assert torch.isfinite(ht).all()
    torch.testing.assert_close(post.sum(2), torch.ones(1,15))
