import math

import pytest
import torch

from triton_cryoem.bayesian import (
    adjoint_rotate_statistics, gaussian_shift_log_prior, planar_em_statistics,
    planar_rotation_stencil, regularized_gradient_step, rotate_fourier_classes,
    spectral_map_update, strict_lowpass,
)


def test_gaussian_prior_and_zero_information_posterior():
    shifts = torch.tensor([[0., 0.], [0., 1.], [1., 0.], [2., 0.]], dtype=torch.float64)
    lp = gaussian_shift_log_prior(shifts, 1.)
    assert torch.allclose(lp.exp().sum(), torch.tensor(1., dtype=lp.dtype))
    assert (lp[0]-lp[-1]).item() == pytest.approx(2.)
    y = torch.zeros((2, 8, 8), dtype=torch.complex128)
    t = torch.zeros((6, 8, 8), dtype=torch.complex128)
    st = planar_em_statistics(y, torch.ones_like(y.real), t, torch.ones((8, 8)),
                             shifts.long(), lp, n_angles=3, template_chunk=2)
    assert torch.allclose(st['shift_probabilities'], lp.exp().expand(2, -1))
    assert torch.allclose(st['class_probabilities'], torch.full((2, 2), .5, dtype=torch.float64))
    assert torch.allclose(st['mass'], torch.ones(2, dtype=torch.float64))


def test_fft_posterior_statistics_equal_direct_cartesian_sum():
    torch.manual_seed(5)
    d, b, m = 8, 2, 3
    y = torch.fft.fft2(torch.randn(b, d, d, dtype=torch.float64))
    t = torch.fft.fft2(torch.randn(m, d, d, dtype=torch.float64))*.2
    c = torch.full_like(y.real, .7)
    precision = torch.ones((d, d), dtype=torch.float64)/8
    shift = torch.tensor([[0, 0], [1, -2], [-2, 1]])
    lp = gaussian_shift_log_prior(shift.double(), 2.)
    got = planar_em_statistics(y, c, t, precision, shift, lp, template_chunk=2)
    k = torch.fft.fftfreq(d, dtype=torch.float64)*d
    yy, xx = torch.meshgrid(k, k, indexing='ij')
    phase = torch.exp(2j*math.pi/d*(shift[:, 0, None, None]*yy+shift[:, 1, None, None]*xx))
    residual = y[:, None, None]*phase[None, None]-c[:, None, None]*t[None, :, None]
    logp = -.5*(residual.abs().square()*precision).sum((-2, -1))+lp-math.log(m)
    post = logp.flatten(1).softmax(1).reshape(b, m, len(shift))
    expected_num = torch.einsum('bmq,bxy,qxy->mxy', post.to(y.dtype), y*c*precision, phase)
    expected_den = torch.einsum('bmq,bxy->mxy', post, c.square()*precision)
    expected_resid = (post[..., None, None]*residual.abs().square()).sum((0, 1, 2))
    assert torch.allclose(got['log_evidence'], logp.flatten(1).logsumexp(1), atol=1e-10)
    assert torch.allclose(got['numerator'], expected_num, atol=1e-10)
    assert torch.allclose(got['normal'], expected_den, atol=1e-10)
    assert torch.allclose(got['residual_power_sum'], expected_resid, atol=1e-10)


def test_rotation_adjoint_inner_product_and_majorizer():
    torch.manual_seed(8)
    x = torch.randn(2, 10, 10, dtype=torch.complex128)
    st = planar_rotation_stencil(10, torch.tensor([0., .4, 1.9], dtype=torch.float64))
    ax = rotate_fourier_classes(x, st)
    y = torch.randn_like(ax)
    back, diag = adjoint_rotate_statistics(y, torch.ones_like(y.real), st, 2)
    assert torch.allclose((ax.conj()*y).sum(), (x.conj()*back).sum(), atol=1e-10)
    assert (ax.abs().square().sum() <= (diag*x.abs().square()).sum()+1e-10).item()


def test_ridge_is_objective_term_and_not_just_numerical_floor():
    v = torch.tensor([3.+4j, 2.+0j])
    lam = torch.tensor([2., 7.])
    normal = torch.tensor([4., 0.])
    out = regularized_gradient_step(v, torch.zeros_like(v), normal, lam)
    assert torch.allclose(out, v*normal/(normal+lam))
    num = torch.tensor([1.+2j, 0.+0j])
    assert torch.allclose(spectral_map_update(v, num, normal, lam), num/(normal+lam))
    with pytest.raises(ValueError):
        regularized_gradient_step(v, v, normal, torch.zeros(2))


def test_strict_seed_cutoff_has_no_taper_leakage():
    v = torch.ones((16, 16, 9), dtype=torch.complex64)
    cut = strict_lowpass(v, 3.2)
    assert cut[0, 0, 3] == 1
    assert cut[0, 0, 4] == 0
    assert cut[3, 2, 0] == 0


def test_gaussian_prior_does_not_change_when_grid_duplicated_in_class_dimension():
    shifts = torch.tensor([[0, 0], [1, 1]])
    lp = gaussian_shift_log_prior(shifts.double(), 1.)
    y = torch.zeros((1, 8, 8), dtype=torch.complex128)
    kwargs = dict(images=y, ctf=torch.ones_like(y.real), precision=torch.ones((8, 8)),
                  shift_indices=shifts, shift_log_prior=lp)
    one = planar_em_statistics(templates=y, **kwargs)
    many = planar_em_statistics(templates=y.expand(4, -1, -1), **kwargs)
    assert torch.allclose(one['log_evidence'], many['log_evidence'])


def test_polar_posterior_samples_retain_the_tail():
    from triton_cryoem.bayesian import sample_polar_posterior
    from triton_cryoem.polar_ring_fft import PolarRingGrid, PolarRingScorer
    grid=PolarRingGrid(12,bandlimit=3,n_phi=16,n_rings=5,radius=3,dtype=torch.float64)
    volume=torch.zeros((12,12,7),dtype=torch.complex128)
    scorer=PolarRingScorer(volume,grid=grid,n_views=3)
    y=torch.zeros((1,5,16),dtype=torch.complex128)
    shifts=torch.tensor([[0.,0.],[1.,0.]],dtype=torch.float64)
    lp=torch.tensor([.8,.2],dtype=torch.float64).log()
    prepared=scorer.prepare_observations(None,particle_rings=y,shifts=shifts)
    indices,summary,mass,scores=sample_polar_posterior(scorer,prepared,samples=20000,
        shift_log_prior=lp,generator=torch.Generator().manual_seed(17),view_chunk_size=2,return_scores=True)
    assert (indices>=48).double().mean().item()==pytest.approx(.2,abs=.015)
    assert summary.captured_mass.item()<.6
    assert torch.unique(indices).numel()==96
    assert mass.item()==pytest.approx(1.,abs=1e-12)
    torch.testing.assert_close(scores,lp[indices//48],atol=1e-12,rtol=1e-12)


def test_weighted_gradient_matches_explicit_whitening():
    from triton_cryoem.ab_initio import _gradient, _backproject_torch, project_fourier, fourier_coordinates
    torch.manual_seed(21)
    d=12;c=fourier_coordinates(d,3);n=3
    v=torch.fft.rfftn(torch.randn(d,d,d))
    r=torch.eye(3).expand(n,3,3);s=torch.zeros(n,2)
    y=torch.randn(n,len(c),dtype=torch.complex64);ct=torch.rand(n,len(c))
    fw=torch.linspace(.1,2.,len(c));fw[c.square().sum(-1)==0]=0
    got,den,_=_gradient(v,y,c,ct,None,r,s,d,False,frequency_weights=fw)
    residual=ct*project_fourier(v,r,c)-y
    num,normal=_backproject_torch(residual*fw.sqrt(),ct*fw.sqrt(),r,c,d)
    torch.testing.assert_close(got,num/n)
    torch.testing.assert_close(den,normal/n)


@pytest.mark.skipif(not torch.cuda.is_available(),reason='GPU unavailable')
def test_weighted_gpu_gradient_matches_cpu_adjoint():
    from triton_cryoem.ab_initio import _gradient, evaluate_ctf, fourier_coordinates, super_fibonacci_so3
    torch.manual_seed(22)
    d=16;c=fourier_coordinates(d,4);n=4
    v=torch.fft.rfftn(torch.randn(d,d,d))
    r=super_fibonacci_so3(n);s=torch.randn(n,2)
    y=torch.randn(n,len(c),dtype=torch.complex64)
    cp=torch.tensor([[12000.,13000.,.3,.02,2e7,.1,1.5,0.,0.]]).repeat(n,1)
    ct=evaluate_ctf(cp,c,d);fw=torch.linspace(.05,3.,len(c));fw[c.square().sum(-1)==0]=0
    cpu=_gradient(v,y,c,ct,cp,r,s,d,False,frequency_weights=fw)
    gpu=_gradient(v.cuda(),y.cuda(),c.cuda(),ct.cuda(),cp.cuda(),r.cuda(),s.cuda(),d,True,frequency_weights=fw.cuda())
    for x,z in zip(cpu[:2],gpu[:2]):torch.testing.assert_close(x,z.cpu(),atol=5e-5,rtol=1e-4)


def test_blind_gate_rejects_round_blob_and_missing_independence():
    import numpy as np
    from triton_cryoem.blind_diagnostics import morphology,convergence_gate,first_fsc_crossing
    z,y,x=np.mgrid[-16:16,-16:16,-16:16]
    blob=np.exp(-(x*x+y*y+z*z)/25)
    stats=morphology(blob,12)
    assert stats['inertia_axis_ratio']<1.01
    assert not convergence_gate(stats)['morphology_pass']
    stats['nonradial_energy_fraction']=.3
    fake=np.linspace(1,0,17)
    assert not convergence_gate(stats,unmasked=fake,true_fsc=fake,pixel=.5,independent_halves=False)['phase3_allowed']
    assert first_fsc_crossing([1,1,.1,.9,.9,.1],.5,1.) is None
def test_metropolis_preserves_gaussian_translation_and_proper_rotations():
    from triton_cryoem.bayesian import metropolis_pose_updates,rotation_exp_map
    gen=torch.Generator().manual_seed(152)
    n=4096
    shifts=torch.randn((n,2),generator=gen,dtype=torch.float64)*2
    rotations=rotation_exp_map(torch.randn((n,3),generator=gen,dtype=torch.float64))
    def target(r,s):return -s.square().sum(-1)/8
    r,s,value,acceptance=metropolis_pose_updates(rotations,shifts,target,steps=24,
        rotation_scale_radians=.2,shift_scale_px=1.,generator=gen)
    assert abs(float(s.mean())) < .07
    assert abs(float(s.square().mean())-4) < .20
    assert torch.allclose(r.transpose(-1,-2)@r,torch.eye(3,dtype=r.dtype).expand(n,3,3),atol=1e-12)
    assert torch.allclose(torch.linalg.det(r),torch.ones(n,dtype=r.dtype),atol=1e-12)
    assert .5 < float(acceptance.mean()) < .9
    assert torch.equal(value,target(r,s))
    assert torch.equal(rotation_exp_map(torch.zeros(3,dtype=torch.float64)),torch.eye(3,dtype=torch.float64))


def test_gumbel_ht_weights_stay_finite_when_probability_underflows():
    from triton_cryoem.polar_ring_fft import gumbel_ht_weights
    log_probability = torch.tensor([[-10000.,-1000.,-100.,-30.,-10.]],dtype=torch.float64)
    threshold = torch.tensor([-2.],dtype=torch.float64)
    weights = gumbel_ht_weights(log_probability,threshold)
    assert weights.dtype == torch.float64 and bool(torch.isfinite(weights).all())
    assert bool((weights>0).all())
    # p/q tends to exp(kappa), including when p and q both underflow to zero.
    torch.testing.assert_close(weights[:,:3],torch.full((1,3),math.exp(-2.),dtype=torch.float64),
                               rtol=1e-13,atol=0)
    z = (log_probability[:,-2:]-threshold[:,None]).exp()
    expected = log_probability[:,-2:].exp()/(-torch.expm1(-z))
    torch.testing.assert_close(weights[:,-2:],expected,rtol=1e-12,atol=0)


def test_gumbel_ht_full_domain_and_dominant_pose_limits():
    from triton_cryoem.polar_ring_fft import gumbel_ht_weights
    log_probability = torch.tensor([[.99,.009,.001]],dtype=torch.float64).log()
    full = gumbel_ht_weights(log_probability,torch.tensor([-math.inf],dtype=torch.float64))
    torch.testing.assert_close(full,log_probability.exp(),rtol=1e-13,atol=0)
    # Once inclusion probability saturates, the HT weight is exactly p_i.
    dominant = gumbel_ht_weights(log_probability,torch.tensor([-15.],dtype=torch.float64))
    torch.testing.assert_close(dominant,log_probability.exp(),rtol=1e-13,atol=0)
