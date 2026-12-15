"""CPU safety and signed-density invariants for the guarded blind runner."""
from pathlib import Path
import os
import subprocess
import sys
import textwrap


REPO = Path(__file__).resolve().parents[1]


def run_guarded(code):
    # Audit hooks cannot be removed. Keep the real runner guard in a child
    # process so unrelated repository tests retain their ordinary environment.
    bootstrap = """
import importlib.util
from pathlib import Path
import sys
import torch
path = Path('benchmarks/cryoem/run_empiar10335_fused_blind.py').resolve()
spec = importlib.util.spec_from_file_location('fused_blind_test', path)
workflow = importlib.util.module_from_spec(spec)
spec.loader.exec_module(workflow)
assert sys._fused_blind_guard
"""
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="4")
    result = subprocess.run([sys.executable, "-B", "-c", bootstrap+textwrap.dedent(code)],
                            cwd=REPO,env=env,text=True,capture_output=True,timeout=60)
    assert result.returncode == 0, result.stdout+result.stderr


def test_blind_guard_denies_protected_events_without_opening_any_data():
    run_guarded("""
    protected = [workflow.DATA/'oracle_ground_truth'/'never_opened.dat',
                 workflow.DATA/'reference'/'never_opened.dat',
                 workflow.DATA/'blind'/'run_data.star',
                 workflow.DATA/'blind'/'emd_20907.mrc',
                 workflow.DATA/'blind'/'emd-20907.mrc',
                 workflow.DATA/'blind'/'6j6k.cif']
    for path in protected:
        for event,args in [('open',(str(path),'r',0)),
                           ('os.listdir',(str(path),)),('os.scandir',(str(path),))]:
            try:
                # Explicit audit events exercise the active guard without
                # attempting filesystem access, even if its check regresses.
                sys.audit(event,*args)
            except PermissionError:
                pass
            else:
                raise AssertionError((event,path))
    backup = workflow.DATA/'blind'/'backup_phase1_v0_600step'/'never_opened.pt'
    try:
        sys.audit('open',str(backup),'r',0)
    except PermissionError:
        pass
    else:
        raise AssertionError('standalone backup was not protected')
    workflow.guard()  # Idempotent; does not remove the active guard.
    """)


def test_blind_guard_allows_library_reference_directories_and_blind_outputs():
    run_guarded("""
    paths = [Path(torch.__file__).parent/'_inductor'/'codegen'/'reference'/'stub.py',
             workflow.INPUT/'spectra.npy',workflow.OUT/'phase1'/'checkpoint.pt']
    for path in paths:
        sys.audit('open',str(path),'r',0)
        sys.audit('os.listdir',str(path.parent))
        sys.audit('os.scandir',str(path.parent))
    """)


def test_signed_class_recentering_preserves_spectrum_and_negative_density():
    run_guarded("""
    workflow.D = 32
    d = workflow.D
    axis = torch.arange(d,dtype=torch.float64)-d//2
    yy,xx = torch.meshgrid(axis,axis,indexing='ij')
    radius2 = xx.square()+yy.square()
    signed = (1-radius2/8)*torch.exp(-radius2/16)
    density = torch.stack((torch.roll(signed,(5,-3),(-2,-1)),
                           -torch.roll(signed,(-4,2),(-2,-1)),
                           torch.zeros_like(signed)))
    original = torch.fft.rfft2(torch.fft.ifftshift(density,dim=(-2,-1)))
    centered,translation = workflow.recenter_classes(original)
    expected = torch.tensor([[-5.,3.],[4.,-2.],[0.,0.]],dtype=translation.dtype)
    torch.testing.assert_close(translation,expected,rtol=0,atol=2e-4)
    torch.testing.assert_close(centered.abs(),original.abs(),rtol=2e-6,atol=2e-6)
    restored = torch.fft.fftshift(torch.fft.irfft2(centered,s=(d,d)),dim=(-2,-1))
    torch.testing.assert_close(restored[0],signed,rtol=2e-4,atol=2e-4)
    torch.testing.assert_close(restored[1],-signed,rtol=2e-4,atol=2e-4)
    assert restored[:2].amin().item() < -.1
    _,again = workflow.recenter_classes(centered)
    torch.testing.assert_close(again,torch.zeros_like(again),rtol=0,atol=2e-4)
    """)


def test_outer_window_then_strict_lowpass_preserves_signed_interior():
    run_guarded("""
    from triton_cryoem.class2d import box_outer_window
    workflow.D = 32
    d,radius = workflow.D,7.3
    axis = torch.arange(d,dtype=torch.float64)-d//2
    z,y,x = torch.meshgrid(axis,axis,axis,indexing='ij')
    r = (x.square()+y.square()+z.square()).sqrt()
    signed = torch.sin(2*torch.pi*x/7)*torch.exp(-r.square()/60)
    window = box_outer_window(d,ndim=3,dtype=torch.float64)
    assert bool((window[r<=.85*d/2] == 1).all())
    assert bool((window[r>=.98*d/2] == 0).all())
    v = workflow.fourier(signed)
    result = workflow.strict_lowpass(workflow.fourier(
        workflow.real(workflow.strict_lowpass(v,radius))*window),radius)
    k = torch.fft.fftfreq(d)*d
    kz,ky,kx = torch.meshgrid(k,k,torch.arange(d//2+1,dtype=k.dtype),indexing='ij')
    inactive = kz.square()+ky.square()+kx.square() > radius**2
    assert torch.count_nonzero(result[inactive]).item() == 0
    rho = workflow.real(result)
    assert rho.min().item() < -.25 and rho.max().item() > .25
    """)


def test_stage0_bounded_recentering_synthetic_pilot():
    run_guarded("""
    workflow.D = 64
    axis = torch.arange(64,dtype=torch.float64)-32
    yy,xx = torch.meshgrid(axis,axis,indexing='ij')
    signed = (1-(xx.square()+yy.square())/8)*torch.exp(-(xx.square()+yy.square())/16)
    rho = torch.roll(signed,(5,-3),(-2,-1))[None]
    templates = torch.fft.rfft2(torch.fft.ifftshift(rho,dim=(-2,-1)))
    translations = []
    for _ in range(6):
        templates,delta = workflow.recenter_classes(templates,max_shift_px=2.)
        assert delta.norm().item() <= 2.+1e-6
        translations.append(delta)
    torch.testing.assert_close(sum(translations),torch.tensor([[-5.,3.]],dtype=torch.float64),
                               rtol=0,atol=2e-4)
    assert translations[-1].norm().item() < 2e-4
    centered = torch.fft.fftshift(torch.fft.irfft2(templates,s=(64,64)),dim=(-2,-1))
    torch.testing.assert_close(centered[0],signed,rtol=0,atol=2e-4)
    """)


def test_stage0_fp64_posterior_moments_save_float32_checkpoint():
    # Exercise the real Stage0 control flow through a complete update and
    # checkpoint. Only numerical operators and CUDA transport are replaced;
    # FP64 HT weights must follow the same moment/storage path as production.
    run_guarded("""
    from contextlib import contextmanager
    from types import SimpleNamespace
    from tempfile import TemporaryDirectory
    import triton_cryoem.class2d as planar

    workflow.D = 8
    d,n,k = workflow.D,4,15
    original_arange = torch.arange
    original_fftfreq = torch.fft.fftfreq
    def cpu_arange(*args,**kwargs):
        if kwargs.get('device') == 'cuda': kwargs['device'] = 'cpu'
        return original_arange(*args,**kwargs)
    def cpu_fftfreq(*args,**kwargs):
        if kwargs.get('device') == 'cuda': kwargs['device'] = 'cpu'
        return original_fftfreq(*args,**kwargs)
    torch.arange = cpu_arange
    torch.fft.fftfreq = cpu_fftfreq
    torch.Tensor.cuda = lambda self,*args,**kwargs:self
    torch.cuda.reset_peak_memory_stats = lambda:None
    torch.cuda.max_memory_allocated = lambda:0
    class Timer:
        def __init__(self): self.records = {}
        @contextmanager
        def section(self,name):
            self.records.setdefault(name,dict(calls=0))['calls'] += 1
            yield
    workflow.Timer = Timer
    workflow.load_inputs = lambda timer:(
        torch.fft.rfft2(torch.randn(n,d,d)),torch.ones(n,9),
        torch.ones(65),torch.ones(65))
    original_window = planar.box_outer_window
    planar.box_outer_window = lambda *args,**kwargs: original_window(
        *args,**dict(kwargs,device='cpu'))
    workflow.polar_grid = lambda radius:SimpleNamespace(coords=torch.ones(2,2,2),n_rings=2,n_phi=2)
    workflow.evaluate_ctf = lambda ct,coords,d:torch.ones(len(ct),len(coords))
    workflow.save_map = lambda *args:None
    # The production normalized_weights field is float64, even when spectra,
    # shifts and checkpoint buffers are float32.
    weight = torch.arange(1,k+1,dtype=torch.float64).repeat(n,1)
    weight /= weight.sum(1,keepdim=True)
    selected = torch.stack((torch.linspace(-3,3,k),torch.linspace(2,-2,k)),-1)
    selected = selected.expand(n,-1,-1).clone()
    planar.adaptive_shift_grid = lambda *a,**kw: (
        selected, weight.log(), torch.zeros_like(weight, dtype=torch.bool))
    class Scorer:
        def __init__(self,*args,**kwargs):
            self.scorer = SimpleNamespace(grid=kwargs["grid"], oversample=2, interpolation="cubic")
        def prepare_observations(self,*args,**kwargs):return None
        def score_online_lse(self,*args,**kwargs):
            assert kwargs["return_pose_marginals"]
            return SimpleNamespace(normalized_weights=weight,ht_weights=weight,
                                   top_scores=weight.log(),lse=torch.zeros(n,dtype=torch.float64),
                                   captured_mass=torch.ones(n,dtype=torch.float64)), weight.log()[...,None].expand(n,k,32)
        def decode_poses(self,summary,shifts):
            return torch.zeros(n,k,dtype=torch.long),torch.zeros(n,k,dtype=torch.long),selected
    planar.PolarClass2D = Scorer
    class Normal:
        def __init__(self,*args,**kwargs): self.calls = 0
        def accumulate(self,*args,**kwargs):
            torch.testing.assert_close(args[6], weight)
            self.calls += 1
        def solve(self, templates, *args, **kwargs):
            assert self.calls == 1
            return templates, torch.zeros(32)
    planar.PolarClass2DNormal = Normal
    with TemporaryDirectory() as temp:
        workflow.OUT = Path(temp)
        args = SimpleNamespace(pilot=False,batch=n,steps=1)
        assert workflow.stage0(args) == 75
        state = torch.load(Path(temp)/'stage0/checkpoint.pt',weights_only=False)
        mean = (selected*weight[...,None]).sum(1)
        variance = ((selected-mean[:,None]).square()*weight[...,None]).sum(1).mean(-1)
        assert state['means'].dtype == state['sigmas'].dtype == torch.float32
        torch.testing.assert_close(state['means'],mean.float(),rtol=0,atol=1e-6)
        torch.testing.assert_close(state['sigmas'],variance.sqrt().float(),rtol=0,atol=1e-6)
        assert state['epoch'] == 1 and state['cursor'] == 0 and state['draws'] == 1
        assert state['previous_epoch_means'].shape == (n,2)
        assert state['stable_epochs'].dtype == torch.int64
        assert not state['reliable'].any()
        # The frozen passes share an identical template/gauge, including
        # across process restarts. A fixed-template E-step must not run an M-step.
        state['epoch'] = state['config']['freeze_epoch']
        frozen = state['templates'].clone()
        checkpoint = Path(temp)/'stage0/checkpoint.pt'
        torch.save(state,checkpoint)
        def no_adjoint(*args,**kwargs):
            raise AssertionError('frozen validation attempted an adjoint')
        planar.PolarClass2DNormal = no_adjoint
        end = state['config']['epochs']
        for epoch in range(state['epoch'], end):
            assert workflow.stage0(args) == (0 if epoch+1 == end else 75)
            state = torch.load(checkpoint,weights_only=False)
            torch.testing.assert_close(state['templates'],frozen,rtol=0,atol=0)
            assert state['history'][-1]['class_recenter_max_px'] == 0
            assert state['epoch_polar_stats'] is None
    """)


def test_phase1_recentering_transports_momentum_and_current_pose_pair():
    run_guarded("""
    from contextlib import contextmanager
    from types import SimpleNamespace
    from tempfile import TemporaryDirectory
    import triton_cryoem.class2d as planar

    workflow.D = 32
    d,n,k = workflow.D,4,15
    # Keep all reconstruction orchestration on CPU; the fake operators have
    # known constant gradients so momentum transport has an analytic answer.
    def cpu_factory(original):
        def call(*args,**kwargs):
            if kwargs.get('device') == 'cuda': kwargs['device'] = 'cpu'
            return original(*args,**kwargs)
        return call
    for name in ('arange','zeros','ones','empty','full','tensor'):
        setattr(torch,name,cpu_factory(getattr(torch,name)))
    torch.fft.fftfreq = cpu_factory(torch.fft.fftfreq)
    torch.Tensor.cuda = lambda self,*args,**kwargs:self
    torch.cuda.reset_peak_memory_stats = lambda:None
    torch.cuda.max_memory_allocated = lambda:0
    class Timer:
        def __init__(self): self.records = {}
        @contextmanager
        def section(self,name):
            self.records.setdefault(name,dict(calls=0))['calls'] += 1
            yield
    workflow.Timer = Timer
    workflow.load_inputs = lambda timer:(
        torch.fft.rfft2(torch.randn(n,d,d)),torch.ones(n,9),
        torch.ones(65),torch.ones(65))
    original_window = planar.box_outer_window
    planar.box_outer_window = lambda *args,**kwargs: original_window(
        *args,**dict(kwargs,device='cpu'))
    grid = SimpleNamespace(coords=torch.ones(2,2,2),n_phi=256,
                           angles=torch.arange(256)*2*torch.pi/256)
    workflow.polar_grid = lambda radius:grid
    workflow.evaluate_ctf = lambda ct,coords,d:torch.ones(len(ct),len(coords))
    workflow.project_fourier = lambda volume,rotations,coords:torch.zeros(
        len(rotations),len(coords),dtype=torch.complex64)
    def gradient(volume,*args,**kwargs):
        return torch.ones_like(volume),torch.ones_like(volume.real),0.
    workflow._gradient = gradient
    translation = torch.tensor([1.,2.,3.])
    workflow.recenter_fourier_volume = lambda volume,**kwargs:(
        volume*workflow._translation_phase(volume,translation),translation)
    workflow.preview = lambda *args,**kwargs:dict(morphology_pass=False)
    class Scorer:
        def __init__(self,volume,grid,n_views,**kwargs):
            self.grid = grid
            self.base_rotations = torch.eye(3).repeat(n_views,1,1)
            self.template_truncation_norm = torch.zeros(n_views)
        def prepare_observations(self,raw,*args,**kwargs):return len(raw)
        def score_online_lse(self,*args,**kwargs):
            n = kwargs['prepared_observations']
            weights = torch.full((n,k),1/k,dtype=torch.float64)
            summary = workflow.GumbelPoseSummary(top_indices=torch.arange(k).expand(n,-1),
                top_scores=torch.zeros(n,k,dtype=torch.float64),
                ht_weights=weights,normalized_weights=weights,
                lse=torch.full((n,),float(torch.tensor(k).log()),dtype=torch.float64),
                perturbed_scores=torch.zeros(n,k,dtype=torch.float64),
                threshold=torch.zeros(n,dtype=torch.float64))
            return summary,dict(fused_dft_online=True)
    workflow.PolarRingScorer = Scorer
    with TemporaryDirectory() as temp:
        workflow.OUT = Path(temp)
        args = SimpleNamespace(pilot=False,batch=n,steps=12,no_center=True)
        assert workflow.phase1(args) == 75
        state = torch.load(Path(temp)/'phase1/checkpoint.pt',weights_only=False)
        assert state['step'] == 12
        expected = (1-.9**12)*workflow._translation_phase(state['moment'],translation)
        torch.testing.assert_close(state['moment'],expected,rtol=2e-6,atol=2e-6)
        torch.testing.assert_close(state['R'],torch.eye(3).repeat(n,1,1),rtol=0,atol=0)
        # Every current row was assigned q=0, angle=0 before gauge transport.
        torch.testing.assert_close(state['S'],torch.tensor([[-26.,-25.]]).repeat(n,1),rtol=0,atol=0)
    """)


def test_uncertainty_groups_keep_particle_order_and_ht_weights():
    run_guarded("""
    from contextlib import contextmanager
    from types import SimpleNamespace
    original_arange = torch.arange
    def arange(*args,**kwargs):
        if kwargs.get('device') == 'cuda': kwargs['device'] = 'cpu'
        return original_arange(*args,**kwargs)
    torch.arange = arange
    b,k = 5,15
    class Timer:
        @contextmanager
        def section(self,name):yield
    records = []
    class Scorer:
        grid = SimpleNamespace(coords=torch.ones(2,2,2),n_phi=256,
                               angles=torch.arange(256)*2*torch.pi/256)
        base_rotations = torch.eye(3).repeat(2,1,1)
        def prepare_observations(self,raw,ct,**kwargs):
            ids = raw[:,0,0].real.long()
            assert torch.equal(ct[:,0].long(),ids)
            records.append((ids.clone(),kwargs['shifts'].clone()))
            return ids
        def score_online_lse(self,*args,**kwargs):
            ids = kwargs['prepared_observations']
            n = len(ids)
            w = (ids.double()[:,None]+1)*torch.arange(1,k+1,dtype=torch.float64)[None]/100
            return workflow.GumbelPoseSummary(
                top_indices=torch.arange(k).expand(n,-1),
                top_scores=ids.double()[:,None].expand(n,k),
                lse=ids.double()+100,
                perturbed_scores=ids.double()[:,None].expand(n,k)+10,
                threshold=ids.double()-3,ht_weights=w,
                normalized_weights=w/w.sum(1,keepdim=True)),dict(seed=kwargs['gumbel_seed'])
    raw = torch.arange(b,dtype=torch.float32).to(torch.complex64)[:,None,None]
    ct = torch.arange(b,dtype=torch.float32)[:,None].expand(b,9)
    centers = torch.tensor([[0.,1.],[2.,3.],[4.,5.],[6.,7.],[8.,9.]])
    sigma = torch.tensor([10.,3.5,10.,4.,3.5])
    summary,rr,ss,lp,diag,max_q = workflow.score_shift_groups(
        Scorer(),raw,ct,centers,sigma,torch.ones(65),2.,1.5,123,Timer())
    assert len(records) == 2
    assert records[0][0].tolist() == [1,3,4] + [4]*29
    assert records[1][0].tolist() == [0,2] + [2]*30
    assert sorted(torch.cat([r[0][:d['particles']] for r,d in zip(records,diag)]).tolist()) == list(range(b))
    assert [d['seed'] for d in diag] == [246,247]
    assert max_q == 33**2
    assert records[0][1].shape[1] == 17**2
    assert records[1][1].shape[1] == 33**2
    expected_w = (torch.arange(b,dtype=torch.float64)[:,None]+1)*torch.arange(1,k+1,dtype=torch.float64)[None]/100
    torch.testing.assert_close(summary.ht_weights,expected_w,atol=0,rtol=0)
    torch.testing.assert_close(summary.lse,torch.arange(b,dtype=torch.float64)+100,atol=0,rtol=0)
    expected_first_shift = centers-torch.where(sigma<=4.,12.,24.)[:,None]
    torch.testing.assert_close(ss[:,0],expected_first_shift,atol=0,rtol=0)
    torch.testing.assert_close(rr[:,0],torch.eye(3).repeat(b,1,1),atol=0,rtol=0)
    # Weighting remains a uniform particle mean, not an average of unequal groups.
    f = torch.arange(1,b+1,dtype=torch.float64)
    direct = (expected_w.sum(1)*f).mean()
    merged = (summary.ht_weights.sum(1)*f).mean()
    torch.testing.assert_close(merged,direct,atol=0,rtol=0)
    """)
