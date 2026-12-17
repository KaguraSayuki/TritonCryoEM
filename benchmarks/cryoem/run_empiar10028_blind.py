"""Blind, all-particle EMPIAR-10028 reconstruction from the unaligned compact stack.

The launcher first calls --prepare in a separate interpreter. No previous
maps, class labels, consensus poses, shifts or calibration are inputs.
One new output directory per experiment. --resume only advances this run.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
D, D0, APIX = 128, 360, 1.34
PX = D0 * APIX / D
SEED = 421
N = 93396
DEV = 'cuda'  # PyTorch device spelling for AMD ROCm
# Conservative shared seed, bounded by the Stage 0 frequency support.
RADII = (9, 9, 12, 14, 16, 18, 20, 20, 20, 20)
GAUGE_EPOCHS = RADII.index(max(RADII))
MAX_UPDATES = len(RADII) - 2
# Empirical 80S thresholds, evaluated after blending and recentering.
CC_POLICY = dict(median=.997, p10=.990, minimum=.980, consecutive=2, min_updates=5)
SHIFT_SIGMA = 3.6
MASS_KDA = 3200.
GLOBALS = [(16, 1024, 4, 1.5), (20, 2048, 2, .75), (28, 4096, 2, .40)]
# D_next, r_align, r_recon, angle step, cone, shift half-width, step (360 px), batch
PYRAMID = [(128, 28, 40, 2.80, 15.5, 3, 1., 128),
           (192, 40, 62, 1.60, 7.2, 2, .65, 128),
           (192, 62, 94, 1., 4., 2, .40, 128),
           (360, 94, 124, .65, 2.2, 2, .25, 128),
           (360, 124, 148, .42, 1.35, 2, .16, 96),
           (360, 148, 179, .30, .85, 2, .10, 96)]
POLISH = (360, 148, 179, .32, .72, 2, .15, 96)

def args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    g = p.add_mutually_exclusive_group()
    for name in ('prepare', 'resume', 'probe', 'from-stage0'):
        g.add_argument('--' + name, action='store_true')
    p.add_argument('--phase1-q',type=int,choices=(9,49),default=None)
    p.add_argument('--phase1-max-shell',type=int,choices=(16,20),default=None,
                   help='Stop at 30.15 A after one pass (default) or 24.12 A after two passes')
    p.add_argument('--stage0-auto-freeze',nargs='?',const=2,type=int,choices=(1,2),
                   help='Freeze stable class templates, then run 1 or 2 E-only rounds (default 2). '
                        'Omit to retain the fixed 8+2 schedule.')
    return p.parse_args()

def guard(cache):
    cache = os.path.normcase(str(cache.resolve()))
    def audit(event, a):
        if event not in ('open','os.listdir','os.scandir') or not a:
            return
        if not isinstance(a[0], (str,bytes,os.PathLike)):
            return
        name = os.path.normcase(os.path.abspath(os.fsdecode(a[0])))
        leaf = os.path.basename(name)
        if (os.path.dirname(name) == cache and not
                (leaf.startswith(('half0_band','half1_band')) and leaf.endswith('.i16')
                 or leaf in ('half0_scales.f32','half1_scales.f32'))):
            raise PermissionError('Non-spectrum compact data denied: '+leaf)
        path = name.replace('\\','/').lower()
        if any(s in path for s in ('/empiar10028_meta/', '/results_empiar10028_v020/',
               '/results_abinitio_v021/', '/oracle_ground_truth/', '/triton_cryoem_data/reference/',
               'emd_2660','emd-2660','_closed_loop_state','partb_alignment')) or path.endswith('.star'):
            raise PermissionError('Prior data denied: '+leaf)
    sys.addaudithook(audit)

def atomic(path, obj):
    tmp = path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')
    for _ in range(10):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            time.sleep(.04)
    tmp.replace(path)

def save(path, obj):
    tmp = path.with_suffix('.part')
    torch.save(obj, tmp)
    tmp.replace(path)

def load(path):
    return torch.load(path, map_location='cpu', weights_only=True)

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()

class Paused(Exception):
    pass

class Progress:
    def __init__(self,out):
        self.out = out
        self.start = time.time()
        self.last = 0.
        self.last_fsc = None
        self.peak = 0.
        self.data = {}
    def send(self, phase, detail, done=0, total=1, *, now=False, status='running', error=None):
        if status == 'running' and (self.out/'STOP').exists():
            raise Paused('STOP')
        t = time.time()
        if not now and done < total and self.last > t-.9:
            return
        self.last = t
        if 'torch' in globals() and torch.cuda.is_initialized():
            self.peak = max(self.peak, torch.cuda.max_memory_allocated()/2**30)
        self.data = dict(phase=phase, detail=detail, done=int(done), total=int(total), time=t,
                         elapsed=t-self.start, peak_gib=round(self.peak,3), last_fsc=self.last_fsc,
                         status=status, error=error)
        atomic(self.out/'progress.json', self.data)
    def preview(self, slices):
        from PIL import Image, ImageOps
        x=np.concatenate(slices,axis=1)
        lo,hi=np.percentile(x,[.25,99.75])
        img=Image.fromarray(np.clip((x-lo)*(255/max(hi-lo,1e-20)),0,255).astype('uint8'))
        img=ImageOps.contain(img,(816,300))
        tmp=self.out/'preview.tmp'
        img.save(tmp,format='PNG')
        try:
            tmp.replace(self.out/'preview.png')
        except PermissionError:
            pass
    def showmap(self,x):
        c=len(x)//2
        self.preview([x[c],x[:,c],x[:,:,c]])

def clear():
    gc.collect()
    torch.cuda.empty_cache()

def ct128(st):
    c=st.ctf.clone().float().contiguous()
    if not torch.allclose(c[:,6], torch.full_like(c[:,6],APIX),atol=1e-4):
        raise ValueError('Unexpected native pixel size')
    c[:,6]*=D0/D
    return c

def dense(st):
    return io.dense128(st,device=torch.device(DEV),progress=lambda i,n:
        prog.send('数据加载',f'半集 {st.half_id+1}  ·  未对齐频谱',i,n))

def prior(obs,ct):
    """Fit E|Y|^2 = sigma^2 + CTF^2 tau^2 independently per half and shell."""
    k=ab.fourier_coordinates(D, 40, device=DEV)
    k=k[k.square().sum(1)>0]
    sh=k.float().norm(dim=1).round().long()
    ids=torch.linspace(0,len(obs)-1,min(4096,len(obs)),device=DEV).round().long()
    x=ab.evaluate_ctf(ct[ids],k,D).square().double()
    y=obs[ids[:,None],k[:,1]%D,k[:,0]].abs().square().double()
    def avg(a):
        count=torch.bincount(sh,minlength=41).double().clamp_min(1)
        return torch.zeros_like(count).scatter_add_(0,sh,a.mean(0))/count
    mx,my=avg(x),avg(y)
    slope=(avg(x*y)-mx*my)/(avg(x*x)-mx.square()).clamp_min(1.e-12)
    # Cap ill-conditioned near-DC fits, keeping the variance positive.
    noise=(my-mx*slope).clamp(.12*my,my).clamp_min(1.e-20)
    signal=((my-noise)/mx.clamp_min(.001)).clamp(.01*my,200*my).clamp_min(1.e-20)
    idx=torch.arange(65,device=DEV).clamp(1,40)
    return noise[idx].float(),signal[idx].float()

def class_batch(model,grid,raw,ct,noise,centers,expanded,epoch,seed,update):
    from triton_cryoem.harmonic_reuse import reuse_statistics
    from triton_cryoem.pose_consistency import pose_moments
    shifts,lp,edge=c2.adaptive_shift_grid(centers,expanded,refine=True,
                                          sigma=SHIFT_SIGMA,extent=8.,expanded_extent=12.)
    ctf=ab.evaluate_ctf(ct,grid.coords.reshape(-1,2),D).view(len(ct),grid.n_rings,grid.n_phi)
    precision=1/noise[grid.coords.norm(dim=-1).round().long()]
    prep=model.prepare_observations(raw,ctf=ctf,shifts=shifts,weights=precision,
                                    shift_chunk_size=64,fold_energy=True,real_fft=True)
    summary,rows=model.score_online_lse(None,prepared_observations=prep,topk=15,
                     return_pose_marginals=True,shift_log_prior=lp,gumbel_seed=seed,view_chunk_size=32)
    if update is not None:
        reuse_statistics(prep,summary,update)
    moments=samples=None
    if update is not None and epoch < GAUGE_EPOCHS:
        moments=pose_moments(model.scorer,prep,rows,shifts)
        cls,alpha,_=model.decode_poses(summary,shifts)
        samples=torch.stack((cls,alpha,summary.normalized_weights.float()),-1)
    del prep
    w=rows.logsumexp(2).softmax(1)
    p=rows.logsumexp(1).softmax(1)
    center=(shifts*w[...,None]).sum(1)
    sigma=(.5*(w*(shifts-center[:,None]).square().sum(-1)).sum(1)).sqrt()
    return center,sigma,(edge*w).sum(1),p,moments,samples

def template_cc(previous,current):
    """Same-index Pearson correlations on the signed, full-resolution class images."""
    import numpy as np
    if previous.shape!=current.shape or current.ndim!=3 or len(current)==0:
        raise ValueError('Expected matching class stacks')
    def centered(x):
        v=np.array(x,dtype=np.float64,copy=True).reshape(len(x),-1)
        v-=v.mean(axis=1,keepdims=True)
        return v
    a,b=centered(previous),centered(current)
    denom=np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)
    # Empty/constant classes cannot supply evidence of convergence.
    cc=np.divide(np.einsum('ij,ij->i',a,b),denom,out=np.zeros_like(denom),where=denom>0)
    cc=cc.clip(-1,1)
    return dict(median=float(np.median(cc)),p10=float(np.quantile(cc,.1)),
                minimum=float(cc.min()),per_class=cc.tolist())

def stage0_plan(history,auto_freeze):
    """Replay only successful template updates, so resume needs no separate counter."""
    if auto_freeze is None:
        return MAX_UPDATES,len(RADII)
    if auto_freeze not in (1,2):
        raise ValueError('Expected one or two frozen rounds')
    streak=0
    for i,row in enumerate(history[:MAX_UPDATES],1):
        cc=row.get('template_cc')
        stable=(i>1 and not row.get('frozen') and cc is not None and
                all(cc[k]>=CC_POLICY[k] for k in ('median','p10','minimum')))
        streak=streak+1 if stable else 0
        if i>=CC_POLICY['min_updates'] and streak>=CC_POLICY['consecutive']:
            return i,i+auto_freeze
    return MAX_UPDATES,MAX_UPDATES+auto_freeze

def check_stage0_history(history,auto_freeze,*,complete):
    updates,total=stage0_plan(history,auto_freeze)
    valid_length=len(history)==total if complete else 0<len(history)<total
    if not valid_length:
        raise ValueError('Unexpected Stage 0 history length')
    for e,row in enumerate(history):
        frozen=e>=updates
        if (row['epoch']!=e+1 or row['radius']!=RADII[min(e,updates-1)]
                or row.get('frozen',frozen if auto_freeze is None else None)!=frozen):
            raise ValueError('Invalid Stage 0 freeze boundary or radius')

def stage0(st,probe=False,auto_freeze=None):
    from triton_cryoem.cnn_center import ShiftProposalCNN
    from triton_cryoem.harmonic_reuse import tapered_model
    from triton_cryoem.pose_gauge import gauge_center_shift
    from triton_cryoem.protein_size import protein_diameter_angstrom, size_search_weight
    h=st.half_id
    folder=out/f'stage0_half{h+1}'
    folder.mkdir(exist_ok=True)
    spec=folder/'centering.pt'
    if not probe and spec.exists():
        return
    n=st.N
    obs=dense(st)
    ct=ct128(st).to(DEV)
    noise,tau=prior(obs,ct)
    if not (torch.isfinite(noise).all() and torch.isfinite(tau).all() and (noise>0).all()):
        raise ValueError('Invalid per-half spectra')
    radial,shell=f.shell_grid(2)
    ky=torch.fft.fftfreq(D,device=DEV)*D
    yy,xx=torch.meshgrid(ky,torch.arange(D//2+1,device=DEV,dtype=ky.dtype),indexing='ij')
    cart=torch.stack((xx.flatten(),yy.flatten()),-1)
    window=c2.box_outer_window(D,ndim=2,inner_fraction=.56,outer_fraction=.75,device=DEV)
    cfg=dict(classes=32,initial_particles_per_class=32,initial_radius=9.,
             recenter_max_px=1.,stop_recenter_px=.4,positive_centroid=True,
             stage0_search='cnn',cnn_weights=ShiftProposalCNN().export_weights(),
             cnn_initialization='analytic',coarse_grid=[12,2],coarse_fit_radius=9.,
             coarse_score_shell=5,search_diameter_angstrom=protein_diameter_angstrom(MASS_KDA),
             mass_kda=MASS_KDA,sigma_px=SHIFT_SIGMA,grid_extent=[8,12],pixel_A=PX,
             harmonic_reuse=True,pose_gauge_epochs=GAUGE_EPOCHS,real_fft=True,half_angle=True,
             fold_energy=True,refine_epoch=0,shift_transport=True,
             auto_freeze=auto_freeze,template_cc_policy=CC_POLICY)
    atomic(folder/'config.json',cfg)
    gen=torch.Generator().manual_seed(SEED+101+h)
    cp=folder/'epoch.pt'
    if not probe and cp.exists():
        state=load(cp)
        start=state['epoch']
        gen.set_state(state['rng'])
        templates,mu,wide=[state[k].to(DEV) for k in ('templates','mu','wide')]
        centers=state['centers'].to(DEV)
        history=state['history']
        if state.get('auto_freeze')!=auto_freeze or start!=len(history):
            raise ValueError('Stage 0 checkpoint and freeze plan differ')
        check_stage0_history(history,auto_freeze,complete=False)
    else:
        start=0
        prog.send('Stage 0',f'半集 {h+1}  ·  解析初始化 CNN 粗定心',now=True)
        centers=f.stage0_proposals(obs,ct,noise,cart,radial,cfg,folder,f.Timer()).to(DEV)
        templates=f.initialize_stage0_templates(obs,ct,noise,tau,cart,radial,shell,window,cfg,gen)
        mu=torch.zeros((n,2),device=DEV)
        wide=torch.zeros(n,dtype=torch.bool,device=DEV)
        history=[]
    sigma=torch.zeros(n,device=DEV)
    edge=torch.zeros_like(sigma)
    pcls=torch.zeros((n,32),device=DEV)
    def images():
        return torch.fft.fftshift(torch.fft.irfft2(templates,s=(D,D)),dim=(-1,-2)).cpu().numpy()
    previous=images() if start else None
    updates,total=stage0_plan(history,auto_freeze)
    for e in range(start,len(RADII)):
        t=time.perf_counter()
        frozen=e>=updates
        radius=RADII[min(e,updates-1)]
        action='冻结分类' if frozen else ('谐波复用 + 定心' if e<GAUGE_EPOCHS else '谐波复用')
        detail=f'半集 {h+1}  ·  第 {e+1}/{total} 轮  ·  {action}'
        if history and history[-1].get('template_cc'):
            detail+=f" · CC {history[-1]['template_cc']['median']:.4f}"
        prog.send('Stage 0',detail,0,n,now=True)
        grid=f.polar_grid(radius)
        model=c2.PolarClass2D(templates,grid=grid,matrix_dtype=torch.float16)
        taper=size_search_weight(grid.radii,diameter_angstrom=cfg['search_diameter_angstrom'],
                                 box_angstrom=D*PX)
        model=tapered_model(model,taper)
        update=c2.PolarClass2DNormal(grid,32,oversample=model.scorer.oversample,
              interpolation=model.scorer.interpolation,half_angle=True) if not frozen else None
        order=torch.randperm(n,generator=gen).to(DEV)
        prev=mu.clone()
        moments=[]
        poses=[]
        for lo in range(0,n,64):
            ix=order[lo:lo+64]
            m,s,b,p,stat,pose=class_batch(model,grid,obs[ix],ct[ix],noise,centers[ix],wide[ix],
                          e,SEED+h*1000000+e*10000+lo//64,update)
            if stat is not None:
                moments.append(stat)
                poses.append(pose)
            mu[ix],sigma[ix],edge[ix],pcls[ix]=m,s,b,p
            wide[ix]|=b>=.05
            prog.send('Stage 0',detail,lo+len(ix),n)
        centers=mu.clone()
        applied=0
        if update is not None:
            new,rel=update.solve(templates,1/tau[shell],iterations=20,rtol=1e-4)
            gauge=None
            if moments:
                gauge=gauge_center_shift(torch.cat(moments),pcls[order],edge[order],
                                         sigma=SHIFT_SIGMA,max_shift_px=1.,deadband_px=.4)
            templates,delta,diagnostics=f.stable_stage0_update(
                       templates.lerp(new,.6),window,radial,radius,cfg,None,gauge=gauge)
            if gauge is not None:
                centers[order]=c2.transport_class_centers(mu[order],delta,torch.cat(poses),256)
                applied=int(diagnostics['applied'].sum())
        del model,update
        if not all(bool(torch.isfinite(x).all()) for x in (templates,mu,sigma,pcls,edge)):
            raise ValueError('Non-finite 2D update')
        if probe:
            return dict(S=mu.cpu(),raw_mean=mu.cpu(),sigma=sigma.cpu(),reliable=(sigma<2).cpu(),
                        noise=noise.cpu(),tau=tau.cpu())
        rho=images()
        cc=template_cc(previous,rho) if previous is not None and not frozen else None
        previous=rho
        rel=(sigma<2)&(edge<.05)&((mu-prev).norm(dim=1)<1.5)
        history.append(dict(epoch=e+1,radius=radius,frozen=frozen,template_cc=cc,
                  median_shift=float(mu.norm(dim=1).median()),
                  median_sigma=float(sigma.median()),reliable_fraction=float(rel.float().mean()),
                  centered_classes=applied,seconds=time.perf_counter()-t))
        cl.save_mrc(folder/f'classes_{e+1:02d}.mrc',rho,PX)
        prog.preview([np.concatenate(rho[j::8],axis=0) for j in range(8)])
        atomic(folder/'trajectory.json',history)
        updates,total=stage0_plan(history,auto_freeze)
        if e+1==total:
            break
        save(cp,dict(epoch=e+1,rng=gen.get_state(),templates=templates.cpu(),mu=mu.cpu(),
                     wide=wide.cpu(),centers=centers.cpu(),history=history,auto_freeze=auto_freeze))
    check_stage0_history(history,auto_freeze,complete=True)
    # Reject only unreliable *offsets*, never particles. Raw images stay fixed.
    save(spec,dict(S=torch.where(rel[:,None],mu,0.).cpu(),raw_mean=mu.cpu(),sigma=sigma.cpu(),
             reliable=rel.cpu(),class_prob=pcls.cpu(),noise=noise.cpu(),tau=tau.cpu(),
             history=history,units='px@128',auto_freeze=auto_freeze))

def phase1(streams,plan,probe_state=None,auto_freeze=None):
    from benchmarks.cryoem.empiar10028_q49 import train
    q,limit=plan['quadrature'],plan['shared_seed_shell']
    states=([probe_state] if probe_state is not None else
        [load(out/f'stage0_half{h+1}'/'centering.pt') for h in range(len(streams))])
    if probe_state is None and not (out/'phase1_seed.pt').exists():
        for st,s in zip(streams,states):
            if s['units']!='px@128' or s['raw_mean'].shape!=(st.N,2) or s.get('auto_freeze')!=auto_freeze:
                raise ValueError('Stage 0 centering data incomplete or wrong units')
            check_stage0_history(s['history'],auto_freeze,complete=True)
    if q==9 and probe_state is None and not (out/'phase1_seed.pt').exists():
        import copy
        # Run on this worker after the old job has released the GPU. The check
        # uses its own generator and only the first 32 sanitized observations.
        test=out/'probe_q9'
        test.mkdir(exist_ok=True)
        sample=copy.copy(streams[0])
        sample.N=32
        sample.ctf=sample.ctf[:32].clone()
        state=dict(states[0],raw_mean=states[0]['raw_mean'][:32])
        prog.send('Phase 1','Q9 · 32 颗粒评分和梯度校验',now=True)
        train([sample],[state],test,prog,save,load,atomic,cl.save_mrc,ct128,probe=True,q=q,limit=limit)
        clear()
    return train(streams,states,out,prog,save,load,atomic,cl.save_mrc,ct128,
                 probe=probe_state is not None,q=q,limit=limit)

def global_round(st,obs,ct,noise,tau,seed,center,j,probe=False):
    radius,views,hw,step=GLOBALS[j]
    detail=f'半集 {st.half_id+1}  ·  全局 {j+1}/{len(GLOBALS)}  ·  {views} 视角'
    prog.send('Phase 2',detail,0,st.N,now=True)
    timer=f.Timer()
    with timer.section("template"):
        grid=f.polar_grid(radius)
        v=r.window_and_lowpass(seed,radius)
        ewin=c2.box_outer_window(D,ndim=3,inner_fraction=36/64,outer_fraction=48/64,device=DEV)
        v=r.strict_lowpass(f.fourier(f.real(v)*ewin),radius).contiguous()
        scorer=r.PolarRingScorer(v,grid=grid,n_views=views,oversample=2,matrix_dtype=torch.float16)
        ring=1/noise[grid.coords.norm(dim=-1).round().long()]
        precision=r._source_precision(noise,radius)
        offsets=r.build_shift_stencil(hw,step,device=DEV)
    acc=r.InVRAMAccumulator(D)
    rotations=torch.empty((st.N,3,3),device=DEV)
    shifts=torch.empty((st.N,2),device=DEV)
    capture=torch.empty(st.N,device=DEV)
    b=32 if j==0 else 64
    for lo in range(0,st.N,b):
        sl=slice(lo,min(st.N,lo+b))
        raw=obs[sl]
        cp=ct[sl]
        choices=(center[sl,None]+offsets[None]).contiguous()
        lp=f.shift_prior(choices,torch.zeros_like(center[sl]),
                         torch.full((len(raw),),4.,device=DEV))
        with timer.section("prepare"):
            prep=scorer.prepare_observations(raw,cp,shifts=choices,weights=ring,
                          shift_chunk_size=25,fold_energy=True,real_fft=True)
        with timer.section("polar_top16"):
            summary=scorer.score_online_lse(None,prepared_observations=prep,topk=16,
                      shift_log_prior=lp.contiguous(),temperature=1.,view_chunk_size=256,
                      row_topk_group=8,quadrant_synthesis=True)
            rr,ss,_=f.decode(summary,scorer,choices)
            del prep
        with timer.section("soft_mstep"):
            r._global_backproject(acc,raw,cp,rr,ss,summary.topk_weights,precision,radius,method='auto')
        capture[sl]=summary.captured_mass
        rotations[sl]=rr[:,0]
        shifts[sl]=ss[:,0]
        prog.send('Phase 2',detail,sl.stop,st.N)
    volume=r._wiener(acc,tau,radius).resolve_conj().resolve_neg().contiguous()
    if not all(bool(torch.isfinite(x).all()) for x in (volume,rotations,shifts,capture)):
        raise ValueError('Nonfinite global assignment')
    return dict(V=volume.cpu(),R=rotations.cpu(),S=(shifts*(D0/D)).cpu(),C=st.ctf.clone(),
                info=dict(views=views,radius=radius,shift_units='native pixel',
                        captured_mass=float(capture.mean()),timers=timer.records))

def phase1_centers(first,st,plan):
    start=0 if st.half_id==0 else int(st.summary['n_half0'])
    rows=slice(start,start+st.N)
    if (first['radius']!=plan['shared_seed_shell'] or first['shift_units']!='px@128'
            or not first['row_ids'][rows].equal(st.row_ids)
            or first['visits'][rows].shape!=(st.N,)
            or not (first['visits'][rows]==plan['pass_count']).all()):
        raise ValueError('Phase 1 seed cutoff, units, coverage or order mismatch')
    return first['S_mean'][rows]

def global_phase(st,plan):
    h=st.half_id
    names=[out/f'global_{j+1}_half{h+1}.pt' for j in range(len(GLOBALS))]
    if names[-1].exists():
        return
    s=load(out/f'stage0_half{h+1}'/'centering.pt')
    first=load(out/'phase1_seed.pt')
    # Only locate the first stencil. Do not multiply in an extra likelihood
    # from a second use of the same data, or inherit any 3D rotation.
    center=phase1_centers(first,st,plan).to(DEV)
    scale=first['scale']
    noise,tau=s['noise'].to(DEV)/(scale*scale),s['tau'].to(DEV)/(scale*scale)
    obs=dense(st)
    obs.div_(scale)
    ct=ct128(st).to(DEV)
    seed=first['V'].to(DEV)/scale
    for j,path in enumerate(names):
        if path.exists():
            a=load(path)
        else:
            a=global_round(st,obs,ct,noise,tau,seed,center,j)
            a['V']*=scale
            a['info']['grid_center']='phase1_S_mean' if j==0 else 'previous_round'
            save(path,a)
            atomic(path.with_suffix('.json'),a['info'])
        seed=a['V'].to(DEV)/scale
        center=a['S'].to(DEV)*(D/D0)
        vol=f.real(seed).cpu().numpy()
        prog.showmap(vol)
        cl.save_mrc(path.with_suffix('.mrc'),vol,PX)
        clear()

def real_map(v):
    return fft.fftshift(fft.irfftn(v.cpu().numpy(),workers=3))

def pair(label):
    # Read-only diagnostics. The combined map never becomes a search template.
    prefix=out/label
    def volume(h):
        return real_map(load(out/f'{label}_half{h}.pt')['V'])
    a,b=volume(1),volume(2)
    apix=APIX*D0/len(a)
    values=post.raw_fsc(a,b,apix)
    prog.last_fsc=values['unmasked_fsc0143_A']
    atomic(prefix.with_suffix('.json'),values)
    avg=(a+b)*.5
    cl.save_mrc(prefix.with_suffix('.mrc'),avg,apix)
    prog.showmap(avg)
    return values

class Watch:
    def __init__(self,st,phase,detail):
        self.st=st
        self.phase=phase
        self.detail=detail
    def __getattr__(self,k):
        return getattr(self.st,k)
    def read_compact_batch(self,i0,i1,k_needed,device):
        prog.send(self.phase,self.detail,i0,self.st.N)
        return self.st.read_compact_batch(i0,i1,k_needed,device)

def local(st,source,label,spec,polish=False,probe_input=None):
    h=st.half_id+1
    phase='Phase 3' if polish or label in ('local_5','local_6') else 'Phase 2'
    target=out/f'{label}_half{h}.pt'
    if probe_input is None and target.exists():
        return
    state=probe_input if probe_input is not None else load(out/f'{source}_half{h}.pt')
    R,S,C=state['R'],state['S'],state['C']
    V=state['V'].to(DEV).resolve_conj().resolve_neg().contiguous()
    d,ra,rc,step,cone,hw,dx,bs=spec
    dev=torch.device(DEV)
    detail=f'半集 {h}  ·  '+('末轮精修' if polish else f'局部 {label[-1]}/6')+f'  ·  {d}³'
    prog.send(phase,detail+'  ·  估计噪声',0,st.N,now=True)
    inv=cl.estimate_half_shell_noise_variance(st,V,R,S,C,ra,dev,batch_size=min(96,st.N)).reciprocal().contiguous()
    opts={}
    r_max = D0 // 2 - 1
    if polish:
        C,df=cl.run_defocus_polish_half(Watch(st,phase,f'半集 {h}  ·  逐颗粒欠焦修正'),V,R,S,C,inv,dev,
                                         batch_size=96)
        opts=dict(r_align_min=35,sigma_rot_deg=.35,sigma_shift_px=.25)
        # Recompute this half's map with its own updated CTF before local refinement.
        V,_,recon=cl.reconstruct_half_compact(Watch(st,phase,f'半集 {h}  ·  更新 CTF 后回投'),
                     R,S,C,inv,D0,r_max,dev,batch_size=96,max_shell_r=r_max,tau_reg_scale=.005)
        del _
        clear()
    prog.send(phase,detail,0,st.N,now=True)
    from benchmarks.cryoem.empiar10028_fast_local import run_local_cone_em_stage_half
    R,S,vf,vr,info=run_local_cone_em_stage_half(Watch(st,phase,detail),V,R,S,C,inv,
                d,ra,rc,step,cone,hw,dx,dev,batch_size=bs,tau_reg_scale=.005 if rc==r_max else .02,d0=D0,**opts)
    if not all(bool(torch.isfinite(x).all()) for x in (R,S,C,vf)):
        raise ValueError('Nonfinite local result')
    if probe_input is not None:
        atomic(out/'local_check.json',info)
        return
    if polish:
        info.update(defocus=df,reconstruction=recon)
    info.update(align_shell=ra,recon_shell=rc,apix=APIX*D0/d)
    cl.save_mrc(target.with_suffix('.mrc'),vr.cpu().numpy(),APIX*D0/d)
    atomic(target.with_suffix('.json'),info)
    save(target,dict(R=R,S=S,C=C,V=vf.cpu(),info=info,ids=st.row_ids))
    prog.send(phase,detail,st.N,st.N)

def handoff_info(folder):
    old=json.loads((folder/'run.json').read_text(encoding='utf8'))
    progress=json.loads((folder/'progress.json').read_text(encoding='utf8'))
    times=json.loads((folder/'timing.json').read_text(encoding='utf8'))
    if (progress['status']!='paused' or old['n']!=N or tuple(old['stage0'])!=RADII
            or old['symmetry']!='C1' or old['prior_pose'] or old['prior_translation']
            or old['external_reference'] or old['box']!=D0 or old['apix']!=APIX
            or any(f'stage0_half{i}' not in times for i in (1,2))):
        raise ValueError('Expected a paused, complete blind Stage 0 run')
    if any((folder/name).exists() for name in ('STOP','phase1_partial.pt','phase1_seed.pt',
            'phase1_trajectory.json','run_q9.json')):
        raise ValueError('Cannot replace an existing Phase 1 or a stop request')
    checkpoints=[folder/f'stage0_half{i}'/'centering.pt' for i in (1,2)]
    return old,progress,dict(parent_driver_sha256=old['driver_sha256'],
                             stage0_sha256=[digest(p) for p in checkpoints],q9_start=time.time())

def run(a):
    global io,torch,np,ab,c2,cl,f,r,fft,post,out,prog
    out=a.out.resolve()
    cache=a.cache.resolve()
    if a.prepare:
        from benchmarks.cryoem.empiar10028_blind_io import prepare
        if (out/'blind_80s_inputs.pt').exists():
            raise FileExistsError('Refusing to replace sanitized inputs')
        prepare(cache,out)
        return
    guard(cache)
    if not a.probe and (out/'run.json').exists()!=(a.resume or a.from_stage0):
        raise ValueError('Use a fresh prepared folder, or --resume only for this run')
    inherit=a.from_stage0 or (a.resume and (out/'run_q9.json').exists())
    runfile=out/('run_q9.json' if inherit else 'run.json')
    q=a.phase1_q or (9 if inherit else 49)
    limit=a.phase1_max_shell
    if a.resume:
        previous=json.loads(runfile.read_text(encoding='utf8'))
        saved_q=9 if 'q9' in previous else 49
        if a.phase1_q is not None and a.phase1_q!=saved_q:
            raise ValueError('Cannot resume with different quadrature')
        q=saved_q
        if limit is not None and limit!=previous['shared_seed_shell']:
            raise ValueError('Cannot resume with a different Phase 1 cutoff')
        limit=previous['shared_seed_shell']
    if a.from_stage0:
        if q!=9:
            raise ValueError('The Stage 0 handoff is for Q9 only')
        parent,progress,handoff=handoff_info(out)
    freeze=a.stage0_auto_freeze
    if a.resume or a.from_stage0:
        saved_freeze=(previous if a.resume else parent).get('stage0_auto_freeze')
        if freeze is not None and freeze!=saved_freeze:
            raise ValueError('Cannot change the Stage 0 freeze policy on resume or handoff')
        freeze=saved_freeze
    if a.probe:
        out=out/'probe'
        out.mkdir(exist_ok=True)
    prog=Progress(out)
    if a.from_stage0:
        prog.start=parent['start']
        prog.peak=progress['peak_gib']
    prog.send('启动','接续 Stage 0 · 加载 Q9 算子' if inherit else '正在加载 80S 算子',now=True)
    try:
        import torch
        import numpy as np
        from scipy import fft
        from benchmarks.cryoem import empiar10028_blind_io as io
        from benchmarks.cryoem import empiar10028_blind_post as post
        from benchmarks.cryoem import run_empiar10028_closed_loop_v2 as cl
        from benchmarks.cryoem import run_empiar10335_fused_blind as f
        from benchmarks.cryoem import empiar10335_fused_refine as r
        from benchmarks.cryoem import empiar10028_q49 as q49
        plan=q49.settings(q,limit or q49.LIMIT)
        f.PIXEL=r.PIXEL=PX
        from triton_cryoem import ab_initio as ab, class2d as c2
        torch.set_num_threads(3)
        torch.set_grad_enabled(False)
        if not torch.version.hip or not torch.cuda.is_available():
            raise RuntimeError('ROCm device unavailable')
        streams=[io.Stream(cache,a.out,h) for h in (0,1)]
        if sum(st.N for st in streams)!=N:
            raise ValueError('Incomplete particle set')
        if a.probe:
            st=streams[0]
            st.N=32
            st.ctf=st.ctf[:32].clone()
            ss=stage0(st,probe=True,auto_freeze=freeze)
            clear()
            v,center=phase1([st],plan,probe_state=ss)
            obs=dense(st)
            ct=ct128(st).to(DEV)
            noise,tau=prior(obs,ct)
            tmp=global_round(st,obs,ct,noise,tau,v,center,0,True)
            local(st,'','local_1',PYRAMID[0],probe_input=tmp)
            prog.send('预检','32 颗粒单批校验完成',1,1,status='complete')
            return
        cfg=dict(n=N,halves=[st.N for st in streams],seed=SEED,white_noise=True,
            source='unaligned compact spectra',prior_pose=False,prior_translation=False,
            external_reference=False,symmetry='C1',box=D0,apix=APIX,stage0=RADII,
            stage0_mode='analytic CNN, half-angle, harmonic reuse, posterior gauge, transported grids',
            stage0_auto_freeze=freeze,stage0_cc_policy=CC_POLICY,
            shared_seed_shell=plan['shared_seed_shell'],shared_limit_A=plan['shared_limit_A'],
            phase1_steps=plan['steps'],
            phase1_batch=q49.BATCH,local_operator='paired E + checked wide M',
            phase2=GLOBALS,pyramid=PYRAMID,final=POLISH,device=torch.cuda.get_device_name(),
            framework=str(torch.__version__),rocm=str(torch.version.hip),
            sanitized_sha256=digest(out/'blind_80s_inputs.pt'),driver_sha256=digest(Path(__file__)))
        cfg[f'q{q}']=plan
        if a.resume:
            if previous['sanitized_sha256']!=cfg['sanitized_sha256'] or previous['driver_sha256']!=cfg['driver_sha256']:
                raise ValueError('Run inputs or code changed')
            prog.start=previous['start']
        else:
            if a.from_stage0:
                if parent['sanitized_sha256']!=cfg['sanitized_sha256'] or parent['halves']!=cfg['halves']:
                    raise ValueError('Stage 0 inputs changed')
                cfg.update(handoff)
            atomic(runfile,dict(cfg,start=prog.start))
        def mark(name):
            stamps[name]=round(time.time()-prog.start,3)
            atomic(out/'timing.json',stamps)
        timepath=out/'timing.json'
        stamps=json.loads(timepath.read_text()) if (a.resume or inherit) and timepath.exists() else {}
        if not inherit:
            for st in streams:
                stage0(st,auto_freeze=freeze)
                clear()
                mark('stage0_half'+str(st.half_id+1))
        phase1(streams,plan,auto_freeze=freeze)
        clear()
        mark('phase1')
        for st in streams:
            global_phase(st,plan)
            clear()
            mark('global_half'+str(st.half_id+1))
        metrics={}
        for j in range(len(GLOBALS)):
            source=f'global_{j+1}'
            metrics[source]=pair(source)
        for j,spec in enumerate([*PYRAMID,POLISH]):
            polish=j==len(PYRAMID)
            label='polished' if polish else f'local_{j+1}'
            for st in streams:
                local(st,source,label,spec,polish)
                clear()
            metrics[label]=pair(label)
            mark(label)
            source=label
        prog.send('后处理','锁定最终半图，计算掩膜与校正 FSC',now=True)
        halves=[]
        hashes={}
        for h in (1,2):
            name=f'polished_half{h}'
            hashes[name]=digest(out/(name+'.pt'))
            halves.append(real_map(load(out/(name+'.pt'))['V']))
        atomic(out/'frozen.json',hashes)
        final=post.postprocess(*halves,APIX,out/'postprocess')
        mark('postprocess')
        atomic(out/'results.json',dict(final=final,rounds=metrics,elapsed=stamps,peak_gib=prog.peak))
        prog.last_fsc=final.get('chen2013_fsc_true_0143_A')
        prog.send('已完成','半图、密度与 FSC 已保存',1,1,status='complete')
    except Paused:
        prog.send('已暂停','保留已完成的检查点',status='paused',now=True)
    except BaseException as e:
        (out/'failure.txt').write_text(traceback.format_exc(),encoding='utf8')
        prog.send('异常',str(e)[:120],status='error',error=f'{type(e).__name__} {e}'[:160],now=True)
        raise

if __name__=='__main__':
    run(args())
