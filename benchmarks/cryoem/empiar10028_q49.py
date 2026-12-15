"""80S, C1, D128. Conditional translation quadrature and rotation-only HT."""
import math
from pathlib import Path
import time

import torch
from benchmarks.cryoem.jitter4 import conditional as cond
from triton_cryoem.ab_initio import fourier_coordinates
from triton_cryoem.bayesian import regularized_gradient_step, strict_lowpass
from triton_cryoem.class2d import box_outer_window
from triton_cryoem.polar_ring_fft import PolarRingScorer, PolarRingGrid

D, K, Q, BATCH = 128, 15, 49, 128
FOV = 360 * 1.34
SEED = 421
EXTENT, SIGMA = 12., 3.6
LOCAL_STEP = 1.  # D128 pixels per axis
# The first four buckets cover all rows once. Shell 20 adds a second pass.
LIMIT = 16
BUCKETS = ((6,512,145), (9,1024,170), (12,2048,185), (16,3072,230), (20,4096,730))
MASK = (36,48)

def settings(q=Q,limit=LIMIT):
    if q not in (9, Q):
        raise ValueError('Expected Q9 or Q49')
    if limit not in (16,20):
        raise ValueError('Phase 1 must end on a complete pass (shell 16 or 20)')
    schedule=tuple(b for b in BUCKETS if b[0]<=limit)
    passes=1 if limit==16 else 2
    grid=(dict(offset_step_px=LOCAL_STEP,offset_extent_px=LOCAL_STEP,
               layout='3x3 dy,dx; absolute centers from Stage 0 raw_mean'+
                      (', then pass 1 S_mean' if passes==2 else ''))
          if q==9 else dict(search_extent_px=EXTENT))
    return dict(steps=sum(n for _,_,n in schedule),batch=BATCH,volume_size=D,
                buckets=schedule,angle_nodes=256,quadrature=q,samples=K,
                mask_E_px=MASK,prior_sigma=SIGMA,ctf_apix=FOV/D,**grid,
                initialization="C1 white noise",seed=SEED,pass_count=passes,
                proposal="half-specific 2D centering, updated by conditional posterior",
                shared_seed_shell=limit,shared_limit_A=FOV/limit,phase2_center="absolute S_mean in D128 px",
                gradient="conditional HT, raw HT weights, posterior phase variance restored",
                estep="quadrant synthesis with shift-contiguous FP32 coefficients")

def offsets9(like):
    axis=torch.arange(-1,2,dtype=like.dtype,device=like.device)*LOCAL_STEP
    return torch.cartesian_prod(axis,axis)

def grid9(center,offsets):
    # Observations are unshifted. Stage 0 only locates the local grid.
    # The nine equal-area nodes share a single absolute displacement prior.
    shifts=center[:,None,:]+offsets[None,:,:]
    log_prior=-shifts.square().sum(-1)/(2*SIGMA**2)
    return shifts.contiguous(),log_prior.log_softmax(1)

def grid49(mass,axis):
    # axis_nodes uses [-10,10] as canonical support. Apply the linear
    # coordinate change to the two node sets and to both physical widths.
    y,dy=cond.axis_nodes(mass[:,0],axis)
    x,dx=cond.axis_nodes(mass[:,1],axis)
    shifts=torch.stack(torch.broadcast_tensors(y[:,:,None],x[:,None,:]),-1).flatten(1,2)
    factor=EXTENT/10.
    shifts=shifts*factor
    area=(dy[:,:,None]*dx[:,None,:]*factor**2).flatten(1)
    log_prior=area.log()-shifts.square().sum(2)/(2*SIGMA**2)
    return shifts.contiguous(),log_prior.log_softmax(1)

def proposal(st,axis):
    good=st["reliable"]
    center=torch.where(good[:,None],st["S"],st["raw_mean"]).clamp(-EXTENT,EXTENT)
    width=torch.where(good,st["sigma"].clamp(.65,1.5),st["sigma"].clamp(1.8,3.6))
    z=(axis-center.to(axis.device)[:,:,None])/width.to(axis.device)[:,None,None]
    return (-.5*z.square()).exp()

def disk_inputs(st,coords,progress,limit):
    # Retain only the independent low frequencies needed by the shared stage.
    # Compact rows are in band/Morton order, not in the order of the scoring disk.
    k=st.count_for_radius(limit)
    lookup={tuple(row):i for i,row in enumerate(
        torch.stack([st.tbl[t][:k] for t in ('kx','ky')],1).tolist())}
    take=torch.tensor([lookup[tuple(c)] for c in coords.tolist()],device='cuda')
    y=torch.empty(st.N,len(coords),device='cuda',dtype=torch.complex64)
    for lo in range(0,st.N,512):
        end=min(lo+512,st.N)
        block=st.read_compact_batch(lo,end,k,torch.device('cuda'))
        y[lo:end]=block.index_select(1,take)
        progress.send('Phase 1',f'半集 {st.half_id+1} · 整理低频观测',end,st.N)
    return y

def scatter_indices(coords):
    x,y=coords.T
    pos=((x==0)&(y>0)).nonzero().flatten()
    return ((y%D)*65+x).cuda(),pos.cuda(),(((-y[pos])%D)*65).cuda()

def dense_batch(y,ix):
    flat=y.new_zeros((len(y),D*65))
    flat.index_copy_(1,ix[0],y)
    flat.index_copy_(1,ix[2],y.index_select(1,ix[1]).conj_physical())
    flat[:,0]=0
    return flat.view(-1,D,65)

def _spectra(states,sizes,limit):
    def pooled(k):
        v=sum(s[k].double()*n for s,n in zip(states,sizes))/sum(sizes)
        # No shared high-frequency fit. Inactive bins are placeholders.
        v[limit+1:]=v[limit]
        return v
    noise,tau=pooled('noise'),pooled('tau')
    scale2=noise[1:limit+1].mean()
    if not all(bool((torch.isfinite(z)&(z>0)).all()) for z in (noise,tau,scale2)):
        raise ValueError('Invalid spectral scale in Stage 0')
    return float(scale2.sqrt()),(noise/scale2).float().cuda(),(tau/scale2).float().cuda()

def train(streams,states,out,prog,save,load,atomic,save_mrc,ct128,probe=False,q=Q,limit=LIMIT):
    config=settings(q,limit)
    passes=config['pass_count']
    path=out/'phase1_seed.pt'
    if not probe and path.exists():
        return
    if (D,K,Q)!=(cond.D,cond.K,cond.Q):
        raise ValueError('Different conditional estimator layout')
    start=time.perf_counter()
    n=sum(st.N for st in streams)
    batches=math.ceil(n/BATCH)
    if not probe and (n!=93396 or config['steps']!=passes*batches):
        raise ValueError('Schedule does not cover the planned complete passes')
    if not probe:
        atomic(out/'phase1_config.json',config)
    scale,noise,tau=_spectra(states,[s.N for s in streams],limit)
    coords=fourier_coordinates(D,limit)
    all_y=torch.cat([disk_inputs(st,coords,prog,limit) for st in streams])
    all_y.div_(scale)
    ix=scatter_indices(coords)
    ct=torch.cat([ct128(st) for st in streams]).cuda()
    if q==9:
        mean=torch.cat([s['raw_mean'] for s in states]).float().cuda()
        if mean.shape!=(n,2) or not torch.isfinite(mean).all():
            raise ValueError('Invalid Stage 0 shift centers')
        offsets=offsets9(mean)
        mass=mean.new_empty(0)
    else:
        axis=torch.arange(-EXTENT+.25,EXTENT,.5,device='cuda')
        mass=torch.cat([proposal(s,axis) for s in states])
        mean=torch.zeros(n,2,device='cuda')
    k=torch.fft.fftfreq(D,device='cuda')*D
    shell=(k[:,None,None]**2+k[None,:,None]**2+torch.arange(65,device='cuda')**2).sqrt().round().long().clamp_max(64)
    prior=(n*tau[shell]).reciprocal()
    support=box_outer_window(D,ndim=3,device='cuda')
    mask=box_outer_window(D,ndim=3,inner_fraction=MASK[0]/64,outer_fraction=MASK[1]/64,device='cuda')
    gen=torch.Generator().manual_seed(SEED)
    rng=torch.Generator(device='cuda').manual_seed(2*SEED)
    v=torch.fft.rfftn(torch.randn((D,)*3,generator=gen).cuda()*(.05/math.sqrt(D**3))).contiguous()
    velocity,metric=torch.zeros_like(v),torch.zeros_like(v.real)
    spread=torch.zeros(n,device='cuda')
    seen=torch.zeros(n,dtype=torch.long,device='cuda')
    orders=[torch.randperm(n,generator=gen).cuda() for _ in range(passes)]
    cp=out/'phase1_partial.pt'
    first,elapsed,history=0,0.,[]
    if not probe and cp.exists():
        old=load(cp)
        if old.get('quadrature',Q)!=q or old.get('shared_seed_shell',20)!=limit:
            raise ValueError('Different translation grid or frequency limit in checkpoint')
        first,elapsed,history=old['step'],old['elapsed'],old['history']
        v,velocity,metric,mass,mean,spread,seen,noise=[old[key].cuda() for key in
             ('V','velocity','metric','mass','mean','spread','seen','noise')]
        rng.set_state(old['rng'])
        del old
    schedule=[(limit,512,1)] if probe else config['buckets']
    steps=sum(it for _,_,it in schedule)
    fft=lambda x:torch.fft.rfftn(torch.fft.ifftshift(x))
    real=lambda x:torch.fft.fftshift(torch.fft.irfftn(x,s=(D,)*3))
    base=0
    for radius,views,num in schedule:
        if base+num<=first:
            base+=num
            continue
        prog.send('Phase 1',f'C1 · Q{q} · K15 · {views} 视角 · {FOV/radius:.1f} Å',max(base,first),steps,now=True)
        grid=PolarRingGrid(D,radius=radius,n_rings=2*radius,bandlimit=63,n_phi=256,device='cuda')
        c=fourier_coordinates(D,radius,device='cuda')
        sh=c.float().norm(dim=-1).round().long()
        count=torch.bincount(sh,minlength=65).float()
        act=count>0
        act[0]=False
        for step in range(max(base,first),base+num):
            t=step+1
            turn,batch=divmod(step,batches)
            ids=orders[turn][batch*BATCH:(batch+1)*BATCH]
            raw=dense_batch(all_y.index_select(0,ids),ix)
            pars=ct[ids]
            shifts,lp=grid9(mean[ids],offsets) if q==9 else grid49(mass[ids],axis)
            scorer=PolarRingScorer(fft(real(v)*mask),grid=grid,n_views=views,
                oversample=2,matrix_dtype=torch.float16,active_radius=radius)
            stats={}
            rot,post,ht=cond.marginal_draw(scorer,raw,pars,shifts,lp,noise,rng,
                check=probe and q==9,stats=stats,factorized=True,coeff_storage='fp32')
            del scorer
            weights=ht/ht.sum(1,keepdim=True)
            prob=(weights[:,:,None]*post).sum(1)
            mu=(prob[:,:,None]*shifts).sum(1)
            mean[ids]=mu
            width=(.5*(prob*(shifts-mu[:,None]).square().sum(2)).sum(1)).sqrt()
            spread[ids]=width
            seen[ids]+=1
            if q==Q:
                smooth=.85 if radius<=12 else .65
                proposal_kernel=(-.5*((shifts[:,:,:,None]-axis)/smooth).square()).exp()
                mass[ids]=(prob[:,:,None,None]*proposal_kernel).sum(1)
            # Self-normalization is only for diagnostics and the next grid.
            g,h,power=cond.accumulate(v,raw,pars,c,sh,noise,rot,post,ht,shifts)
            if probe:
                ref=cond.accumulate(v,raw,pars,c,sh,noise,rot,post,ht,shifts,legacy_ht=True)
                err=[float((a-b).norm()/b.norm().clamp_min(1e-15)) for a,b in zip((g,h,power),ref)]
                if not all(math.isfinite(x) and x<.005 for x in err):
                    raise ArithmeticError(f'Q{q} HT validation '+str(err))
                atomic(out/'ht_check.json',dict(relative_l2=err,n=len(ids),radius=radius,quadrature=q))
            velocity.lerp_(g,.1)
            metric.lerp_(h,.1)
            bias=1-.9**t
            v=regularized_gradient_step(v,velocity/bias,metric/bias,prior,rate=.35*(1+step/240)**(-.6))
            v=strict_lowpass(fft(real(strict_lowpass(v,radius))*support),radius).contiguous()
            sums=torch.zeros_like(count).scatter_add_(0,sh,power)
            rate=len(ids)/n
            noise[act]=((1-rate)*noise[act]+rate*sums[act]/count[act]).clamp_min(1.e-5)
            norm=float(v.norm())
            if not math.isfinite(norm) or norm==0 or not torch.isfinite(mu).all() or not torch.isfinite(noise).all():
                raise ArithmeticError(f'Nonfinite conditional estimate at step {t}')
            history.append(dict(step=t,seconds=elapsed+time.perf_counter()-start,radius=radius,
                    views=views,batch=len(ids),norm=norm,ht=float(ht.sum(1).mean()),
                    ess=float(weights.square().sum(1).reciprocal().median()),
                    captured=float(stats['captured_mass'].median()),median_sigma=float(width.median()),
                    shift_median=float(mu.norm(dim=-1).median())))
            if probe:
                return v*scale,mean
            if q==9:
                history[-1].update(center_mass=float(prob[:,4].mean()),
                    median_correction_px=float((mu-shifts[:,4]).norm(dim=-1).median()))
            prog.send('Phase 1',f'Q{q} · K15 · {views} 视角 · {FOV/radius:.1f} Å · 第 {turn+1}/{passes} 遍',t,steps)
            if t%20==0 or t==1 or t==base+num:
                prog.showmap(real(v).cpu().numpy())
                atomic(out/'phase1_trajectory.json',history)
            if t==base+num:
                save_mrc(out/f'phase1_{t:04d}.mrc',real(v*scale).cpu().numpy(),FOV/D)
                save(out/f'phase1_{t:04d}.pt',dict(V=(v*scale).cpu(),S_mean=mean.cpu(),
                        sigma=spread.cpu(),visits=seen.cpu(),radius=radius,step=t))
            if t%100==0 or t==base+num:
                save(cp,dict(V=v.cpu(),velocity=velocity.cpu(),metric=metric.cpu(),quadrature=q,shared_seed_shell=limit,
                    mass=mass.cpu(),mean=mean.cpu(),spread=spread.cpu(),seen=seen.cpu(),
                    noise=noise.cpu(),rng=rng.get_state(),step=t,history=history,
                    elapsed=elapsed+time.perf_counter()-start))
        base+=num
    if not bool((seen==passes).all()):
        raise ValueError('Incomplete 80S coverage')
    seed=strict_lowpass(v*scale,limit).contiguous()
    save_mrc(out/'phase1_seed.mrc',real(seed).cpu().numpy(),FOV/D)
    save(path,dict(V=seed.cpu(),radius=limit,S_mean=mean.cpu(),sigma=spread.cpu(),
            visits=seen.cpu(),row_ids=torch.cat([s.row_ids for s in streams]),
            scale=scale,shift_units='px@128',symmetry='C1'))
    atomic(out/'phase1.json',dict(scale=scale,settings=config,covered_once=int((seen==1).sum()),
                                  covered_twice=int((seen==2).sum()),
                                  elapsed=elapsed+time.perf_counter()-start))
