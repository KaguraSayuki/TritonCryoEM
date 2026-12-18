"""Streaming shift marginal for the dedicated half-run. No oracle inputs."""
import math
import torch
from triton_cryoem.polar_ring_fft import triton, gumbel_ht_weights, _static_harmonic_mm, _quadrant_coefficients
from triton_cryoem.ab_initio import _gradient, evaluate_ctf, fourier_coordinates, project_fourier

D, K, Q, A = 128, 15, 49, 256

# The translation quadrature and CLI helpers are also used on CPU-only hosts.
if triton is not None:
    import triton.language as tl
    from triton_cryoem.polar_ring_fft import _polar_synthesize_rows
    from triton_cryoem._polar_row_topk import _synthesize

    @triton.jit
    def _reduce_shift(C,E,F,P,L,Z,V:tl.constexpr, NQ:tl.constexpr, NA:tl.constexpr,
                      H:tl.constexpr, BM:tl.constexpr, SPLIT:tl.constexpr):
        # One workgroup per (particle,view). Only one small view shard is materialized.
        n, v = tl.program_id(0),tl.program_id(1)
        a = tl.arange(0,NA)
        mx = tl.full((NA,),-float('inf'),tl.float32)
        sm = tl.zeros((NA,),tl.float32)
        for block in range(tl.cdiv(NQ,BM)):
            q = block*BM+tl.arange(0,BM)
            rows = q*V+v
            score = _polar_synthesize_rows(C,E,F,P,n,rows,q<NQ,NQ,V,H,NA,
                         1.,SPLIT,BM,128,NQ*V*H,H,1,0,True,NQ,1)
            tl.store(L+((n*NQ*V+rows[:,None])*NA+a[None,:]),score,q[:,None]<NQ)
            new = tl.maximum(mx,tl.max(score,0))
            sm = sm*tl.exp(mx-new)+tl.sum(tl.exp(score-new[None,:]),0)
            mx = new
        tl.store(Z+(n*V+v)*NA+a,mx+tl.log(sm))

    @triton.jit
    def _quadrant_shifts(C, E, F, P, L, Z, Selected, V: tl.constexpr,
                         NQ: tl.constexpr, SH: tl.constexpr, KEEP: tl.constexpr,
                         BM: tl.constexpr, VIEW_FIRST: tl.constexpr = False, RA=None, RB=None,
                         SHIFT_CONTIGUOUS: tl.constexpr = False):
        # C already has layout [64, B*Q, V]. A full pass computes the shift
        # marginal for every angle. Replay exactly the same FP32 contractions
        # for the selected orientations, retaining just their Q conditional logits.
        # For the dense pass adjacent views read neighboring complex values.
        # Schedule them together so the same cache line serves multiple groups.
        if VIEW_FIRST:
            j, n = tl.program_id(0), tl.program_id(1)
        else:
            n, j = tl.program_id(0), tl.program_id(1)
        a = tl.arange(0, 256)
        if Selected is None:
            v = j
            mx = tl.full((256,), -float('inf'), tl.float32)
            sm = tl.zeros((256,), tl.float32)
        else:
            index = tl.load(Selected + n*KEEP + j).to(tl.int32)
            v = index // 256
        for block in range(tl.cdiv(NQ, BM)):
            q = block*BM + tl.arange(0, BM)
            # Never load an out-of-range shift, including for the final particle.
            rows = tl.where(q < NQ, q, 0)*V + v
            scores = _synthesize(C, E, F, P, n, rows, 0, NQ, V, NQ*V, SH,
                                 1., True, NQ, 1, False, True, RA, RB, SHIFT_CONTIGUOUS)
            if Selected is None:
                scores = tl.where(q[:, None] < NQ, scores, -float('inf'))
                if L is not None:
                    if n < 2:
                        tl.store(L + (n*NQ*V + rows[:, None])*256 + a[None, :], scores,
                                 q[:, None] < NQ)
                new = tl.maximum(mx, tl.max(scores, 0))
                sm = sm*tl.exp(mx-new) + tl.sum(tl.exp(scores-new[None, :]), 0)
                mx = new
            else:
                value = tl.max(tl.where(a[None, :] == index % 256, scores, -float('inf')), 1)
                tl.store(L + (n*KEEP + j)*NQ + q, value, q < NQ)
        if Selected is None:
            tl.store(Z + (n*V + v)*256 + a, mx + tl.log(sm))


def parse_fit_args(parser):
    """Shared GPU options for the conditional Phase 1 entry points."""
    parser.add_argument("--factorized-estep", action="store_true",
                        help="Use quadrant synthesis with the original view-contiguous FP32 layout")
    parser.add_argument("--shift-contiguous", action="store_true",
                        help="Use shift-contiguous FP32 coefficients (default for 49 GPU shifts)")
    parser.add_argument("--fp16-coefficients", action="store_true",
                        help="Use scaled FP16 shift-contiguous coefficients")
    parser.add_argument("--legacy-estep", action="store_true",
                        help="Materialize all conditional logits with the original E step")
    parser.add_argument("--legacy-ht", action="store_true",
                        help="Use the original chunked conditional gradient")
    args = parser.parse_args()
    if args.legacy_estep and (args.factorized_estep or args.fp16_coefficients or args.shift_contiguous):
        parser.error("--legacy-estep conflicts with quadrant synthesis options")
    if getattr(args, "cpu", False) and (args.fp16_coefficients or args.shift_contiguous):
        parser.error("shift-contiguous scoring requires a GPU")
    return args


def _draw_mode(nq, eligible, factorized, coeff_storage):
    if factorized is None:
        factorized = eligible and (nq in (9, Q) or coeff_storage is not None)
        if factorized and coeff_storage is None:
            coeff_storage = "fp32"
    fast = factorized and eligible
    if coeff_storage is not None and (not fast or coeff_storage not in ("fp16", "fp32")):
        raise ValueError("coeff_storage requires fp16 or fp32 and active quadrant synthesis")
    return fast, coeff_storage


def operator_options(args, nq=Q):
    gpu = not getattr(args, "cpu", False)
    storage = "fp32" if getattr(args, "shift_contiguous", False) else None
    if getattr(args, "fp16_coefficients", False):
        storage = "fp16"
    fast = None
    if getattr(args, "legacy_estep", False):
        fast = False
    elif getattr(args, "factorized_estep", False) or storage is not None:
        fast = True
    fast, storage = _draw_mode(nq, gpu, fast, storage)
    return dict(factorized_estep=fast, coeff_storage=storage,
                legacy_ht=not gpu or not torch.version.hip or getattr(args, "legacy_ht", False))


def marginal_draw(model, raw, ct, shifts, logp, noise, rng, check=False, *, stats=None,
                  factorized=None, view_first=True, coeff_storage=None, split_synthesis=False):
    """Marginalize shifts before drawing orientations. Keep the RNG and tile order.

    The optional split synthesis uses high and low parts of the coefficients
    and basis in the dense CUDA reduction. Keep the original single product
    for callers that do not request it.
    """
    if triton is None and raw.is_cuda:
        raise RuntimeError("The ROCm polar marginal requires Triton")
    b = len(raw)
    nq = shifts.shape[1]
    if shifts.shape != (b, nq, 2) or logp.shape != (b, nq) or nq not in (1, 9, Q):
        raise ValueError("expected one fixed shift, a 3x3 or a 7x7 shift grid per image")
    ring = model.grid.coords.norm(dim=-1).round().long()
    fast, coeff_storage = _draw_mode(nq, raw.is_cuda and model.matrix_dtype == torch.float16,
                                     factorized, coeff_storage)
    if split_synthesis and (not raw.is_cuda or fast):
        raise ValueError("Split synthesis requires the dense CUDA reduction")
    prep = model.prepare_observations(raw,ct,shifts=shifts,weights=1/noise[ring],
                                     shift_chunk_size=nq,real_fft=fast)
    [(qlo,qhi,dynamic)] = prep.cross_harmonics
    v = 128
    nv = len(model.base_rotations)
    assert nv%v == 0 and qhi==nq and model.grid.bandlimit==63 and model.grid.n_phi==A
    batch = torch.arange(b,device=raw.device)[:,None]
    logits = None
    if fast:
        basis = torch.nn.functional.pad(model._synthesis_basis.to(torch.float16), (0, 0, 0, 1))
    else:
        logits = torch.empty((b,nq,v,A),device=raw.device)
    z = torch.empty((b,v,A),device=raw.device)
    lists = []
    partition = []
    lp = logp.contiguous()
    for lo in range(0,nv,v):
        en = model._energy_from_harmonics(prep.energy_harmonics,lo,lo+v,half_only=fast).contiguous()
        ra = rb = c = None
        if coeff_storage is None or (check and lo == 0):
            full = _static_harmonic_mm(dynamic,model._cross_bank,model.matrix_dtype,lo,lo+v)
            c = full.permute(1,2,0).reshape(b,nq,v,64)
            cross = torch.view_as_real(full)
            del full
        if coeff_storage is not None:
            cross, ra, rb = _quadrant_coefficients(dynamic, model._cross_bank, lo, lo+v,
                                                    coeff_storage, shift_contiguous=True)
        if not fast:
            c = c.contiguous()
        if fast:
            if check and lo == 0:
                logits = z.new_empty((min(2, b), nq, v, A))
            grid = (v, b) if view_first else (b, v)
            _quadrant_shifts[grid](cross, en, basis, lp,
                logits, z, None, v, nq, cross.stride(0)//2, K+1, 32, view_first, ra, rb,
                coeff_storage is not None, num_warps=4, num_stages=1)
        elif raw.is_cuda:
            _reduce_shift[(b,v)](torch.view_as_real(c),en,model._synthesis_basis,lp,logits,z,
                                 v,nq,A,64,32,split_synthesis,num_warps=4,num_stages=1)
        else:
            # Reference path for the single-batch CPU smoke test.
            logits.copy_(torch.fft.irfft(c,n=A,dim=-1))
            logits.mul_(2*math.pi/A).sub_(.5*en[:,None]).add_(lp[:,:,None,None])
            z.copy_(logits.logsumexp(1))
        if raw.is_cuda and check and lo == 0:
            energy = en[:2].repeat(1, 1, 2) if fast else en[:2]
            ref = torch.fft.irfft(c[:2].contiguous(),n=A,dim=-1)*(2*math.pi/A)-.5*energy[:,None]+lp[:2,:,None,None]
            err = (logits[:2]-ref).abs()
            rel = float(err.norm()/ref.norm().clamp_min(1e-7))
            lse_err = float((z[:2]-logits[:2].logsumexp(1)).abs().max())
            print('First tile Fourier relative error / LSE abs error',rel,lse_err,flush=True)
            assert rel < .01 and lse_err < .001
            if fast:
                logits = None
        s = z.flatten(1).double()
        partition.append(s.logsumexp(1))
        u = torch.rand(s.shape,dtype=torch.float64,device=raw.device,generator=rng)
        val,idx = (s-(-u.clamp_min_(1.e-100).log_()).log_()).topk(K+1,1)
        if fast:
            ls = z.new_empty((b, K+1, nq))
            _quadrant_shifts[(b, K+1)](cross, en, basis, lp,
                ls, None, idx.contiguous(), v, nq, cross.stride(0)//2, K+1, 32, False, ra, rb,
                coeff_storage is not None, num_warps=4, num_stages=1)
        else:
            ls = logits.permute(0,2,3,1)[batch,idx//A,idx%A]
        lists.append((val,idx+lo*A,s.gather(1,idx),ls))
        del c,cross,s,u
    ranks,indices,plain,scores = (torch.cat(x,1) for x in zip(*lists))
    order = ranks.topk(K+1,1).indices
    total = torch.stack(partition,1).logsumexp(1)
    threshold = ranks.gather(1,order[:,K:])-total[:,None]
    chosen = order[:,:K]
    if stats is not None:
        # Posterior probability of the sampled rotations, before HT correction.
        stats["captured_mass"] = (plain.gather(1,chosen)-total[:,None]).exp().sum(1)
    ht = gumbel_ht_weights(plain.gather(1,chosen)-total[:,None],threshold)
    ids = indices.gather(1,chosen)
    post = scores[batch,chosen].softmax(-1)
    frame = model.base_rotations[ids//A]
    angle = model.grid.angles[ids%A]
    co,si = angle.cos()[...,None], angle.sin()[...,None]
    rot = torch.stack((frame[...,0]*co+frame[...,1]*si,
                       -frame[...,0]*si+frame[...,1]*co,frame[...,2]),-1)
    return rot,post,ht.float()

def accumulate(v, raw, ct, coords, shells, noise, rot, post, ht, shifts, *, legacy_ht=False):
    """Same conditional complex phase, HT weights and noise moment as v1."""
    D = v.shape[0]
    if v.shape != (D, D, D//2+1) or raw.shape[1:] != (D, D//2+1):
        raise ValueError("Mismatched volume and particle Fourier boxes")
    compact = raw[:, coords[:, 1] % D, coords[:, 0]].contiguous()
    angles = (2*math.pi/D) * (shifts @ coords[:, [1, 0]].float().T)
    phase = torch.complex(torch.bmm(post, angles.cos()), torch.bmm(post, angles.sin()))
    aligned = (compact[:, None] * phase).flatten(0, 1)
    rotations = rot.flatten(0, 1).contiguous()
    weights = (ht*K).flatten().contiguous()
    if v.is_cuda and torch.version.hip and not legacy_ht:
        from triton_cryoem._mstep import ht_gradient
        # The kernel averages over B*K rows. Multiplying HT by K above
        # therefore preserves the original sum over K divided by B.
        center = torch.bmm(post, shifts)
        neg = -(2*math.pi/D) * (center @ coords[:, [1, 0]].float().T)
        effective = aligned * torch.polar(torch.ones_like(neg), neg).flatten(0, 1)
        method = "factorized" if len(coords) <= 384 else "axes"
        grad, metric, power, _ = ht_gradient(
            v, effective, coords, ct.repeat_interleave(K, 0), rotations[:, None],
            center.reshape(-1, 1, 2), weights[:, None], noise[shells], method=method)
        # Restore E|Y|² after evaluating the residual at the mean complex
        # observation. The posterior over translations is not a point mass.
        variance = compact.abs().square()[:, None] - effective.view(len(raw), K, -1).abs().square()
        power.add_((variance * ht[:, :, None]).sum((0, 1)) / len(raw))
        return grad, metric, power

    ctf = evaluate_ctf(ct, coords, D)
    grad, metric = torch.zeros_like(v), torch.zeros_like(v.real)
    power = shifts.new_zeros(len(coords))
    nr = len(rotations)
    zero = shifts.new_zeros((nr, 2))
    for lo in range(0, nr, 128):
        hi = min(lo+128, nr)
        sl = slice(lo, hi)
        which = torch.arange(lo, hi, device=raw.device) // K
        cc = ctf[which]
        g, h, _ = _gradient(v, aligned[sl], coords, cc, ct[which].contiguous(),
                            rotations[sl], zero[sl], D, v.is_cuda, frequency_weights=1/noise[shells],
                            particle_weights=weights[sl])
        grad += g * ((hi-lo)/nr)
        metric += h * ((hi-lo)/nr)
        pred = cc * project_fourier(v, rotations[sl], coords)
        residual = compact[which].abs().square() + pred.abs().square() - 2*(aligned[sl]*pred.conj()).real
        power += (residual * weights[sl, None]).sum(0)/nr
    return grad, metric, power


def axis_nodes(mass, axis):
    # Seven cells per axis covering the entire interval. Only the node density
    # depends on the proposal. Midpoint quadrature uses physical cell areas.
    density = .5*mass/mass.sum(-1,keepdim=True)+.5/len(axis)
    cdf = torch.nn.functional.pad(density.cumsum(-1),(1,0))
    pct = (torch.arange(1,7,device=axis.device)/7).expand(len(mass),-1).contiguous()
    j = torch.searchsorted(cdf,pct).sub(1).clamp(0,len(axis)-1)
    edge = -10+(j+(pct-cdf.gather(1,j))/density.gather(1,j))*20/len(axis)
    edge = torch.cat([torch.full_like(edge[:,:1],-10),edge,torch.full_like(edge[:,:1],10)],1)
    return (edge[:,1:]+edge[:,:-1])*.5, edge.diff()

def make_grid(mass,axis):
    y,dy = axis_nodes(mass[:,0],axis)
    x,dx = axis_nodes(mass[:,1],axis)
    sh = torch.stack(torch.broadcast_tensors(y[:,:,None],x[:,None,:]),-1).flatten(1,2)
    lp = -sh.square().sum(-1)/(2*3.5**2)+(dy[:,:,None]*dx[:,None,:]).flatten(1).log()
    return sh,lp.log_softmax(-1)

def initialize(obs,cp,noise,axis):
    # CTF-matched radial low-pass envelopes. Integrate over signed amplitude
    # with a scale proportional to inverse template norm. Proposal use only.
    D = obs.shape[-2]
    if D <= 20 or obs.shape[1:] != (D,D//2+1):
        raise ValueError("Expected rFFT box covering the +/-10 pixel proposal")
    c = fourier_coordinates(D,8,device=obs.device)
    c = c[c.square().sum(1)>0]
    r = c.float().norm(dim=-1)
    rad = torch.tensor([7.,10.,13.],device=obs.device)
    env = torch.exp(-.5*(2*math.pi/D*rad[:,None]*r)**2)
    pos = torch.arange(-10,11,device=obs.device)
    output = []
    for start in range(0,len(obs),256):
        sl = slice(start,start+256)
        y = obs[sl,c[:,1]%D,c[:,0]]
        ctf = evaluate_ctf(cp[sl],c,D)
        pred = ctf[:,None]*env
        inv = 1/noise[r.round().long()]
        norm = (2*pred.square()*inv).sum(-1).clamp_min(1.e-8)
        buf = y.new_zeros((len(y),3,D,D//2+1))
        buf[:,:,c[:,1]%D,c[:,0]] = y[:,None]*pred*inv*(1+(c[:,0]==0).float())
        corr = torch.fft.irfft2(buf,norm='forward')[:,:,pos[:,None]%D,pos[None,:]%D]
        score = (.25*corr.square()/norm[...,None,None]).logsumexp(1)
        score -= (pos[:,None]**2+pos[None,:]**2)/(2*3.5**2)
        mass = score.flatten(1).softmax(1).view(-1,21,21)
        p = torch.stack((mass.sum(2),mass.sum(1)),1)
        blur = torch.exp(-.5*((pos[:,None]-axis)/1.6)**2)
        output.append(p@blur)
    return torch.cat(output)
