"""Post-hoc evaluation only, after verification of a frozen blind manifest.

Importing this module performs no data access. The command checks completion,
the manifest's externally recorded SHA-256, and every frozen artifact before
opening any reference map, oracle pose table, or historical Phase 1 output.
It must run in a new process, separate from guarded blind reconstruction.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import posixpath
import sys
import time

import numpy as np

REPO = Path(__file__).resolve().parents[2]
DATA = Path("/mnt/f/triton_cryoem_data/empiar_10335_blind")
OUT = DATA / "blind/fused_wmma_v4"
sys.path.insert(0,str(REPO))


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda:stream.read(8*1024**2),b""):
            digest.update(block)
    return digest.hexdigest()


def _contained(root, relative):
    root = Path(root).resolve()
    candidate = (root / relative).resolve()
    if not candidate.is_relative_to(root) or candidate == root:
        raise ValueError("Manifest path escapes its declared root")
    return candidate


def verify_frozen_manifest(output, data, repo, expected_sha256=None):
    """Fail closed before a caller may read any quarantined evaluation input."""
    output,data,repo = Path(output),Path(data),Path(repo)
    manifest_path = output/"blind_manifest.json"
    if expected_sha256 is None:
        expected_sha256 = (output/"blind_manifest.sha256").read_text().split()[0]
    if (len(expected_sha256) != 64 or
            any(c not in "0123456789abcdefABCDEF" for c in expected_sha256)):
        raise ValueError("A frozen SHA-256 digest is required")
    actual = sha256(manifest_path)
    if actual != expected_sha256.lower():
        raise ValueError("Blind manifest SHA-256 mismatch")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("completed") is not True:
        raise ValueError("Blind reconstruction is not complete")
    branches = manifest.get("branches",[])
    complete = {"complete","completed"}
    if not any(str(b.get("name","")).lower() == "c1" and b.get("state") in complete for b in branches):
        raise ValueError("Completed C1 branch is required")
    if any(b.get("state") not in complete | {"no_detection"} for b in branches):
        raise ValueError("A blind branch is unfinished")
    for section,root in (("files",output),("inputs",data/"blind"),("sources",repo)):
        entries = manifest.get(section)
        if not isinstance(entries,dict) or not entries:
            raise ValueError("Manifest must freeze files, inputs and sources")
        for relative,item in entries.items():
            path = _contained(root,relative)
            digest = item if isinstance(item,str) else item["sha256"]
            if isinstance(item,dict) and "size_bytes" in item and path.stat().st_size != item["size_bytes"]:
                raise ValueError("Frozen artifact size mismatch: "+relative)
            if sha256(path) != digest:
                raise ValueError("Frozen artifact SHA-256 mismatch: "+relative)
    order = manifest.get("particle_order",{})
    if (order.get("input") != "blind_no_poses_no_shifts.star" or
            order.get("identity_field") != "_rlnImageName" or
            order.get("input") not in manifest["inputs"]):
        raise ValueError("Frozen particle identity/order declaration is required")
    for branch in branches:
        if branch["state"] in complete:
            for name in [branch["final_map"],branch["assignments"],*branch["half_maps"]]:
                if name not in manifest["files"]:
                    raise ValueError("Final branch artifact was not frozen: "+name)
    return manifest,actual


def pearson_cc(a,b,mask=None):
    """Strict zero-mean Pearson correlation, with means taken inside support."""
    a,b = np.asarray(a,np.float64),np.asarray(b,np.float64)
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Pearson inputs must be finite with matching shapes")
    support = np.ones(a.shape,bool) if mask is None else np.asarray(mask) > .5
    if support.shape != a.shape:
        raise ValueError("Mask shape must match maps")
    x,y = a[support],b[support]
    if len(x) < 2:
        return None
    x,y = x-x.mean(),y-y.mean()
    denominator = np.linalg.norm(x)*np.linalg.norm(y)
    return None if denominator == 0 else float(np.dot(x,y)/denominator)


def shell_fsc(a,b):
    a,b = np.asarray(a,np.float64),np.asarray(b,np.float64)
    if a.shape != b.shape or a.ndim != 3 or len(set(a.shape)) != 1:
        raise ValueError("FSC requires matching cubic maps")
    d = len(a)
    fa,fb = np.fft.rfftn(a-a.mean()),np.fft.rfftn(b-b.mean())
    k = np.fft.fftfreq(d)*d
    z,y,x = np.meshgrid(k,k,np.arange(d//2+1),indexing="ij")
    shells = np.rint(np.sqrt(x*x+y*y+z*z)).astype(int)
    selected = shells <= d//2
    mult = np.full(x.shape,2.)
    mult[:,:,0] = 1
    if d%2 == 0:
        mult[:,:,-1] = 1
    def bins(value):
        return np.bincount(shells[selected],weights=(value*mult)[selected],minlength=d//2+1)
    denominator = np.sqrt(bins(abs(fa)**2)*bins(abs(fb)**2))
    return np.divide(bins((fa*fb.conj()).real),denominator,
        out=np.zeros_like(denominator),where=denominator>1e-30)


def fsc_crossing(curve,threshold,pixel,*,box_size=None,start_shell=2):
    """First downward crossing; return None for below-start or Nyquist censoring."""
    curve = np.asarray(curve,np.float64)
    d = 2*(len(curve)-1) if box_size is None else box_size
    if (pixel <= 0 or len(curve) <= start_shell or not np.isfinite(curve).all()
            or curve[start_shell] < threshold):
        return None
    for j in range(start_shell+1,len(curve)):
        if curve[j] < threshold:
            position = j-1+(curve[j-1]-threshold)/(curve[j-1]-curve[j])
            return float(d*pixel/position)
    return None


def curve_metrics(curve,pixel,box_size):
    curve = np.asarray(curve)
    return dict(shell_values=curve,FSC05_A=fsc_crossing(curve,.5,pixel,box_size=box_size),
        FSC0143_A=fsc_crossing(curve,.143,pixel,box_size=box_size),
        values_at_resolution_A={str(res):float(np.interp(box_size*pixel/res,np.arange(len(curve)),curve))
            if box_size*pixel/res <= len(curve)-1 else None for res in (6.,4.,3.)},
        nyquist_A=2*pixel,crossing_rule="first downward crossing from shell2; None is not a resolution claim")


def lowpass(volume,resolution,pixel):
    d = len(volume)
    k = np.fft.fftfreq(d)*d
    z,y,x = np.meshgrid(k,k,np.arange(d//2+1),indexing="ij")
    radius = np.sqrt(x*x+y*y+z*z)
    cutoff = d*pixel/resolution
    window = .5+.5*np.cos(np.pi*np.clip((radius-cutoff)/2,0,1))
    return np.fft.irfftn(np.fft.rfftn(volume)*window,s=volume.shape,axes=(0,1,2)).real


def evaluation_mask(volume,pixel):
    from scipy import ndimage
    smoothed = lowpass(volume,15.,pixel)
    support = abs(smoothed) > .12*abs(smoothed).max()
    support = ndimage.binary_dilation(support,iterations=3)
    distance = ndimage.distance_transform_edt(~support)
    return .5+.5*np.cos(np.pi*np.clip(distance/6.,0,1))


def transform_volume(volume,orthogonal,translation,*,order=3,output_shape=None):
    """O,t map moving→fixed coordinates; arrays and translations are in z,y,x."""
    from scipy import ndimage
    volume = np.asarray(volume)
    orthogonal,translation = np.asarray(orthogonal),np.asarray(translation)
    output_shape = volume.shape if output_shape is None else tuple(output_shape)
    center = np.asarray(volume.shape)//2
    out_center = np.asarray(output_shape)//2
    return ndimage.affine_transform(volume,orthogonal.T,
        offset=center-orthogonal.T@(out_center+translation),output_shape=output_shape,
        order=order,mode="constant",cval=0,prefilter=order>1)


def fft_translation(moving,fixed):
    """Integer periodic translation that maps moving to fixed; no density offsets."""
    moving = np.asarray(moving)-np.mean(moving)
    fixed = np.asarray(fixed)-np.mean(fixed)
    corr = np.fft.irfftn(np.fft.rfftn(fixed)*np.fft.rfftn(moving).conj(),s=moving.shape,axes=(0,1,2))
    index = np.array(np.unravel_index(np.argmax(corr),corr.shape))
    shape = np.asarray(moving.shape)
    return np.where(index>shape//2,index-shape,index).astype(float)


def _resize_centered(volume,size):
    from scipy import ndimage
    scale = len(volume)/size
    offset = np.asarray(volume.shape)//2-scale*(np.full(3,size)//2)
    return ndimage.affine_transform(volume,np.eye(3)*scale,offset=offset,
        output_shape=(size,)*3,order=1).astype(np.float32)


def align_o3(moving,fixed,*,pixel=1.072,n_rotations=8192,device="auto"):
    """Finite SO3 bank × both hands × all FFT translations, then local 6DOF fit."""
    from scipy import optimize
    from scipy.spatial.transform import Rotation
    import torch
    import torch.nn.functional as functional
    started = time.perf_counter()
    device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    d,coarse = len(moving),24
    m,f = _resize_centered(lowpass(moving,8.,pixel),coarse),_resize_centered(lowpass(fixed,8.,pixel),coarse)
    m,f = m-m.mean(),f-f.mean()
    mt,ft = torch.as_tensor(m,device=device),torch.as_tensor(f,device=device)
    ff = torch.fft.rfftn(ft)
    rotations = Rotation.random(n_rotations,random_state=2090710335).as_matrix()
    rotations[0] = np.eye(3)
    bank = torch.as_tensor(rotations,device=device,dtype=torch.float32)
    axis = torch.arange(coarse,device=device)-coarse//2
    coords = torch.stack(torch.meshgrid(axis,axis,axis,indexing="ij"),-1).float()
    candidates = []
    for hand in (1,-1):
        mirror = torch.diag(torch.tensor([float(hand),1.,1.],device=device))
        for lo in range(0,n_rotations,32):
            matrices = bank[lo:lo+32]@mirror
            sample = torch.einsum("...j,bjk->b...k",coords,matrices)+coarse//2
            grid = sample.flip(-1)*2/(coarse-1)-1
            rotated = functional.grid_sample(mt[None,None].expand(len(matrices),1,coarse,coarse,coarse),
                grid,mode="bilinear",padding_mode="zeros",align_corners=True)[:,0]
            rotated -= rotated.mean((-3,-2,-1),keepdim=True)
            corr = torch.fft.irfftn(ff[None]*torch.fft.rfftn(rotated,dim=(-3,-2,-1)).conj(),
                s=(coarse,)*3,dim=(-3,-2,-1))
            norm = rotated.flatten(1).norm(dim=1)*ft.norm()
            score,index = (corr.flatten(1)/norm[:,None].clamp_min(1e-30)).max(1)
            for j in score.topk(min(2,len(score))).indices.tolist():
                flat = int(index[j])
                shift = np.array([flat//coarse**2,flat//coarse%coarse,flat%coarse])
                shift = np.where(shift>coarse//2,shift-coarse,shift)*d/coarse
                candidates.append((float(score[j]),matrices[j].cpu().numpy(),shift,hand))
    candidates.sort(key=lambda row:-row[0])
    seeds = []
    for row in candidates:
        if all(row[3] != other[3] or np.linalg.norm(row[1]-other[1])>.25 for other in seeds):
            seeds.append(row)
        if len(seeds) == 8:
            break
    a,b = _resize_centered(lowpass(moving,6.,pixel),40),_resize_centered(lowpass(fixed,6.,pixel),40)
    fits = []
    for _,matrix,shift,hand in seeds:
        def objective(parameters):
            trial = transform_volume(a,Rotation.from_rotvec(parameters[:3]).as_matrix()@matrix,
                                     parameters[3:]*40/d,order=1)
            cc = pearson_cc(trial,b)
            return 1. if cc is None else -cc
        result = optimize.minimize(objective,np.r_[np.zeros(3),shift],method="Powell",
            options=dict(maxiter=40,xtol=.001,ftol=1e-7))
        fits.append((-float(result.fun),Rotation.from_rotvec(result.x[:3]).as_matrix()@matrix,
                     result.x[3:],hand,bool(result.success)))
    fits.sort(key=lambda row:-row[0])
    _,matrix,shift,hand,_ = fits[0]
    a,b = lowpass(moving,4.,pixel),lowpass(fixed,4.,pixel)
    def refine(parameters):
        trial = transform_volume(a,Rotation.from_rotvec(parameters[:3]).as_matrix()@matrix,
                                 shift+parameters[3:],order=1)
        cc = pearson_cc(trial,b)
        return 1. if cc is None else -cc
    result = optimize.minimize(refine,np.zeros(6),method="Powell",
        options=dict(maxiter=20,xtol=.0002,ftol=1e-7))
    matrix = Rotation.from_rotvec(result.x[:3]).as_matrix()@matrix
    shift = shift+result.x[3:]
    return transform_volume(moving,matrix,shift),dict(O_zyx=matrix,translation_zyx_px=shift,
        translation_zyx_A=shift*pixel,hand=hand,determinant=float(np.linalg.det(matrix)),
        lowpass_fit_CC=-float(result.fun),coarse_rotations_per_hand=n_rotations,
        coarse_all_grid_translations=True,local_optimizer="Powell, top8 separated O3 seeds",
        local_success=bool(result.success),alternative_seed_scores=[v[0] for v in fits],
        global_continuous_optimum_certified=False,wall_seconds=time.perf_counter()-started)


def gold_standard_metrics(a,b,pixel,*,seed=1033510,replicates=8):
    unmasked = shell_fsc(a,b)
    mask = evaluation_mask((a+b)/2,pixel)
    masked = shell_fsc(a*mask,b*mask)
    d = len(a)
    crossings = np.flatnonzero((unmasked<.8)&(np.arange(len(unmasked))>=8))
    shell = min(int(crossings[0]) if len(crossings) else d//3,d//2-4)
    k = np.fft.fftfreq(d)*d
    z,y,x = np.meshgrid(k,k,np.arange(d//2+1),indexing="ij")
    high = x*x+y*y+z*z > shell*shell
    rng = np.random.default_rng(seed)
    random_curves = []
    for _ in range(replicates):
        randomized = []
        for v in (a,b):
            fv = np.fft.rfftn(v)
            noise = np.fft.rfftn(rng.normal(size=v.shape))
            phase = noise/np.maximum(abs(noise),1e-30)
            randomized.append(np.fft.irfftn(np.where(high,abs(fv)*phase,fv),s=v.shape,axes=(0,1,2)).real)
        random_curves.append(shell_fsc(randomized[0]*mask,randomized[1]*mask))
    random_curves = np.asarray(random_curves)
    randomized = random_curves.mean(0)
    true = masked.copy()
    start = shell+3
    true[start:] = (masked[start:]-randomized[start:])/np.maximum(1-randomized[start:],1e-9)
    return dict(unmasked_fsc=curve_metrics(unmasked,pixel,d),masked_fsc=curve_metrics(masked,pixel,d),
        FSC_true=curve_metrics(true,pixel,d),phase_randomized_fsc_mean=randomized,
        phase_randomized_fsc_sd=random_curves.std(0),randomization_start_shell=shell,
        correction_start_shell=start,randomization_resolution_A=d*pixel/shell,
        phase_randomization_replicates=replicates,mask_volume_fraction=float(mask.mean()),
        shared_seed_cutoff_A=6.,interpretation="Coarser than6A includes common-seed information; phase randomization does not prove absence of alignment-induced correlation.")


def cross_metrics(a,b,pixel,mask=None):
    mask = evaluation_mask(b,pixel) if mask is None else mask
    return dict(CC_box=pearson_cc(a,b),CC_mask=pearson_cc(a,b,mask),
        pearson_definition="Subtract each map's mean within mask>0.5 before normalized inner product",
        unmasked_cross_fsc=curve_metrics(shell_fsc(a,b),pixel,len(a)),
        masked_cross_fsc=curve_metrics(shell_fsc(a*mask,b*mask),pixel,len(a)))


def canonical_particle_name(value):
    index,path = str(value).replace("\\","/").split("@",1)
    if int(index) < 1:
        raise ValueError("Particle stack indices must be positive")
    return (int(index),posixpath.normpath(path))


def match_particle_names(blind_names,oracle_names):
    blind = [canonical_particle_name(x) for x in blind_names]
    oracle = [canonical_particle_name(x) for x in oracle_names]
    if len(set(blind)) != len(blind) or len(set(oracle)) != len(oracle):
        raise ValueError("Particle names must be unique; row-order matching is prohibited")
    lookup = {key:i for i,key in enumerate(oracle)}
    if any(key not in lookup for key in blind):
        raise ValueError("Oracle STAR does not cover every frozen particle identity")
    return np.asarray([lookup[key] for key in blind],dtype=np.int64)


def map_pose_gauge(rotations,shifts,orthogonal_zyx,translation_zyx):
    """Apply a map alignment to poses, including handedness and origin gauge."""
    reverse = np.eye(3)[::-1]
    orthogonal = reverse@np.asarray(orthogonal_zyx)@reverse
    translation = reverse@np.asarray(translation_zyx)
    proper = np.diag([1.,1.,float(np.sign(np.linalg.det(orthogonal)))])
    aligned = orthogonal@np.asarray(rotations)@proper
    projected_xy = np.einsum("nki,k->ni",aligned[...,:2],translation)
    return aligned,np.asarray(shifts)-projected_xy[:,::-1]


def pose_errors(rotations,shifts,oracle_rotations,oracle_shifts,*,pixel=1.072):
    d2 = np.array([np.eye(3),np.diag([1,-1,-1]),np.diag([-1,1,-1]),np.diag([-1,-1,1])])
    equivalent = np.einsum("gij,njk->ngik",d2,np.asarray(oracle_rotations))
    trace = np.einsum("nij,ngij->ng",rotations,equivalent)
    angular = np.rad2deg(np.arccos(np.clip((trace-1)/2,-1,1))).min(1)
    shift = np.linalg.norm(np.asarray(shifts)-oracle_shifts,axis=1)
    def statistics(values):
        return dict(mean=float(np.mean(values)),median=float(np.median(values)),
            p90=float(np.quantile(values,.9)),rms=float(np.sqrt(np.mean(values**2))))
    return dict(angular_error_deg=statistics(angular),shift_error_px=statistics(shift),
        shift_error_A=statistics(shift*pixel),angular_errors_deg=angular,shift_errors_px=shift,
        quotient="O3 global map alignment, then canonical oracle-frame D2 equivalent rotations",
        shift_gauge="s_fixed(row,col)=s_moving(row,col)-(R_fixed.T@t_xyz)[y,x]")


def read_particle_metadata(path,*,poses=False):
    from triton_cryoem.relion_bridge import read_star,euler_zyz_to_triton_R,relion_origins_to_shifts
    blocks = read_star(path)
    candidates = [(b,l) for b in blocks for l in b.loops if "_rlnImageName" in l.columns]
    if len(candidates) != 1:
        raise ValueError("Expected exactly one particle loop")
    block,loop = candidates[0]
    names = [row["_rlnImageName"] for row in loop.rows]
    if not poses:
        if any(key.startswith(("_rlnAngle","_rlnOrigin")) for key in loop.columns):
            raise ValueError("Blind particle order source contains pose metadata")
        return names
    optics = {}
    for b in blocks:
        if b.name == "optics":
            for table in b.loops:
                for row in table.rows:
                    if "_rlnOpticsGroup" in row:
                        optics[row["_rlnOpticsGroup"]] = dict(b.values,**row)
    rotations,shifts = [],[]
    for row in loop.rows:
        meta = dict(block.values,**optics.get(row.get("_rlnOpticsGroup"),{}))
        meta.update(row)
        f = lambda key:float(meta[key])
        rotations.append(euler_zyz_to_triton_R(*(f("_rlnAngle"+key) for key in ("Rot","Tilt","Psi"))))
        if "_rlnOriginXAngst" in meta:
            native_pixel = (f("_rlnImagePixelSize") if "_rlnImagePixelSize" in meta
                else 1e4*f("_rlnDetectorPixelSize")/f("_rlnMagnification"))
            shifts.append(relion_origins_to_shifts(f("_rlnOriginXAngst"),f("_rlnOriginYAngst"),native_pixel,angstrom=True))
        else:
            shifts.append(relion_origins_to_shifts(f("_rlnOriginX"),f("_rlnOriginY")))
    return names,np.asarray(rotations),np.asarray(shifts)


def load_map(path,*,target_size=None,target_pixel=None):
    import mrcfile
    from scipy import ndimage
    with mrcfile.open(path,permissive=False) as handle:
        axes = [int(handle.header.maps),int(handle.header.mapr),int(handle.header.mapc)]
        if sorted(axes) != [1,2,3]:
            raise ValueError("Unsupported MRC physical axis mapping")
        volume = np.array(handle.data,dtype=np.float32).transpose(*(axes.index(i) for i in (3,2,1)))
        pixels = np.array([float(handle.voxel_size.x),float(handle.voxel_size.y),float(handle.voxel_size.z)])
    if not np.allclose(pixels,pixels[0]) or pixels[0] <= 0 or len(set(volume.shape)) != 1:
        raise ValueError("Cubic maps with isotropic positive pixel size are required")
    native_pixel = float(pixels[0])
    if target_size is not None:
        scale = target_pixel/native_pixel
        if scale > 1:
            # Remove frequencies beyond the new Nyquist before spatial resampling.
            volume = lowpass(volume,2*target_pixel,native_pixel)
        offset = np.asarray(volume.shape)//2-scale*(np.full(3,target_size)//2)
        volume = ndimage.affine_transform(volume,np.eye(3)*scale,offset=offset,
            output_shape=(target_size,)*3,order=3,mode="constant",cval=0)
    return volume,native_pixel


def save_json(path,value):
    def encode(item):
        if isinstance(item,np.ndarray):return item.tolist()
        if isinstance(item,np.generic):return item.item()
        if isinstance(item,Path):return str(item)
        raise TypeError(type(item))
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary = path.with_suffix(path.suffix+".tmp")
    temporary.write_text(json.dumps(value,default=encode,indent=2,allow_nan=False))
    temporary.replace(path)


def oracle_baseline(data,rotations,shifts,*,pixel=1.072,batch_size=32,padding=1.5):
    """Oracle poses enter only this explicitly post-hoc reconstruction baseline."""
    import torch
    import torch.nn.functional as functional
    from triton_cryoem.refinement_v2 import (InVRAMAccumulator,
        accumulate_whitened_soft_mstep_batch)
    from triton_cryoem.relion_bridge import unfiltered_real_map
    started = time.perf_counter()
    spectra = np.load(Path(data)/"blind/spectra.npy")
    ctf = np.load(Path(data)/"blind/ctf.npy")
    noise = np.load(Path(data)/"blind/math_v3/noise_regression.npy")
    d = spectra.shape[1]
    p = 2*math.ceil(d*padding/2)
    radius = p/2-3
    axis = torch.fft.fftfreq(p,device="cuda")*p
    yy,xx = torch.meshgrid(axis,torch.arange(p//2+1,device="cuda"),indexing="ij")
    active = xx*xx+yy*yy <= radius*radius
    kx,ky = xx[active].int().contiguous(),yy[active].int().contiguous()
    shell = torch.sqrt(kx.float()**2+ky.float()**2)*d/p
    variance = np.interp(shell.cpu().numpy(),np.arange(len(noise)),np.asarray(noise))
    inverse = torch.as_tensor(1/variance,device="cuda",dtype=torch.float32)
    inverse[(kx == 0)&(ky == 0)] = 0
    acc = InVRAMAccumulator(p,mode="twosum_fp32")
    cone = torch.eye(3,device="cuda")[None]
    shift_offsets = torch.zeros((1,2),device="cuda")
    for lo in range(0,len(spectra),batch_size):
        hi = min(lo+batch_size,len(spectra))
        y = torch.as_tensor(spectra[lo:hi],device="cuda")
        real = torch.fft.fftshift(torch.fft.irfft2(y,s=(d,d)),dim=(-2,-1))
        left = p//2-d//2
        padded = functional.pad(real,(left,p-d-left,left,p-d-left))
        y = torch.fft.rfft2(torch.fft.ifftshift(padded,dim=(-2,-1)))[:,active].contiguous()
        n = hi-lo
        post = dict(j_top=torch.zeros((n,1),device="cuda",dtype=torch.long),
            active_rot=torch.ones((n,1),device="cuda",dtype=torch.bool),
            p_top_q=torch.ones((n,1,1),device="cuda"),rho_top=torch.ones((n,1),device="cuda"))
        accumulate_whitened_soft_mstep_batch(acc,y,
            torch.as_tensor(rotations[lo:hi],device="cuda",dtype=torch.float32),
            torch.as_tensor(shifts[lo:hi],device="cuda",dtype=torch.float32),
            torch.as_tensor(ctf[lo:hi],device="cuda",dtype=torch.float32),cone,shift_offsets,
            post,kx,ky,inverse,d0=p,fourier_radius_cutoff=radius)
    numerator,normal = acc.finalize_fp64()
    # Match the blind pipeline's final unfiltered-map convention. A final
    # data-dependent ridge would change the oracle comparison's transfer function.
    spectrum = torch.where(normal>1e-8,numerator/normal.clamp_min(1e-8),0).to(torch.complex64)
    result = unfiltered_real_map(spectrum,d)
    torch.cuda.synchronize()
    return result,dict(operator="source-whitened Triton V2 sparse backprojection + InVRAMAccumulator",
        padding_factor=p/d,prior="none in final unfiltered map; num/den where den>1e-8",
        sinc_squared_deapodization=True,cutoff_A=p*pixel/radius,particle_count=len(spectra),
        ctf_source="frozen blind ctf.npy; original experimental parameters, no oracle CTF tuning",
        pose_source="quarantined STAR; post-hoc only",wall_seconds=time.perf_counter()-started)


def make_figure(path,reference,aligned,report,pixel):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = list(aligned)
    fig,axes = plt.subplots(2,max(3,len(names)+1),figsize=(4*max(3,len(names)+1),7),squeeze=False)
    volumes = [("Official EMD-20907",reference),*[(name,aligned[name]) for name in names]]
    for j,(name,volume) in enumerate(volumes):
        scale = np.quantile(abs(volume),.995)
        axes[0,j].imshow(volume[len(volume)//2],cmap="gray",vmin=-.25*scale,vmax=scale)
        axes[0,j].set_title(name)
        axes[0,j].axis("off")
    for ax in axes[0,len(volumes):]:ax.axis("off")
    frequency = np.arange(len(reference)//2+1)/(len(reference)*pixel)
    for name,metrics in report["branches"].items():
        if "cross_official" in metrics:
            axes[1,0].plot(frequency,metrics["cross_official"]["unmasked_cross_fsc"]["shell_values"],label=name)
            internal = metrics["gold_standard"]
            axes[1,1].plot(frequency,internal["unmasked_fsc"]["shell_values"],label=name+" unmasked")
            axes[1,1].plot(frequency,internal["FSC_true"]["shell_values"],"--",label=name+" corrected")
            axes[1,2].hist(metrics["pose_errors"]["angular_errors_deg"],bins=40,alpha=.45,label=name)
    for ax in axes[1,:2]:
        ax.axhline(.143,color="gray",ls=":")
        ax.axhline(.5,color="gray",ls="--")
        ax.set(xlabel="Spatial frequency (1/Å)",ylabel="FSC",ylim=(-.1,1.05))
        ax.legend(fontsize=8)
    axes[1,0].set_title("Cross-FSC to official")
    axes[1,1].set_title("Independent half-map FSC")
    axes[1,2].set(xlabel="Angular error (degrees)",ylabel="Particles",title="O3/D2 pose errors")
    axes[1,2].legend(fontsize=8)
    for ax in axes[1,3:]:ax.axis("off")
    fig.tight_layout()
    fig.savefig(path,dpi=300)
    plt.close(fig)


def find_backup_map(data):
    """Called only after freeze; select an unambiguous historical final map."""
    for root in (Path(data)/"blind/backup_phase1_v0_600step",Path(data)/"backup_phase1_v0_600step"):
        if not root.is_dir():
            continue
        for name in ("phase1_c1.mrc","phase1.mrc","volume.mrc","map.mrc","final.mrc"):
            if (root/name).is_file():
                return root/name
        maps = sorted([*root.rglob("*.mrc"),*root.rglob("*.map")])
        if len(maps) == 1:
            return maps[0]
        raise ValueError("Historical backup has ambiguous final maps; pass exact --backup-map")
    raise FileNotFoundError("Standalone Phase1 backup not found; pass exact --backup-map")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data",type=Path,default=DATA)
    parser.add_argument("--output",type=Path,default=OUT)
    parser.add_argument("--manifest-sha256")
    parser.add_argument("--rotations",type=int,default=8192)
    parser.add_argument("--pixel",type=float,default=1.072)
    parser.add_argument("--device",default="auto")
    parser.add_argument("--backup-map",type=Path)
    args = parser.parse_args()
    if getattr(sys,"_fused_blind_guard",False) or getattr(sys,"_cryoem_blind_guard_active",False):
        raise RuntimeError("Post-hoc evaluation requires a separate process")
    manifest,digest = verify_frozen_manifest(args.output,args.data,REPO,args.manifest_sha256)
    # This is the explicit boundary: all protected reads occur AFTER verification.
    reference_path = args.data/"reference/emd_20907.map"
    oracle_path = args.data/"oracle_ground_truth/run_data.star"
    reference,native_pixel = load_map(reference_path,target_size=128,target_pixel=args.pixel)
    names = read_particle_metadata(args.data/"blind/blind_no_poses_no_shifts.star")
    oracle_names,oracle_r,oracle_s = read_particle_metadata(oracle_path,poses=True)
    mapping = match_particle_names(names,oracle_names)
    oracle_r,oracle_s = oracle_r[mapping],oracle_s[mapping]
    if manifest["particle_order"].get("count") != len(names):
        raise ValueError("Frozen particle count mismatch")
    evaluation = args.output/"evaluation"
    evaluation.mkdir(parents=True,exist_ok=True)
    baseline,baseline_info = oracle_baseline(args.data,oracle_r,oracle_s,pixel=args.pixel)
    aligned_baseline,oracle_alignment = align_o3(baseline,reference,pixel=args.pixel,
        n_rotations=args.rotations,device=args.device)
    report = dict(blind_manifest_sha256=digest,blind_manifest_verified=True,
        reference=dict(path=reference_path,sha256=sha256(reference_path),native_pixel_A=native_pixel,
            evaluation_pixel_A=args.pixel),oracle_star_sha256=sha256(oracle_path),
        particle_identity_mapping=dict(method="exact normalized stack path+1-based image index join",
            count=len(names),oracle_row_order_identical=bool(np.array_equal(mapping,np.arange(len(mapping))))),
        oracle_baseline=dict(**baseline_info,alignment=oracle_alignment,
            cross_official=cross_metrics(aligned_baseline,reference,args.pixel)),branches={})
    aligned = {"Oracle poses":aligned_baseline}
    for branch in manifest["branches"]:
        name = branch["name"]
        if branch["state"] == "no_detection":
            report["branches"][name] = dict(state="no_detection",symmetry_not_forced=True)
            continue
        moving,_ = load_map(args.output/branch["final_map"])
        fitted,alignment = align_o3(moving,reference,pixel=args.pixel,n_rotations=args.rotations,device=args.device)
        halves = [load_map(args.output/path)[0] for path in branch["half_maps"]]
        assignments = np.load(args.output/branch["assignments"])
        if assignments["R"].shape != (len(names),3,3) or assignments["S"].shape != (len(names),2):
            raise ValueError("Assignment rows do not match frozen particle identities")
        if "half" not in assignments or not np.array_equal(assignments["half"],np.load(args.data/"blind/half_ids.npy")):
            raise ValueError("Assignment half-set membership does not match frozen inputs")
        # Bring both reconstructions into the original oracle pose frame.
        o_oracle = np.asarray(oracle_alignment["O_zyx"])
        o_blind = np.asarray(alignment["O_zyx"])
        o = o_oracle.T@o_blind
        t = o_oracle.T@(np.asarray(alignment["translation_zyx_px"])-oracle_alignment["translation_zyx_px"])
        r,s = map_pose_gauge(assignments["R"],assignments["S"],o,t)
        metrics = dict(state=branch["state"],selected_group=branch.get("selected_group"),alignment=alignment,
            cross_official=cross_metrics(fitted,reference,args.pixel),
            cross_oracle_baseline=cross_metrics(fitted,aligned_baseline,args.pixel),
            gold_standard=gold_standard_metrics(*halves,args.pixel),
            pose_errors=pose_errors(r,s,oracle_r,oracle_s,pixel=args.pixel))
        branch_runtime = (args.output/branch["final_map"]).parent/"metrics.json"
        if str(branch_runtime.relative_to(args.output)).replace("\\","/") not in manifest["files"]:
            raise ValueError("Branch runtime report was not frozen")
        metrics["runtime_metrics"] = json.loads(branch_runtime.read_text())
        report["branches"][name] = metrics
        aligned[name] = fitted
        save_json(evaluation/(name+"_alignment.json"),alignment)
    phase1,_ = load_map(args.output/"phase1/phase1_c1.mrc")
    phase1_aligned,phase1_fit = align_o3(phase1,reference,pixel=args.pixel,n_rotations=args.rotations,device=args.device)
    phase1_metrics = json.loads((args.output/"phase1/metrics.json").read_text())
    report["standalone_phase1"] = dict(new=dict(alignment=phase1_fit,
        cross_official=cross_metrics(phase1_aligned,reference,args.pixel),runtime_metrics=phase1_metrics),
        old=dict(wall_seconds=1114.,runtime_source="User-reported standalone backup runtime; not remeasured"))
    if phase1_metrics.get("compute_seconds",0)>0:
        report["standalone_phase1"]["reported_old_seconds_over_measured_new_compute_seconds"] = 1114./phase1_metrics["compute_seconds"]
    backup_path = (args.backup_map or find_backup_map(args.data)).resolve()
    if "backup_phase1_v0_600step" not in backup_path.parts or not backup_path.is_relative_to(args.data.resolve()):
        raise ValueError("Backup path must name the protected standalone comparison under data")
    old,_ = load_map(backup_path)
    old_aligned,old_fit = align_o3(old,reference,pixel=args.pixel,n_rotations=args.rotations,device=args.device)
    report["standalone_phase1"]["old"].update(path=backup_path,sha256=sha256(backup_path),
        alignment=old_fit,cross_official=cross_metrics(old_aligned,reference,args.pixel))
    for key,path in (("operator_benchmark",args.output/"operator_benchmark.json"),
                     ("stage0",args.output/"stage0/metrics.json"),
                     ("phase2",args.output/"phase2/metrics.json"),
                     ("phase2_gold_standard",args.output/"phase2/internal_fsc.json")):
        report[key] = json.loads(path.read_text()) if path.exists() else {"available":False}
    report["compute_seconds_sum_of_recorded_stages"] = sum(float(row.get("compute_seconds",0))
        for row in [report["stage0"],phase1_metrics,report["phase2"],
            *(branch["runtime_metrics"] for branch in report["branches"].values() if "runtime_metrics" in branch)])
    report["timing_scope"] = "Sum of recorded stage compute_seconds, including resumed compute; not wall-clock time across pauses or evaluation."
    report["evaluation_source_sha256"] = sha256(__file__)
    save_json(args.output/"report_empiar10335_blind.json",report)
    lines = ["EMPIAR-10335 frozen blind evaluation", "Manifest SHA-256: "+digest,
        "CC_mask uses strict mean-subtracted Pearson correlation inside mask>0.5.",
        "FSC resolution is the first downward crossing; missing crossings are not claimed."]
    for name,metrics in report["branches"].items():
        if "cross_official" not in metrics:
            lines.append(name+": "+metrics["state"])
            continue
        cross = metrics["cross_official"]
        lines.append(f"{name}: CC_mask={cross['CC_mask']}; cross-FSC0.5={cross['unmasked_cross_fsc']['FSC05_A']} A; cross-FSC0.143={cross['unmasked_cross_fsc']['FSC0143_A']} A; unmasked half-FSC0.143={metrics['gold_standard']['unmasked_fsc']['FSC0143_A']} A; FSC_true0.143={metrics['gold_standard']['FSC_true']['FSC0143_A']} A")
    lines.append("Old standalone Phase1 runtime:1114.0s (user reported). New runtime is in JSON; no extrapolated speedup.")
    (args.output/"REPORT_SUMMARY.txt").write_text("\n".join(lines)+"\n")
    make_figure(args.output/"fig_empiar10335_blind_vs_official.png",reference,aligned,report,args.pixel)
    print(str(args.output/"report_empiar10335_blind.json"),flush=True)


if __name__ == "__main__":
    main()
