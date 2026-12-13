"""Bounded, oracle-isolated EMPIAR-10028 ab-initio validation.

Preparation extracts only optics and indices from the compact metadata container.
Reconstruction runs in a separate process that refuses oracle-file reads.  Its
map and assignments are frozen before a third process opens the consensus data.
No accuracy threshold is used to tune, select, stop, or restart reconstruction.
All artifacts, including logs, live outside the repository.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_OUTPUT = Path('/mnt/f/triton_cryoem_data/results_abinitio_v021')
DEFAULT_FRAME_CALIBRATION = Path('/mnt/f/triton_cryoem_data/results_empiar10028_v020/coot_phenix_validation/maps/partB_alignment.json')


def atomic_json(path: Path, value) -> None:
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def digest(path: Path) -> str:
    result = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            result.update(block)
    return result.hexdigest()


def prepare(args) -> None:
    """Extract whitelisted fields; never index R_gt or S_gt in this container."""
    meta = torch.load(args.cache / 'half0_meta.pt', map_location='cpu', weights_only=True)
    n = min(args.particles, int(meta['N']))
    ctf = meta['CTF'][:n].clone().numpy()
    row_ids = meta['row_ids'][:n].clone().numpy()
    del meta
    table = torch.load(args.cache / 'coord_table.pt', map_location='cpu', weights_only=True)
    band_length = int(table['band_splits'][1])
    coords = torch.stack((table['kx'][:band_length], table['ky'][:band_length]), dim=1).numpy()
    summary = json.loads((args.cache / 'summary.json').read_text())
    scales = np.memmap(args.cache / 'half0_scales.f32', dtype=np.float32, mode='r',
                       shape=(int(summary['max_per_half_alloc']), 3))
    np.savez(args.output / 'reconstruction_inputs.npz', ctf=ctf, row_ids=row_ids,
             coords=coords, scales=np.array(scales[:n, 0]),
             source_box=int(table['D0']), band_length=band_length)
    atomic_json(args.output / 'input_provenance.json', {
        'particles': n, 'selection': 'first N compact half0 rows; no pose-based filtering',
        'metadata_whitelist': ['N', 'CTF', 'row_ids'],
        'metadata_container_contains_unused_consensus_fields': True,
        'spectra': 'unaligned rfft2(fftshift(-raw_image)); no prior translation applied',
        'reconstruction_inputs_sha256': digest(args.output / 'reconstruction_inputs.npz'),
        'oracle_evaluation_is_separate_process': True,
    })


def install_oracle_read_guard() -> None:
    """Audit hooks reject accidental oracle reads in the reconstruction process."""
    def audit(event, event_args):
        if event == 'open' and event_args and isinstance(event_args[0], (str, bytes, os.PathLike)):
            name = os.fsdecode(event_args[0]).replace('\\', '/').lower().rsplit('/', 1)[-1]
            if name in {'poses.pkl', 'half0_meta.pt', 'half1_meta.pt'} or name.startswith('emd_2660'):
                raise PermissionError('Oracle access forbidden during reconstruction: ' + name)
    sys.addaudithook(audit)


def read_particles(args, inputs) -> tuple[torch.Tensor, torch.Tensor]:
    coords = np.array(inputs['coords'], dtype=np.int64)
    keep = (coords[:, 0] ** 2 + coords[:, 1] ** 2) <= (args.box_size / 2 - 2) ** 2
    n, band_length = len(inputs['scales']), int(inputs['band_length'])
    images = torch.empty((n, int(keep.sum())), dtype=torch.complex64)
    fd = os.open(args.cache / 'half0_band0.i16', os.O_RDONLY)
    try:
        row_bytes = band_length * 4
        for start in range(0, n, 64):
            stop = min(start + 64, n)
            offset, count = start * row_bytes, (stop - start) * row_bytes
            raw = os.pread(fd, count, offset)
            if len(raw) != count:
                raise IOError('Truncated compact particle slab')
            quant = np.frombuffer(raw, dtype=np.int16).reshape(stop - start, band_length, 2)
            values = quant[:, keep].astype(np.float32) * inputs['scales'][start:stop, None, None]
            images[start:stop] = torch.from_numpy(values.view(np.complex64).reshape(stop-start, -1))
            if hasattr(os, 'posix_fadvise'):
                os.posix_fadvise(fd, offset, count, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)
    return images, torch.from_numpy(coords[keep]).float()


def save_mrc(path: Path, volume: torch.Tensor | np.ndarray, apix: float) -> None:
    import mrcfile
    data = volume.detach().cpu().numpy() if isinstance(volume, torch.Tensor) else volume
    with mrcfile.new(path, overwrite=True) as handle:
        handle.set_data(np.asarray(data, dtype=np.float32))
        handle.voxel_size = apix


def reconstruct(args) -> None:
    install_oracle_read_guard()
    from triton_cryoem.ab_initio import AbInitioConfig, run_ab_initio_reconstruction
    torch.set_num_threads(4)
    provenance = json.loads((args.output / 'input_provenance.json').read_text())
    if digest(args.output / 'reconstruction_inputs.npz') != provenance['reconstruction_inputs_sha256']:
        raise ValueError('Sanitized reconstruction inputs changed after preparation')
    inputs = np.load(args.output / 'reconstruction_inputs.npz')
    images, coords = read_particles(args, inputs)
    ctf = torch.from_numpy(np.array(inputs['ctf']))
    source_box = int(inputs['source_box'])
    field_of_view = float(ctf[0, 6]) * source_box
    ctf[:, 6] *= source_box / args.box_size
    config = AbInitioConfig(
        box_size=args.box_size, stage_box_sizes=tuple(args.stages),
        iterations=args.iterations, batch_size=args.batch_size,
        n_global_rotations=args.global_rotations, top_b=args.top_b,
        initial_radius=min(5.,args.box_size/2-2),
        final_radius=min(args.final_radius,args.box_size/2-2),
        final_n_global_rotations=args.final_global_rotations,
        local_step_deg=10., final_local_step_deg=3., final_local_radius_deg=8.,
        global_shift_half_width=2, global_shift_step_px=2.,
        seed=args.seed, device=args.device,
    )
    # Only nonstructural acquisition parameters and the unaligned images enter.
    start = time.perf_counter()
    if args.device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    progress_path = args.output / 'trajectory_live.jsonl'
    with progress_path.open('w') as progress:
        def callback(record):
            progress.write(json.dumps(record, allow_nan=False)+'\n')
            progress.flush()
        result = run_ab_initio_reconstruction(images, coords, ctf, config=config, callback=callback)
    if args.device == 'cuda':
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    save_mrc(args.output / 'initial_model.mrc', result.volume_real, field_of_view / args.box_size)
    np.savez(args.output / 'assigned_poses.npz', rotations=result.rotations.detach().cpu().numpy(),
             shifts=result.shifts.detach().cpu().numpy(), row_ids=inputs['row_ids'],
             box_size=args.box_size, apix=field_of_view / args.box_size)
    report = {
        'status': 'reconstruction_frozen_before_external_evaluation',
        'config': asdict(config), 'particles': len(images),
        'physical_field_of_view_A': field_of_view,
        'gpu': torch.cuda.get_device_name() if args.device == 'cuda' else None,
        'torch_version': torch.__version__, 'wall_seconds': elapsed,
        'peak_process_rss_gib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
        'peak_gpu_allocated_gib': torch.cuda.max_memory_allocated() / 2**30 if args.device == 'cuda' else 0,
        'trajectory': result.trajectory, 'diagnostics': result.diagnostics,
        'oracle_access_during_reconstruction': False,
        'outputs_sha256': {name: digest(args.output / name)
                           for name in ('initial_model.mrc', 'assigned_poses.npz')},
    }
    atomic_json(args.output / 'abinitio_empiar10028_report.json', report)
    print(json.dumps({k: report[k] for k in ['particles', 'wall_seconds', 'peak_process_rss_gib']}, indent=2), flush=True)
    del result, images, coords, ctf
    gc.collect()
    if args.device == 'cuda':
        torch.cuda.empty_cache()


def resize_real_fourier(volume: torch.Tensor, size: int) -> torch.Tensor:
    source = volume.shape[0]
    coeff = torch.fft.rfftn(torch.fft.ifftshift(volume))
    k = torch.fft.fftfreq(size).mul(size).round().long()
    small = coeff.index_select(0, k.remainder(source)).index_select(1, k.remainder(source))[:, :, :size//2+1]
    z, y, x = torch.meshgrid(k, k, torch.arange(size//2+1), indexing='ij')
    small *= (x*x+y*y+z*z <= (size/2-2)**2)
    return torch.fft.fftshift(torch.fft.irfftn(small, s=(size,)*3)) * (size/source)**3


def transform_map(volume: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Return V(Q^T x); spatial array order is z,y,x, matrix axes x,y,z."""
    from torch.nn.functional import grid_sample
    d = volume.shape[0]
    k = torch.arange(d, dtype=torch.float32) - d//2
    z, y, x = torch.meshgrid(k, k, k, indexing='ij')
    xyz = torch.stack((x, y, z), dim=-1)
    source = xyz @ q.float()  # row representation of Q^T x
    grid = 2 * (source + d//2) / (d-1) - 1
    return grid_sample(volume[None, None], grid[None], align_corners=True,
                       mode='bilinear', padding_mode='zeros')[0, 0]


def external_frame_calibration(path: Path) -> tuple[torch.Tensor, dict]:
    """Read an independently saved consensus-frame to EMDB-frame calibration.

    This is evaluation-only. The historical calibration describes a pull
    rotation after an optional z reflection; the forward gauge is P.T @ F.
    It is never estimated from, or fed into, this reconstruction.
    """
    calibration = json.loads(path.read_text())
    p = torch.tensor(calibration['pull_rotation_xyz'], dtype=torch.float64)
    if p.shape != (3,3) or not torch.allclose(p.T@p, torch.eye(3,dtype=p.dtype), atol=1e-5,rtol=0):
        raise ValueError('External frame calibration is not a rotation')
    hand = int(calibration['hand'])
    if hand not in (-1,1) or torch.linalg.det(p) < 0:
        raise ValueError('Invalid external frame calibration handedness')
    u,_,vh = torch.linalg.svd(p)
    p = u@vh  # Remove only saved FP32 orthogonality roundoff.
    reflection = torch.diag(torch.tensor([1.,1.,float(hand)],dtype=p.dtype))
    c = p.T@reflection
    return c, {'source':str(path),'sha256':digest(path),
               'consensus_to_emdb_Q':c.tolist(),
               'method':'fixed independent historical calibration; not fitted to ab-initio output'}


def correlate_translation(moving: torch.Tensor, reference: torch.Tensor):
    cross = torch.fft.irfftn(torch.fft.rfftn(reference) * torch.fft.rfftn(moving).conj(), s=moving.shape)
    flat = int(cross.argmax())
    d = moving.shape[0]
    shift = [flat//(d*d), (flat//d)%d, flat%d]
    shift = [s if s <= d//2 else s-d for s in shift]
    return torch.roll(moving, tuple(shift), (0,1,2)), shift


def fsc_curve(a: torch.Tensor, b: torch.Tensor, field_of_view: float):
    d = a.shape[0]
    f, g = torch.fft.rfftn(a), torch.fft.rfftn(b)
    kz = torch.fft.fftfreq(d)*d
    z,y,x = torch.meshgrid(kz,kz,torch.arange(d//2+1,dtype=kz.dtype), indexing='ij')
    shell = torch.sqrt(x*x+y*y+z*z).round().long()
    multiplicity = torch.where((x == 0) | (x == d/2), 1., 2.)
    values = []
    for r in range(d//2-1):
        keep = shell == r
        numerator = (multiplicity[keep]*(f[keep]*g[keep].conj()).real).sum()
        denominator = torch.sqrt((multiplicity[keep]*f[keep].abs().square()).sum() *
                                 (multiplicity[keep]*g[keep].abs().square()).sum())
        values.append(float(numerator / denominator) if denominator > 0 else 0.)
    freq = np.arange(len(values))/field_of_view
    return freq, np.array(values)


def crossing_resolution(freq, values, threshold):
    # A useful low-frequency band must first cross above threshold. If it never
    # does, reporting Nyquist (or infinity) as a resolution would be misleading.
    if len(values) < 3 or values[1] < threshold:
        return None
    for i in range(2,len(values)):
        if values[i] < threshold:
            crossing = freq[i-1] + (freq[i]-freq[i-1]) * (values[i-1]-threshold)/(values[i-1]-values[i])
            return float(1/crossing)
    return float(1/freq[-1]) if freq[-1] else None


def evaluate(args) -> None:
    """The only phase that uses oracle values, after frozen reconstruction."""
    import mrcfile
    from triton_cryoem.ab_initio import align_global_o3_gauge
    torch.set_num_threads(4)
    path = args.output / 'abinitio_empiar10028_report.json'
    report = json.loads(path.read_text())
    for name, expected in report['outputs_sha256'].items():
        if digest(args.output / name) != expected:
            raise ValueError('Frozen reconstruction changed before evaluation: ' + name)
    assigned = np.load(args.output / 'assigned_poses.npz')
    rotations = torch.from_numpy(assigned['rotations']).double()
    meta = torch.load(args.cache / 'half0_meta.pt', map_location='cpu', weights_only=True)
    if not np.array_equal(meta['row_ids'][:len(rotations)].numpy(), assigned['row_ids']):
        raise ValueError('Particle identity mismatch')
    oracle = meta['R_gt'][:len(rotations)].double()
    gauge = align_global_o3_gauge(rotations, oracle)
    # Keep this adaptation local: the public helper exposes its single fitted Q
    # and the proper-rotation errors for both determinant branches.
    q = gauge['transform']
    errors = gauge['angular_errors_deg']
    errors = torch.as_tensor(errors).cpu().numpy()
    q = torch.as_tensor(q).cpu()
    pose_frame_q = q.clone()
    frame_record = None
    if args.oracle_frame_calibration is not None:
        c,frame_record = external_frame_calibration(args.oracle_frame_calibration)
        q = c@q
        jc = torch.diag(torch.tensor([1.,1.,float(torch.linalg.det(c).sign())],dtype=c.dtype))
        jt = torch.diag(torch.tensor([1.,1.,float(torch.linalg.det(q).sign())],dtype=q.dtype))
        reference_frames = c@oracle@jc
        aligned_frames = q@rotations@jt
        cos = ((aligned_frames*reference_frames).sum((-1,-2))-1)/2
        calibrated_errors = torch.rad2deg(torch.acos(cos.clamp(-1,1))).numpy()
        frame_record['max_pose_error_change_deg'] = float(np.max(np.abs(calibrated_errors-errors)))
        errors = calibrated_errors
    with mrcfile.open(args.output / 'initial_model.mrc') as handle:
        volume = torch.from_numpy(handle.data.copy())
    with mrcfile.open(args.oracle_dir / 'emd_2660.mrc') as handle:
        reference = resize_real_fourier(torch.from_numpy(handle.data.copy()), volume.shape[0])
    aligned = transform_map(volume, q)
    aligned, map_shift = correlate_translation(aligned, reference)
    a, b = aligned.flatten().double(), reference.flatten().double()
    a, b = a-a.mean(), b-b.mean()
    cc = float(torch.dot(a,b)/(a.norm()*b.norm()).clamp_min(1e-30))
    apix, fov = float(assigned['apix']), report['physical_field_of_view_A']
    freq, fsc = fsc_curve(aligned, reference, fov)
    save_mrc(args.output/'initial_model_o3_aligned.mrc', aligned, apix)
    save_mrc(args.output/'emd_2660_evaluation_only.mrc', reference, apix)
    np.savetxt(args.output/'pose_errors_deg.csv', errors, delimiter=',', header='geodesic_error_deg')
    np.savetxt(args.output/'map_fsc.csv', np.column_stack((freq,fsc)), delimiter=',',
               header='spatial_frequency_inverse_A,unmasked_map_vs_external_reference_FSC')
    metrics = {
        'alignment': 'single global O(3) pose Procrustes gauge; one global integer map translation',
        'Q': q.tolist(), 'det_Q': float(torch.linalg.det(q.double())),
        'pose_frame_Q':pose_frame_q.tolist(), 'external_frame_calibration':frame_record,
        'map_translation_zyx_pixels': map_shift,
        'median_pose_error_deg': float(np.median(errors)),
        'p90_pose_error_deg': float(np.percentile(errors,90)),
        'fraction_below_12_deg': float(np.mean(errors<12)),
        'map_correlation': cc,
        'map_vs_reference_fsc_0_5_A': crossing_resolution(freq,fsc,.5),
        'map_vs_reference_fsc_0_143_A': crossing_resolution(freq,fsc,.143),
        'target_pose_error_below_8_deg_met': bool(np.median(errors)<8),
        'not_gold_standard_half_map_fsc': True,
    }
    previous = report.get('external_evaluation')
    if previous and not previous.get('external_frame_calibration') and frame_record:
        report['uncalibrated_external_frame_evaluation'] = previous
    report['external_evaluation'] = metrics
    report['status'] = 'evaluated_post_hoc'
    atomic_json(path, report)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6,4))
    ax.hist(errors,bins=np.arange(0,181,5),color='#386cb0')
    ax.axvline(12,color='#c44e52',ls='--',label='12 degree handoff target')
    ax.set(xlabel='O(3)-aligned pose error (degrees)',ylabel='Particles')
    ax.legend();fig.tight_layout();fig.savefig(args.output/'pose_error_histogram.png',dpi=180);plt.close(fig)
    fig, ax = plt.subplots(figsize=(6,4))
    ax.plot(freq[1:],fsc[1:],color='#386cb0');ax.axhline(.5,color='gray',ls='--')
    ax.set(xlabel='Spatial frequency (1/angstrom)',ylabel='External-reference FSC',ylim=(-.2,1.05))
    fig.tight_layout();fig.savefig(args.output/'map_fsc.png',dpi=180);plt.close(fig)
    print(json.dumps(metrics,indent=2),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase',choices=['all','prepare','reconstruct','evaluate'],default='all')
    parser.add_argument('--cache',type=Path,default=Path('/mnt/f/triton_cryoem_data/empiar10028_compact'))
    parser.add_argument('--oracle-dir',type=Path,default=Path('/mnt/f/triton_cryoem_data/empiar10028_meta'))
    parser.add_argument('--oracle-frame-calibration',type=Path,default=DEFAULT_FRAME_CALIBRATION,
                        help='Evaluation-only independent consensus-pose to EMDB frame calibration')
    parser.add_argument('--output',type=Path,default=DEFAULT_OUTPUT)
    parser.add_argument('--particles',type=int,default=2048)
    parser.add_argument('--box-size',type=int,default=128)
    parser.add_argument('--stages',type=int,nargs='+',default=None)
    parser.add_argument('--iterations',type=int,default=1000)
    parser.add_argument('--batch-size',type=int,default=32)
    parser.add_argument('--global-rotations',type=int,default=2048)
    parser.add_argument('--final-global-rotations',type=int,default=8192)
    parser.add_argument('--final-radius',type=float,default=40.)
    parser.add_argument('--top-b',type=int,default=4)
    parser.add_argument('--seed',type=int,default=421)
    parser.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    args = parser.parse_args()
    if not 1 <= args.particles <= 4096 or not 8 <= args.box_size <= 128 or args.box_size % 2:
        parser.error('Compact benchmark supports 1..4096 particles and even box size 8..128')
    if args.stages is None:
        args.stages = sorted(set([min(64,args.box_size),args.box_size]))
    if (args.stages != sorted(set(args.stages)) or args.stages[-1] != args.box_size
            or any(d < 8 or d % 2 for d in args.stages)):
        parser.error('Stages must be increasing even sizes >=8, ending at --box-size')
    if args.iterations < 1 or args.batch_size < 1 or args.global_rotations < 1 or args.top_b < 1:
        parser.error('Iteration, batch and candidate counts must be positive')
    if not args.output.resolve().is_relative_to(DEFAULT_OUTPUT.resolve()):
        parser.error('All benchmark artifacts must remain under ' + str(DEFAULT_OUTPUT))
    args.output.mkdir(parents=True,exist_ok=True)
    if args.phase == 'all':
        # Independent interpreters make the oracle boundary inspectable.
        for phase in ('prepare','reconstruct','evaluate'):
            argv = [sys.executable,str(Path(__file__).resolve()),*sys.argv[1:],'--phase',phase]
            with (args.output / (phase+'.log')).open('w') as handle:
                subprocess.run(argv,stdout=handle,stderr=subprocess.STDOUT,check=True)
        print((args.output/'abinitio_empiar10028_report.json').read_text())
    else:
        {'prepare':prepare,'reconstruct':reconstruct,'evaluate':evaluate}[args.phase](args)


if __name__ == '__main__':
    main()
