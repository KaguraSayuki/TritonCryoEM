"""Full-shape RX/CUDA template build benchmark; all artifacts live externally."""
from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
import gc
import faulthandler
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import statistics
import subprocess
import sys
import time

RUNTIME = Path(os.environ.get('CRYOEM_BENCH_RUNTIME', '/mnt/f/triton_cryoem_data/results_abinitio_v021/astra2'))
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
sys.dont_write_bytecode = True
for variable, folder in (
    ('TMPDIR', 'tmp'), ('TMP', 'tmp'), ('TEMP', 'tmp'),
    ('TRITON_CACHE_DIR', 'triton_cache'), ('PYTORCH_KERNEL_CACHE_PATH', 'torch_kernel_cache'),
    ('AMD_COMGR_CACHE_DIR', 'hip_cache'), ('XDG_CACHE_HOME', 'xdg_cache'),
    ('TORCHINDUCTOR_CACHE_DIR', 'inductor_cache'), ('MPLCONFIGDIR', 'mpl_config'),
    ('TORCH_HOME', 'torch_home'), ('CUDA_CACHE_PATH', 'cuda_cache'),
    ('HIP_CACHE_DIR', 'hip_cache'), ('MIOPEN_USER_DB_PATH', 'miopen_db'),
    ('MIOPEN_CUSTOM_CACHE_DIR', 'miopen_cache')):
    path = RUNTIME / folder
    path.mkdir(parents=True, exist_ok=True)
    os.environ[variable] = str(path)
os.environ['ROCFFT_RTC_CACHE_PATH'] = str(RUNTIME / 'rocfft_runtime_cache.db')

import numpy as np
import torch
import triton

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from triton_cryoem.polar_ring_fft import PolarRingGrid, PolarRingScorer
import triton_cryoem.polar_template_builder as builder

APIX = 1.06


def pdb_volume(path, d):
    # Load only audited pure data helpers; do not execute the sibling's setup
    # (which writes separate benchmark outputs and changes cache locations).
    source = ROOT / 'benchmarks/cryoem/benchmark_polar_pka_synthetic.py'
    tree = ast.parse(source.read_text())
    defs = [node for node in tree.body if isinstance(node, ast.FunctionDef)
            and node.name in ('atomic_model', 'density')]
    scope = dict(globals())
    exec(compile(ast.Module(body=defs, type_ignores=[]), str(source), 'exec'), scope)
    xyz, mass, metadata = scope['atomic_model'](path)
    assert metadata['is_pka_structure'], 'benchmark requires actual 1ATP'
    return scope['density'](xyz, mass, d, 'cuda', torch.float32), metadata


def measure(fn, repeats=5, warmup=2):
    for i in range(warmup):
        before = time.monotonic()
        value = fn()
        torch.cuda.synchronize()
        del value
        if torch.cuda.memory_reserved() > int(4.5*1024**3):
            clean()
        if os.environ.get('CRYOEM_BENCH_PROGRESS'):
            print('warmup', i, round(time.monotonic()-before, 3), 's', flush=True)
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    times = []
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for _ in range(repeats):
        start.record()
        value = fn()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
        del value
        if os.environ.get('CRYOEM_BENCH_PROGRESS'):
            print('sample', len(times), round(times[-1], 3), 'ms', flush=True)
        if torch.cuda.memory_reserved() > int(4.5*1024**3):
            clean()
    return dict(median_ms=statistics.median(times), samples_ms=times,
                warmup=warmup, repeats=repeats, clock='torch.cuda.Event',
                allocator_cache='retained unless reservation exceeds 4.5 GiB; any release is outside events; full-shape JIT and FFT warmup',
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                baseline_allocated_bytes=baseline, extrapolated=False)


def clean():
    if os.environ.get('CRYOEM_BENCH_PROGRESS'):
        print('releasing idle cache', torch.cuda.memory_reserved(), flush=True)
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    if os.environ.get('CRYOEM_BENCH_PROGRESS'):
        print('cache released', torch.cuda.memory_reserved(), flush=True)


def kernel_resources():
    result = []
    directory = RUNTIME / 'dual_brick_assembly'
    directory.mkdir(exist_ok=True)
    for name in ('_patch_index_kernel', '_interpolate_csr_kernel',
                 '_cross_synthesize_kernel', '_energy_analyze_kernel',
                 '_transpose_bank_kernel', '_finish_kernel', '_build_kernel'):
        fn = getattr(builder, name)
        for cache in fn.device_caches.values():
            for kernel in cache[0].values():
                asm = kernel.asm.get('amdgcn', '')
                output = directory / (name+'_'+kernel.hash[:16]+'.amdgcn')
                output.write_text(asm)
                def field(key):
                    found = re.search(r'\.'+key+r':\s*(\d+)', asm)
                    return int(found.group(1)) if found else None
                result.append(dict(name=name, role='previous_un_csr_baseline' if name == '_build_kernel' else 'production',
                    hash=kernel.hash, assembly=str(output),
                    vgpr_count=field('vgpr_count'), vgpr_spill_count=field('vgpr_spill_count'),
                    sgpr_spill_count=field('sgpr_spill_count'),
                    compiled_n_regs=kernel.n_regs, compiled_n_spills=kernel.n_spills,
                    lds_bytes=kernel.metadata.shared, wmma_instructions=asm.count('v_wmma')))
    return result


def stage_timings(fine, frames, grid, interpolation, repeats):
    v, r, m = len(frames), grid.n_rings, grid.n_phi//2
    coords = grid.coords[:, :m].contiguous()
    chunks = [(lo, frames[lo:lo+4096]) for lo in range(0, v, 4096)]
    def index_all():
        # Sequential release matches the production superchunk memory budget.
        for _, f in chunks:
            idx = builder.build_brick_csr(f, coords, fine.shape[0])
            del idx
    index_time = measure(index_all, repeats)
    indices = [builder.build_brick_csr(f, coords, fine.shape[0]) for _, f in chunks]
    index_bytes = sum(idx['ids'].numel()*4+idx['ends'].numel()*4 for idx in indices)
    g = torch.empty((grid.bandlimit+1, r, v), device='cuda', dtype=torch.complex64)
    h = torch.empty((min(2*grid.bandlimit, m)//2+1, r, v), device='cuda', dtype=torch.complex64)
    errors = torch.empty((v, r), device='cuda')
    def gather_all():
        for (_, f), idx in zip(chunks, indices):
            samples = builder.interpolate_brick_csr(fine, f, coords, idx, 2, interpolation)
            del samples
    gather = measure(gather_all, repeats)
    def combined():
        for (lo, f), idx in zip(chunks, indices):
            samples = builder.interpolate_brick_csr(fine, f, coords, idx, 2, interpolation)
            builder.analyze_semicircle(samples, grid, g, h, errors, lo)
            del samples
    both = measure(combined, repeats)
    return dict(csr_index=index_time, interpolation_stage=gather,
                interpolation_and_wmma=both, csr_storage_bytes_all_chunks=index_bytes,
                max_csr_chunk_bytes=max(idx['ids'].numel()*4+idx['ends'].numel()*4 for idx in indices),
                max_sample_chunk_bytes=min(v, 4096)*r*m*8,
                scope='prebuilt CSR for interpolation/WMMA; final bank packing is included in public core and total timings')


def old_fused_core(fine, frames, grid):
    # The staged tiled8 algorithm, measured at the complete requested V.
    v, r, m, hc = len(frames), grid.n_rings, grid.n_phi//2, grid.bandlimit+1
    he = min(2*grid.bandlimit, m)//2+1
    basis = builder._analysis_matrices(grid.n_phi, grid.bandlimit, str(fine.device))
    gs, hs, errors = [], [], []
    # Execute the original kernel in bounded independent banks and assemble all
    # views. This also bounds the original kernel's strided output working set.
    for lo in range(0, v, 4096):
        count = min(4096, v-lo)
        g = torch.empty((hc, r, count), device='cuda', dtype=torch.complex64)
        h = torch.empty((he, r, count), device='cuda', dtype=torch.complex64)
        err = torch.empty((count, r), device='cuda')
        builder._build_kernel[(triton.cdiv(r, 16), count)](
            torch.view_as_real(fine), frames[lo:lo+count],
            grid.coords[:, :m].contiguous(), grid.radial_weights,
            *basis, torch.view_as_real(g), torch.view_as_real(h), err,
            fine.shape[0], count, r, m, hc, he, 2, True, 16,
            max(16, triton.next_power_of_2(m)), max(8, triton.next_power_of_2((hc+1)//2)),
            max(16, triton.next_power_of_2(he)), num_warps=8, enable_fp_fusion=False)
        gs.append(g); hs.append(h); errors.append(err)
    if len(gs) == 1:
        return gs[0], hs[0], errors[0]
    return torch.cat(gs, -1), torch.cat(hs, -1), torch.cat(errors, 0)


def verify_selected_views(volume, frames, grid, dtype, interpolation):
    """Check actual full-build outputs at every superchunk seam against legacy."""
    views = len(frames)
    selected = sorted({0, views-1} | {i for boundary in range(4096, views, 4096)
                                      for i in (boundary-1, boundary)})
    model = PolarRingScorer(volume, frames, grid, matrix_dtype=dtype, interpolation=interpolation)
    values = []
    for bank in (model._cross_bank, model._energy_bank):
        data = bank['packed'].reshape(-1, grid.n_rings, views, 2)[:, :, selected].float()
        if dtype != torch.float32:
            data *= bank['scale'][:, None, selected, None]
        values.append(torch.view_as_complex(data.contiguous()).cpu())
    norm = model.template_truncation_norm[selected].cpu()
    del model
    legacy = PolarRingScorer(volume, frames[selected], grid, matrix_dtype=torch.float32,
                             interpolation=interpolation, use_fused_builder=False)
    def relative(x, y):
        return float(torch.linalg.vector_norm(x-y.cpu())/torch.linalg.vector_norm(y.cpu()).clamp_min(1e-30))
    result = dict(views=selected, cross_relative_l2=relative(values[0], legacy._g),
                  energy_relative_l2=relative(values[1], legacy._h_even),
                  norm_relative_l2=relative(norm, legacy.template_truncation_norm))
    tolerance = 5e-6 if dtype == torch.float32 else 5e-4
    assert result['cross_relative_l2'] < tolerance, result
    assert result['energy_relative_l2'] < tolerance, result
    assert result['norm_relative_l2'] < 5e-6, result
    return result


def active_radius_timings(volume, grid, repeats):
    """Measure active-node pruning with the exact, unchanged oversampling FFT."""
    radius = grid.radius/2
    active = builder.active_polar_grid(grid, active_radius=radius)
    frames = grid.fibonacci_frames(256).contiguous()
    fine = builder.prepare_oversampled_volume(volume)
    stages = stage_timings(fine, frames, active, 'cubic', repeats)
    core = measure(lambda:builder.build_polar_template_bank(
        volume, frames, grid, active_radius=radius, oversampled_volume=fine), repeats)
    return dict(views=256, active_radius=radius, nr_active=active.n_rings,
                full_rings=grid.n_rings, stages=stages, public_core=core,
                fine_shape=list(fine.shape), fft_cropped=False,
                note='Only active quadrature nodes are indexed and gathered. The exact FFT is unchanged.')


def _run_isolated(args):
    """Give each full constructor comparison a fresh HIP context."""
    directory = RUNTIME/'dual_brick_cases'
    directory.mkdir(exist_ok=True)
    result, rows, kernels, sessions = None, [], {}, []
    for views in args.views:
        for dtype in args.dtypes:
            for interpolation in args.interpolations:
                output = directory/f'v{views}_{dtype}_{interpolation}.json'
                command = [sys.executable, '-B', str(Path(__file__).resolve()),
                           '--views', str(views), '--dtypes', dtype,
                           '--interpolations', interpolation, '--single-process',
                           '--repeats', str(args.repeats), '--pdb', str(args.pdb), '--output', str(output)]
                reuse = args.output if rows else args.reuse_profile
                if reuse is not None:
                    command += ['--reuse-profile', str(reuse)]
                subprocess.run(command, check=True, cwd=ROOT)
                part = json.loads(output.read_text())
                if result is not None and result['source_sha256'] != part['source_sha256']:
                    raise RuntimeError('Implementation changed during benchmark')
                result = part
                rows.extend(part['rows'])
                kernels.update({k['hash']:k for k in part['kernels']})
                sessions.append(dict(timestamp=part['timestamp'], views=views,
                                     matrix_dtype=dtype, interpolation=interpolation,
                                     oversampling_fft=part['oversampling_fft'], report=str(output)))
                result.update(rows=rows, kernels=list(kernels.values()), measurement_sessions=sessions,
                              process_isolation='One fresh HIP process per view/dtype/interpolation case',
                              completed_cases=len(rows),
                              expected_cases=len(args.views)*len(args.dtypes)*len(args.interpolations))
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(json.dumps(result, indent=2))
    print(args.output, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--views', type=int, nargs='+', default=[256, 16384])
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--dtypes', choices=['float32', 'float16'], nargs='+', default=['float32', 'float16'])
    parser.add_argument('--interpolations', choices=['cubic', 'linear'], nargs='+', default=['cubic', 'linear'])
    parser.add_argument('--reuse-profile', type=Path)
    parser.add_argument('--single-process', action='store_true')
    parser.add_argument('--pdb', type=Path, default=RUNTIME.parent/'1ATP.cif')
    parser.add_argument('--output', type=Path, default=RUNTIME/'dual_brick_csr_benchmark.json')
    args = parser.parse_args()
    if not args.single_process and len(args.views)*len(args.dtypes)*len(args.interpolations) > 1:
        _run_isolated(args)
        return
    if os.environ.get('CRYOEM_BENCH_PROGRESS'):
        faulthandler.dump_traceback_later(45, repeat=True)
    volume, pdb = pdb_volume(args.pdb, 256)
    grid = PolarRingGrid(256, bandlimit=63, n_phi=256, n_rings=108, radius=108, device='cuda')
    result = dict(timestamp=datetime.now(timezone.utc).isoformat(), pdb=pdb,
        device=str(torch.cuda.get_device_properties(0)), torch=torch.__version__, triton=triton.__version__,
        geometry=dict(D=256, R=108, Nr=108, L=63, A=256, oversample=2, superchunk=4096,
                      brick_size=32, radial_patch=2, angular_patch=16, csr_shards=16),
        architecture='Morton ordered micro-patch Brick-CSR, exact per-corner folding, separate WMMA passes',
        caveats=['No claim of exactly one GDDR read per voxel; cache reuse is hardware scheduled.',
                 'Previous fused baseline measures all views in <=4096-view banks plus concatenation; the original single-launch 16384-view attempt did not complete before termination. This baseline is explicitly chunked, not the original full-launch timing.',
                 'Legacy numerics are unchanged; completed chunk lists and the fine volume are released before static-bank packing to bound its peak memory.',
                 'FFT remains full-size: cropping its output is not equivalent to a smaller FFT.'],
        source_sha256={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in
                       ['triton_cryoem/polar_template_builder.py','triton_cryoem/polar_ring_fft.py']}, rows=[])
    result['oversampling_fft'] = measure(lambda:builder.prepare_oversampled_volume(volume), args.repeats)
    prior = json.loads(args.reuse_profile.read_text()) if args.reuse_profile else None
    if prior is not None and prior['source_sha256'] != result['source_sha256']:
        raise ValueError('Profile reuse requires identical implementation hashes')
    if prior is not None and prior['pdb']['sha256'] != pdb['sha256']:
        raise ValueError('Profile reuse requires the same 1ATP input')
    def save():
        result['kernels'] = kernel_resources()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2))
    for v in args.views:
        frames = grid.fibonacci_frames(v).contiguous()
        fine = builder.prepare_oversampled_volume(volume)
        stages = {}
        prior_rows = [] if prior is None else [row for row in prior['rows'] if row['views'] == v]
        for interpolation in args.interpolations:
            print('stages', v, interpolation, flush=True)
            existing = next((row for row in prior_rows if row['interpolation'] == interpolation), None)
            keys = ('csr_index', 'interpolation_stage', 'interpolation_and_wmma',
                    'csr_storage_bytes_all_chunks', 'max_csr_chunk_bytes', 'max_sample_chunk_bytes', 'scope')
            stages[interpolation] = ({key:existing[key] for key in keys} if existing is not None else
                                     stage_timings(fine, frames, grid, interpolation, args.repeats))
            clean()
        print('old fused', v, flush=True)
        previous = (prior_rows[0]['previous_un_csr_fused_cubic_core'] if prior_rows else
                    measure(lambda:old_fused_core(fine, frames, grid), args.repeats))
        del fine
        clean()
        for dtype_name in args.dtypes:
            dtype = getattr(torch, dtype_name)
            for interpolation in args.interpolations:
                print('total', v, dtype, interpolation, flush=True)
                opts = dict(matrix_dtype=dtype, interpolation=interpolation)
                total = measure(lambda:PolarRingScorer(volume, frames, grid, **opts), args.repeats)
                clean()
                legacy = measure(lambda:PolarRingScorer(volume, frames, grid, use_fused_builder=False, **opts), args.repeats)
                clean()
                fine = builder.prepare_oversampled_volume(volume)
                core = measure(lambda:builder.build_polar_template_bank(volume, frames, grid, oversampled_volume=fine, **opts), args.repeats)
                del fine
                clean()
                accuracy = verify_selected_views(volume, frames, grid, dtype, interpolation)
                clean()
                row = dict(views=v, matrix_dtype=str(dtype), interpolation=interpolation,
                    **stages[interpolation], core_including_index_validation_pack=core,
                    seam_accuracy_vs_legacy_fp32=accuracy,
                    total_scorer=total, legacy_total_scorer=legacy,
                    previous_un_csr_fused_cubic_core=previous,
                    total_speedup_vs_legacy=legacy['median_ms']/total['median_ms'])
                result['rows'].append(row)
                save()
                print(json.dumps({k:row[k] for k in ('views','matrix_dtype','interpolation','total_speedup_vs_legacy')}), flush=True)
    result['active_radius_probe'] = active_radius_timings(volume, grid, args.repeats)
    save()
    print(args.output, flush=True)


if __name__ == '__main__':
    main()
