"""Polar search on Apple GPUs for the EMPIAR-10335 conditional sampler.

D=128, spherical quadrature with L=63, 256 angles and two-fold oversampling.
Retain all shifts for each of 15 sampled orientations. Use the upstream
priority-sampling correction in FP64 on the CPU, never self-normalize for SGD.
"""
from __future__ import annotations

import math
import torch
from triton_cryoem._polar_grid import _pad_half, gumbel_ht_weights
from triton_cryoem.ab_initio import evaluate_ctf, _gradient
from triton_cryoem.metal.ops import _check, _lib
from triton_cryoem.metal.refine import compact_project

A = 256
K = 15


def _pack_dynamic(a):
    # [harmonic, observation, ring] x [harmonic, ring, view]
    return torch.cat((a.real, a.imag), -1).contiguous()


def _pack_static(b):
    re, im = b.real, b.imag
    return torch.stack((torch.cat((re, -im), 1), torch.cat((im, re), 1)), -1).flatten(2)


def _contract(a, b, start, stop):
    product = a @ b[:, :, 2*start:2*stop]
    return torch.view_as_complex(product.view(*product.shape[:2], -1, 2)).permute(1, 2, 0)


def templates(volume, frames, grid):
    """Use the same half-spectrum cubic interpolation and parity as PolarRingScorer."""
    d, v, r = len(volume), len(frames), grid.n_rings
    xy = (grid.coords.to('mps') * 2).contiguous()
    fine = _pad_half(volume, 3, 2).contiguous()
    raw = volume.new_empty((v, r, A))
    _lib().template_rings(torch.view_as_real(fine), frames.contiguous(), xy, torch.view_as_real(raw),
                          2*d, r*A, threads=raw.numel())
    half = .5*(raw[..., :128] + raw[..., 128:].conj())
    spectrum = torch.fft.fft(torch.cat((half, half.conj()), -1))
    spectrum[..., 64:193] = 0
    rings = torch.fft.ifft(spectrum)
    parity = torch.arange(64, device=frames.device) % 2 == 1
    g = torch.where(parity, torch.fft.rfft(rings.imag)[..., :64],
                   torch.fft.rfft(rings.real)[..., :64])
    h = torch.fft.rfft(rings.abs().square())[..., :127:2]
    return _pack_static(g.permute(2, 1, 0)), _pack_static(h.permute(2, 1, 0))


def observations(raw, ct, shifts, noise, grid):
    """Apply translations before interpolation, in the original image frame."""
    n, d, _ = raw.shape
    q, r = shifts.shape[1], grid.n_rings
    xy = grid.coords.to('mps')
    radial = grid.radial_weights.to('mps')[:, None]
    ctf = evaluate_ctf(ct, xy.reshape(-1, 2), d).reshape(n, r, A)
    inv = noise[grid.coords.norm(dim=-1).round().long()].reciprocal().to('mps')
    energy = torch.fft.rfft(inv * ctf.square())[..., :127:2]
    b = _pack_dynamic((energy*radial).permute(2, 0, 1).conj())
    # Construct short phase tables in FP64. The complex image FFTs run on MPS.
    angular = 2*math.pi*shifts.cpu().double()
    row = angular[..., 0, None] * torch.fft.fftfreq(d, dtype=torch.float64)
    col = angular[..., 1, None] * torch.fft.rfftfreq(d, dtype=torch.float64)
    rows, cols = ((1j*x).exp().cfloat().to('mps') for x in (row, col))
    cross = ctf * inv
    a = raw.real.new_empty((64, n*q, 2*r))
    h = torch.arange(64, device='mps')
    xy = (xy*2).contiguous()
    for start in range(0, n, 16):
        i = slice(start, min(start+16, n))
        shifted = raw[i, None] * rows[i, :, :, None] * cols[i, :, None, :]
        fine = _pad_half(shifted.flatten(0, 1), 2, 2).contiguous()
        y = raw.new_empty((len(fine)//q, q, r, A))
        _lib().particle_rings(torch.view_as_real(fine), xy, torch.view_as_real(y),
                              2*d, r*A, threads=y.numel())
        f = torch.fft.fft(y * cross[i, None])
        pos, neg = f[..., :64], f.index_select(-1, (-h) % A).conj()
        folded = torch.where(h % 2 == 0, .5*(pos+neg), -.5j*(pos-neg))
        u = (folded*radial).reshape(-1, r, 64).permute(2, 0, 1).conj()
        a[:, i.start*q:i.stop*q] = _pack_dynamic(u)
    return a, b


def basis():
    phase = torch.arange(64, dtype=torch.float64)[:, None] * torch.arange(A) * (2*math.pi/A)
    w = torch.stack((2*phase.cos(), -2*phase.sin()), 1).flatten(0, 1)
    w[0] = 1.
    return (w * (2*math.pi/(A*A))).float().to("mps")


def score_tile(banks, data, logp, start, stop, weights):
    n, q = logp.shape
    v = stop-start
    c = _contract(data[0], banks[0], start, stop)
    e = _contract(data[1], banks[1], start, stop)
    half = torch.fft.irfft(e.contiguous(), n=A//2)*(math.pi/A)
    energy = torch.cat((half, half), -1)
    logits = (torch.view_as_real(c).flatten(-2) @ weights).reshape(n, q, v*A)
    z = logp.new_empty((n, v*A))
    _lib().polar_lse(logits, logp, energy, z, v, q, threads=z.numel())
    return z, logits


@torch.no_grad()
def sample(volume, raw, ct, shifts, logp, noise, frames, grid, rng):
    """Draw 15 distinct rotations. A CPU generator allows exact replay of upstream uniforms."""
    n, q = logp.shape
    if (not 1 <= n <= 128 or raw.shape != (n, 128, 65) or volume.shape != (128, 128, 65)
            or shifts.shape != (n, q, 2) or q not in (1, 9, 49)
            or frames.shape[1:] != (3, 3) or not 128 <= len(frames) <= 4096 or len(frames)%128
            or grid.coords.shape != (grid.n_rings, A, 2) or not 1 <= grid.n_rings <= 48
            or grid.coords.device.type != 'cpu' or grid.coords.dtype != torch.float32
            or not (grid.coords.abs().amax() <= 24)
            or grid.radius > 24 or (grid.n_phi, grid.bandlimit, grid.box_size) != (A, 63, 128)):
        raise ValueError("Expected D128, L63, Q1/9/49, radius <=24 and complete view tiles")
    _check(volume, "volume", (128, 128, 65), torch.complex64)
    _check(raw, "raw", (n, 128, 65), torch.complex64)
    _check(ct, "ct", (n, 9))
    _check(frames, "frames", (len(frames), 3, 3))
    _check(logp, "logp", (n, q))
    _check(shifts, "shifts", (n, q, 2))
    _check(noise, "noise", (65,))
    banks = templates(volume, frames, grid)
    data = observations(raw, ct, shifts, noise, grid)
    weights = basis()
    tiles, partitions = [], []
    for lo in range(0, len(frames), 128):
        z, logits = score_tile(banks, data, logp, lo, lo+128, weights)
        if rng.device.type == 'cpu':
            z = z.cpu().double()
            u = torch.rand(z.shape, dtype=z.dtype, generator=rng)
            perturb = -(-u.clamp_min_(1.e-100).log_()).log_()
        else:
            u = torch.rand(z.shape, device=z.device, generator=rng)
            perturb = -(-u.clamp_min_(1.e-30).log_()).log_()
        val, idx = (z+perturb).topk(K+1, 1)
        plain = z.gather(1, idx)
        partitions.append(z.logsumexp(1))
        keep = logits.gather(2, idx.to('mps')[:, None].expand(-1, q, -1)).transpose(1, 2)
        tiles.append((val, idx+lo*A, plain, keep))
        del logits
    ranks, indices, scores, conditional = (torch.cat(part, 1).cpu() for part in zip(*tiles))
    order = ranks.topk(K+1, 1).indices
    total = torch.stack(partitions, 1).cpu().double().logsumexp(1, keepdim=True)
    cutoff = ranks.gather(1, order[:, K:])-total
    chosen = order[:, :K]
    ht = gumbel_ht_weights(scores.gather(1, chosen)-total, cutoff).float()
    ids = indices.gather(1, chosen)
    post = (conditional[torch.arange(n)[:, None], chosen]+logp.cpu()[:, None]).softmax(-1)
    frame = frames.cpu()[ids//A]
    angle = grid.angles[ids%A]
    co, si = angle.cos()[..., None], angle.sin()[..., None]
    rot = torch.stack((frame[..., 0]*co+frame[..., 1]*si,
                       -frame[..., 0]*si+frame[..., 1]*co, frame[..., 2]), -1)
    return rot, post, ht


def accumulate(volume, raw, ct, coords, shells, noise, rot, post, ht, shifts):
    """Use the unnormalized HT weights for the adjoint and noise moment."""
    d = len(volume)
    n, k = ht.shape
    compact = raw[:, coords[:, 1] % d, coords[:, 0]]
    ctf = evaluate_ctf(ct, coords, d)
    angles = (2*math.pi/d) * (shifts @ coords[:, [1, 0]].float().T)
    phase = torch.complex(post @ angles.cos(), post @ angles.sin())
    aligned = (compact[:, None]*phase).flatten(0, 1)
    rotations = rot.flatten(0, 1).contiguous()
    weights = (ht*k).flatten().contiguous()
    c = ctf.repeat_interleave(k, 0)
    g, h, _ = _gradient(volume, aligned, coords, c, None, rotations,
                        shifts.new_zeros((n*k, 2)), d, True,
                        frequency_weights=noise[shells].reciprocal(), particle_weights=weights)
    pred = c * compact_project(volume, rotations, coords)
    residual = (compact.abs().square().repeat_interleave(k, 0) + pred.abs().square()
                - 2*(aligned*pred.conj()).real)
    return g, h, (residual*weights[:, None]).sum(0)/(n*k)
