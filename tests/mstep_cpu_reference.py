"""Independent FP64 M-step oracle using direct phases and full-grid scatter."""
import itertools

import numpy as np


def reference(d, compact, ct, x, y, precision, rotations, ids, shifts, offsets, p, rho, num, den):
    """Return updated copies of a Hermitian numerator and real normal accumulator."""
    num = np.asarray(num, dtype=np.complex128).copy()
    den = np.asarray(den, dtype=np.float64).copy()
    compact = np.asarray(compact, dtype=np.complex128)
    ids = np.asarray(ids, dtype=np.intp)
    x, y, precision, rotations, shifts, offsets, p, rho = (
        np.asarray(a, dtype=np.float64)
        for a in (x, y, precision, rotations, shifts, offsets, p, rho)
    )
    du, dv, angle, lam, cs, amp, pixel, bf, phase = np.asarray(ct, dtype=np.float64).T[..., None]
    r2 = (x*x + y*y)/(d*pixel)**2
    defocus = .5*(du + dv + (du - dv)*np.cos(2*(np.arctan2(y, x) - angle)))
    chi = np.pi*lam*r2*(defocus - .5*cs*lam**2*r2) + phase
    ctf = -np.exp(-.25*bf*r2)*(np.sqrt(1 - amp**2)*np.sin(chi) + amp*np.cos(chi))
    beta = np.where((x == 0) & (y == 0), 1., 2.)

    chunk = max(1, 65536 // max(1, x.size))
    for start in range(0, len(ids), chunk):
        sl = slice(start, start + chunk)
        n = ids[sl]
        mix = np.zeros((len(n), x.size), dtype=np.complex128)
        for j, offset in enumerate(offsets):
            sy, sx = (shifts[sl] + offset).T
            phi = (2*np.pi/d)*(sy[:, None]*y + sx[:, None]*x)
            mix += p[sl, j, None]*np.exp(1j*phi)
        source = precision*ctf[n]*compact[n]*mix
        normal = precision*ctf[n]**2*rho[sl, None]
        point = rotations[sl, None, :, 0]*x[:, None] + rotations[sl, None, :, 1]*y[:, None]
        flip = point[..., 0] < 0
        point[flip] *= -1
        source[flip] = source[flip].conj()
        base = np.floor(point).astype(np.intp)
        for corner in itertools.product((0, 1), repeat=3):
            node = base + corner
            u, v, w = np.moveaxis(node, -1, 0)
            weight = .5*beta*np.prod(1 - np.abs(node - point), axis=-1)
            keep = (u <= d//2) & (weight > 0)
            idx = (w[keep] % d, v[keep] % d, u[keep])
            np.add.at(num, idx, (weight*source)[keep])
            np.add.at(den, idx, (weight*normal)[keep])
            # Explicit conjugate deposits also give self-conjugate nodes their
            # full real weight. No final projection or compact-domain assumptions.
            face = keep & ((u == 0) | (u == d//2))
            mirror = (-w[face] % d, -v[face] % d, u[face])
            np.add.at(num, mirror, (weight*source)[face].conj())
            np.add.at(den, mirror, (weight*normal)[face])
    return num, den
