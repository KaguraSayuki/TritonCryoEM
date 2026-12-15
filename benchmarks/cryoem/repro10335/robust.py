"""Fixed-mask Monte Carlo FSC correction used for the 4 px streptavidin run."""

import numpy as np
from scipy import fft, ndimage

from triton_cryoem.blind_diagnostics import first_fsc_crossing

PIXEL = 1.072
D = 128
TRIALS, SEED = 128, 355002
FIRST, LAST = 43, 58


def frequency_grid(size):
    k = fft.fftfreq(size) * size
    return np.sqrt(
        k[:, None, None] ** 2
        + k[None, :, None] ** 2
        + np.arange(size // 2 + 1, dtype=float)[None, None, :] ** 2
    )


def envelope(average):
    """Largest connected region at 20% after a 15–10 Å cosine low pass."""
    box = len(average) * PIXEL
    radius = frequency_grid(len(average))
    taper = 0.5 + 0.5 * np.cos(np.pi * np.clip((radius - box / 15) / (box / 10 - box / 15), 0, 1))
    low = fft.fftshift(fft.irfftn(fft.rfftn(fft.ifftshift(average)) * taper, s=average.shape))
    low *= np.sign(low.flat[np.abs(low).argmax()])
    labels, count = ndimage.label(low > 0.2 * low.max(), structure=np.ones((3, 3, 3)))
    if not count:
        raise ValueError("No density for the FSC mask")
    largest = np.bincount(labels.ravel())[1:].argmax() + 1
    mol = ndimage.binary_fill_holes(labels == largest)
    dist = ndimage.distance_transform_edt(~mol)
    return (0.5 + 0.5 * np.cos(np.pi * np.clip((dist - 2) / 6, 0, 1))).astype("f")


def phase_pair(rng, size):
    """Hermitian boundary planes and independent interior phases for each half."""
    angle = rng.uniform(-np.pi, np.pi, size=(2, size, size, size // 2 + 1)).astype("f")
    phase = (np.cos(angle) + 1j * np.sin(angle)).astype("complex64")
    for c in (0, -1):
        plane = fft.fft2(rng.standard_normal((2, size, size), dtype="f"))
        phase[:, :, :, c] = plane / np.maximum(abs(plane), 1e-30)
    return phase


def corrected_row(reference, nulls, rng):
    """Combine 128 null curves before taking the first 0.143 crossing."""
    region = slice(FIRST, LAST + 1)
    masked = np.array(reference["masked"])[region]
    mean_null = nulls.mean(0)

    def correct(values):
        return (masked - values) / np.maximum(1.0 - values, 1e-12)

    def threshold(values):
        curve = np.array(reference["FSC_true"], dtype=float)
        curve[region] = values
        value = first_fsc_crossing(curve, 0.143, PIXEL)
        if value is None or not FIRST <= D * PIXEL / value <= LAST:
            return None
        return value

    corrected = correct(mean_null)
    groups = [threshold(correct(block.mean(0))) for block in np.split(nulls, 16)]
    samples = nulls[rng.integers(0, TRIALS, (2500, TRIALS))].mean(1)
    boot = [threshold(correct(x)) for x in samples]
    interval = None if None in boot else np.percentile(boot, [2.5, 97.5])
    return dict(
        corrected=corrected,
        masked=masked,
        mean_null=mean_null,
        sem=nulls.std(0, ddof=1) / np.sqrt(TRIALS),
        estimate=threshold(corrected),
        res8=groups,
        MC95=interval,
    )


def estimate(pairs, mask, reference):
    """Reuse each phase draw across variants, independently between halves."""
    radius = frequency_grid(D)
    shells = np.rint(radius).astype(np.int32)
    selected = (shells >= FIRST) & (shells <= LAST)
    weights = np.broadcast_to(1.0 + (np.arange(D // 2 + 1) != 0), selected.shape)[selected].astype("f")
    bins = shells[selected] - FIRST
    axes = (1, 2, 3)

    def binned(values):
        return np.bincount(bins, weights=weights * values)

    def masked_fsc(spectra):
        real = fft.irfftn(spectra, axes=axes, workers=2)
        a, b = fft.rfftn(real * mask, axes=axes, workers=2)[:, selected]
        denom = np.sqrt(binned(abs(a) ** 2) * binned(abs(b) ** 2))
        return binned((a * b.conj()).real) / np.maximum(denom, 1e-30)

    keys = ("0", "4", "5")
    modes = {}
    for key in keys:
        ref = reference[key]
        if ref["correction_start_shell"] > FIRST:
            raise ValueError("Phase randomization starts too late for the reported FSC interval")
        v = fft.rfftn(pairs[key], axes=axes)
        if not np.allclose(masked_fsc(v), ref["masked"][FIRST : LAST + 1], rtol=0, atol=5e-6):
            raise ValueError(f"Masked shell calculation disagrees with the full curve for stage {key}")
        modes[key] = (v, abs(v).astype("f"), radius > ref["randomization_start_shell"])
    rng = np.random.default_rng(SEED)
    nulls = {key: [] for key in keys}
    for trial in range(TRIALS):
        phase = phase_pair(rng, D)
        for key, (v, amplitudes, high) in modes.items():
            nulls[key].append(masked_fsc(np.where(high, amplitudes * phase, v)))
        if (trial + 1) % 32 == 0:
            print(f"FSC randomizations {trial + 1}/{TRIALS}", flush=True)
    rows = {key: corrected_row(reference[key], np.array(nulls[key]), rng) for key in keys}
    return dict(trials=TRIALS, seed=SEED, first=FIRST, last=LAST, rows=rows)
