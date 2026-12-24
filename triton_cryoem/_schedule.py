"""Generate a bounded hard-EM search space without a model-name database."""

from dataclasses import dataclass
from math import ceil, isfinite, isqrt
from statistics import median


@dataclass(frozen=True)
class Hardware:
    backend: str
    units: int = 0
    cache: int = 0
    lanes: int = 0
    max_threads: int = 0


@dataclass(frozen=True)
class Shape:
    d: int
    n: int
    m: int
    ctf: bool

    def __post_init__(self):
        if self.d < 4 or self.d % 2 or min(self.n, self.m) < 1:
            raise ValueError("expected even D >= 4 and positive N and M")

    @property
    def k(self):
        # One element of each Friedel pair in the integer disk, including DC.
        r = self.d // 2 - 1
        return 1 + r + sum(1 + 2 * isqrt(r * r - x * x) for x in range(1, r + 1))


def _widths(hw, s, k):
    # Active FP32 features, slices, a flat index and one partial table.
    # Include a neighbor on either side to allow for associativity and eviction.
    if hw.cache > 0:
        available = hw.cache * 4 // 5 - 4 * s.n * s.m
        center = max(256, (available // (12 * s.n + 8 * s.m + 4)) // 256 * 256)
        candidates = (center, (center // 512) * 256, center * 2)
    else:
        candidates = (1024, 2048, 4096)
    return [w for w in candidates if 256 <= w < k and ceil(k / w) <= 48]


def _metal(hw, s, k, partial_limit, preserve_scores):
    e, m = {"public": {}}, {"public": {}}
    if not preserve_scores:
        for a, b in ((2, 4), (4, 4), (4, 8), (8, 8)):
            blocks = ceil(s.n / a) * ceil(s.m / b)
            target = max(1, ceil(64 * (hw.units or 16) / blocks))
            extra = min(16, max(1, k // 256), 1 << (target - 1).bit_length())
            for parts in sorted({1, extra}):
                if parts > 1 and 4 * parts * s.n * s.m > partial_limit:
                    continue
                if blocks * parts * 32 <= 0xFFFFFFFF:
                    e[f"metal-{a}x{b}-p{parts}"] = {"tile": (a, b), "splits": parts}
    for mode in ("scatter", "grouped", "bricks"):
        if mode == "bricks" and s.n * k > 0x7FFFFFFF // 8:
            continue
        for size in (64, 128, 256):
            m[f"{mode}-{size}"] = {"mode": mode, "group_size": size}
    return e, m


def candidates(hw, s, *, partial_limit, preserve_scores):
    """Return allowlists of named E and M variants. Only local measurements rank them."""
    k, n, m = s.k, s.n, s.m
    partial_limit = min(partial_limit, 4 * 0x7FFFFFFF)
    if hw.backend == "mps":
        return _metal(hw, s, k, partial_limit, preserve_scores)
    es, ms = {"public": {}}, {"public": {}, "scatter": {}, "gather": {}}
    kp = ceil(k / 128) * 128
    if max(3 * n * kp, 2 * m * kp, n * m, 2 * s.d * s.d * (s.d // 2 + 1)) > 0x7FFFFFFF:
        return {"public": {}}, {"public": {}}
    lanes = hw.lanes or 16

    def supported(a, b, warps):
        # Proxy for live accumulators per lane. The compiler can still reject a tile.
        threads = lanes * warps
        return (not hw.max_threads or threads <= hw.max_threads) and a * b * 32 <= 128 * threads

    if not preserve_scores:
        blocks = [(8, 16, 4), (8, 32, 8), (16, 16, 2), (16, 16, 4)]
        if n < 64 or m < 16:
            blocks.insert(0, (4, 8, 2))
        for a, b, w in blocks:
            if not supported(a, b, w):
                continue
            tiles = ceil(n / a) * ceil(m / b)
            waves = max(1, ceil(2 * hw.units / tiles))
            split = min(16, max(1, k // 256), 1 << (waves - 1).bit_length())
            parts = {1, split}
            if b == 32 and k >= 8192:
                parts.add(2)
            stages = 1 if hw.backend == "hip" or w == 2 else 2
            for p in sorted(parts):
                if p > 1 and 4 * n * m * p > partial_limit:
                    continue
                es[f"full-{a}x{b}-w{w}-p{p}"] = {"tile": (a, b, 32, p, w, stages, True, True)}
        widths = _widths(hw, s, k)
        # Few output tiles need parallel K reduction more than serial slabs.
        if ceil(n / 8) * ceil(m / 16) >= max(1, hw.units // 2):
            for i, width in enumerate(widths):
                if 4 * n * m * ceil(k / width) > partial_limit:
                    continue
                feasible = [b for b in ((16, 16, 2), (8, 16, 4), (8, 32, 8)) if supported(*b)]
                for a, b, w in feasible[: 2 if i == 0 else 1]:
                    es[f"slab-{width}-{a}x{b}-w{w}"] = {"width": width, "block": (a, b, w)}
    if m <= min(65535, 8 * n):
        groups = [(8, 64, 2, True), (8, 128, 4, True), (8, 128, 4, False), (4, 128, 4, False)]
        if n < 4 * m:
            groups.append((1, 128, 4, False))
        for a, b, w, t in groups:
            if hw.max_threads and w * lanes > hw.max_threads:
                continue
            for radial in (False, True) if b == 64 else (False,):
                order = "ring" if radial else "pose" if t else "freq"
                ms[f"group-{a}x{b}-{order}"] = {"config": (a, b, w, 1, t), "radial": radial}
    return es, ms


def faster(base, trial):
    """Require a paired median gain and a consistent majority of wins."""
    if len(base) != len(trial) or len(base) < 4:
        return False
    ratios = [a / b for a, b in zip(base, trial) if 0 < a and 0 < b and isfinite(a) and isfinite(b)]
    return (
        len(ratios) == len(base)
        and median(ratios) >= 1.03
        and 3 * sum(r > 1 for r in ratios) >= 2 * len(ratios)
    )
