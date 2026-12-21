"""Canonical STAR particle references without importing torch or opening image data."""
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path

from ._star import Block, Loop, integer


def particle_table(blocks: list[Block]) -> tuple[Block, Loop, dict[int, dict[str, str]]]:
    candidates = [(b, loop) for b in blocks for loop in b.loops if "_rlnImageName" in loop.columns]
    if len(candidates) != 1:
        raise ValueError("Expected exactly one particle loop with _rlnImageName")
    optics = {}
    for block in blocks:
        if block.name != "optics":
            continue
        for loop in block.loops:
            if "_rlnOpticsGroup" not in loop.columns:
                continue
            for row in loop.rows:
                group = integer(row, "_rlnOpticsGroup")
                if group in optics:
                    raise ValueError("Duplicate optics group")
                optics[group] = dict(block.values, **row)
        if not optics:
            raise ValueError("Empty or malformed optics table")
    block, loop = candidates[0]
    return block, loop, optics


FileKey = tuple[int, int] | Path
ImageKey = tuple[FileKey, int]


@dataclass(frozen=True)
class Stack:
    path: Path
    identity: FileKey
    exists: bool


class StackResolver:
    """Resolve once per stack per STAR. Reject competing project and cwd files."""

    def __init__(self, star_path: Path):
        star = star_path.resolve()
        self.root = star.parent
        self.roots = tuple(dict.fromkeys((*star.parents, Path.cwd())))
        self._cache: dict[str, Stack] = {}
        self.labels: dict[FileKey, str] = {}
        self.missing: set[Path] = set()

    def _resolve(self, name: str) -> Stack:
        path = Path(name)
        candidates = (path,) if path.is_absolute() else (root / path for root in self.roots)
        matches = {}
        for candidate in candidates:
            if candidate.is_file():
                resolved = candidate.resolve()
                stat = resolved.stat()
                key = (stat.st_dev, stat.st_ino) if stat.st_ino else resolved
                matches.setdefault(key, resolved)
        if len(matches) > 1:
            raise ValueError(f"Ambiguous particle stack {name!r}: {list(map(str, matches.values()))}. "
                             "Use an absolute path in _rlnImageName.")
        if matches:
            key, resolved = next(iter(matches.items()))
        else:
            key = resolved = (self.root / path).resolve()
            self.missing.add(resolved)
        # Use a portable label only for ordering. Inodes change when a tree is copied.
        try:
            label = Path(os.path.relpath(resolved, self.root)).as_posix()
        except ValueError:  # Windows paths on different drives
            label = resolved.as_posix()
        self.labels[key] = min(label, self.labels.get(key, label))
        return Stack(resolved, key, bool(matches))

    def image(self, image_name: str, *, require_file: bool = False) -> tuple[Stack, int]:
        raw, sep, name = image_name.partition("@")
        if not sep:
            raw, name = "1", raw
        if not name or not raw.isdecimal() or int(raw) < 1:
            raise ValueError(f"Invalid particle index or stack in {image_name!r}")
        if name not in self._cache:
            self._cache[name] = self._resolve(name)
        stack = self._cache[name]
        if require_file and not stack.exists:
            raise FileNotFoundError(f"Cannot resolve particle stack {name!r} from {self.root}")
        return stack, int(raw) - 1


def assign_halves(keys: list[ImageKey], labels: dict[FileKey, str], require_halfsets: bool) -> list[int]:
    def order(key):
        identity, index = key
        return hashlib.sha256(f"{index}@{labels[identity]}".encode("utf-8")).digest()

    unique = sorted(set(keys), key=order)
    if require_halfsets and len(unique) < 2:
        raise ValueError("Need two distinct particles for two halves")
    assignment = {key: 1 + i % 2 for i, key in enumerate(unique)}
    return [assignment[key] for key in keys]
