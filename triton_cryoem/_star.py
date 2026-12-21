"""Dependency-free STAR reader shared by the agent and the RELION bridge."""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path


@dataclass
class Loop:
    columns: list[str]
    rows: list[dict[str, str]]


@dataclass
class Block:
    name: str
    values: dict[str, str] = field(default_factory=dict)
    loops: list[Loop] = field(default_factory=list)


def _tokens(text: str):
    lines = iter(enumerate(text.splitlines(), 1))
    for line_number, line in lines:
        if line.startswith(";"):
            parts = [line[1:]]
            for _, line in lines:
                if line.startswith(";"):
                    if line[1:].strip():
                        raise ValueError("Text after STAR semicolon delimiter")
                    break
                parts.append(line)
            else:
                raise ValueError("Unterminated STAR text field")
            yield "\n".join(parts), True
            continue

        i = 0
        while i < len(line):
            if line[i].isspace():
                i += 1
                continue
            if line[i] == "#":
                break
            if line[i] in "'\"":
                quote, start = line[i], i + 1
                i += 1
                while i < len(line):
                    if line[i] == quote and (i + 1 == len(line) or line[i + 1].isspace()):
                        yield line[start:i], True
                        i += 1
                        break
                    i += 1
                else:
                    raise ValueError(f"Unclosed STAR quote on line {line_number}")
            else:
                start = i
                while i < len(line) and not line[i].isspace():
                    i += 1
                yield line[start:i], False


def _control(token) -> bool:
    value, quoted = token
    return not quoted and (
        value.startswith("_")
        or value.lower().startswith("data_")
        or value.lower() in {"loop_", "stop_", "global_"}
        or value.lower().startswith("save_")
    )


def parse_star(text: str) -> list[Block]:
    tokens, blocks, i, current = list(_tokens(text)), [], 0, None
    while i < len(tokens):
        value, quoted = tokens[i]
        key = value.lower()

        if not quoted and key.startswith("data_"):
            if any(b.name == value[5:] for b in blocks):
                raise ValueError("Duplicate STAR block")
            current = Block(value[5:])
            blocks.append(current)
            i += 1
        elif current is None:
            raise ValueError("STAR content must start with data_")
        elif not quoted and key == "loop_":
            i += 1
            columns = []
            while i < len(tokens) and not tokens[i][1] and tokens[i][0].startswith("_"):
                columns.append(tokens[i][0])
                i += 1
            if not columns or len(columns) != len(set(columns)):
                raise ValueError("Missing or duplicate loop columns")

            values = []
            while i < len(tokens) and not _control(tokens[i]):
                values.append(tokens[i][0])
                i += 1
            if len(values) % len(columns):
                raise ValueError("Incomplete STAR loop row")

            rows = [
                dict(zip(columns, values[j : j + len(columns)]))
                for j in range(0, len(values), len(columns))
            ]
            current.loops.append(Loop(columns, rows))
            if i < len(tokens) and tokens[i] == ("stop_", False):
                i += 1
        elif not quoted and value.startswith("_"):
            if value in current.values or i + 1 >= len(tokens) or _control(tokens[i + 1]):
                raise ValueError(f"Missing or duplicate scalar {value}")
            current.values[value] = tokens[i + 1][0]
            i += 2
        else:
            raise ValueError(f"Unsupported STAR construct {value!r}")
    return blocks


def read_star(path) -> list[Block]:
    return parse_star(Path(path).read_text(encoding="utf-8-sig"))


def number(values: dict, key: str, default=None) -> float:
    value = values.get(key)
    if value is None or value in (".", "?"):
        if default is None:
            raise ValueError(f"Missing required field {key}")
        value = default
    try:
        value = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{key} must be numeric") from exc
    if not math.isfinite(value):
        raise ValueError(f"{key} must be finite")
    return value


def integer(values: dict, key: str, default=None) -> int:
    value = number(values, key, default)
    if value != math.floor(value):
        raise ValueError(f"{key} must be an integer")
    return int(value)
