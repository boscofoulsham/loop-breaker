"""Argument normalisation, fingerprints and a cheap similarity measure.

No ML, no dependencies. Two calls count as "near-identical" when the
character-trigram Jaccard similarity of their normalised arguments is at or
above the breaker's ``similarity`` setting.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import re
from typing import Any, Iterable

_WS = re.compile(r"\s+")
_ADDR = re.compile(r" at 0x[0-9a-fA-F]+")
_MAX_DEPTH = 20
_SHINGLE_LIMIT = 4096  # characters of the canonical string used for similarity


def _norm_str(s: str) -> str:
    return _WS.sub(" ", s).strip().casefold()


def _normalise(value: Any, ignore_keys: frozenset[str], depth: int) -> Any:
    if depth > _MAX_DEPTH:
        return "..."
    if value is None or isinstance(value, bool) or isinstance(value, int):
        return value
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return repr(value)
        return round(value, 6)
    if isinstance(value, str):
        stripped = value.strip()
        # Tool arguments often arrive as a JSON string (OpenAI-style tool calls).
        if stripped[:1] in ("{", "[") and stripped[-1:] in ("}", "]"):
            try:
                return _normalise(json.loads(stripped), ignore_keys, depth + 1)
            except (ValueError, RecursionError):
                pass
        return _norm_str(value)
    if isinstance(value, (bytes, bytearray)):
        return f"<bytes {len(value)} {hashlib.sha1(bytes(value)).hexdigest()[:12]}>"
    if isinstance(value, dict):
        return {
            str(k): _normalise(v, ignore_keys, depth + 1)
            for k, v in value.items()
            if str(k) not in ignore_keys
        }
    if isinstance(value, (list, tuple)):
        return [_normalise(v, ignore_keys, depth + 1) for v in value]
    if isinstance(value, (set, frozenset)):
        items = [_normalise(v, ignore_keys, depth + 1) for v in value]
        return sorted(items, key=lambda x: json.dumps(x, sort_keys=True, default=str))
    # pydantic models, dataclasses
    dump = getattr(value, "model_dump", None)
    if callable(dump):
        try:
            return _normalise(dump(), ignore_keys, depth + 1)
        except Exception:  # pragma: no cover - defensive
            pass
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        try:
            return _normalise(dataclasses.asdict(value), ignore_keys, depth + 1)
        except Exception:  # pragma: no cover - defensive
            pass
    return _norm_str(_ADDR.sub("", repr(value)))


def normalise(value: Any, ignore_keys: Iterable[str] = ()) -> Any:
    """Normalised, JSON-safe copy of ``value``.

    Dict keys are made strings (and sorted when dumped), strings are
    case-folded with whitespace collapsed, JSON strings are parsed, floats are
    rounded to 6 places, and keys listed in ``ignore_keys`` are dropped at
    every level.
    """
    return _normalise(value, frozenset(ignore_keys), 0)


def dumps(norm: Any) -> str:
    return json.dumps(norm, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def canonical(value: Any, ignore_keys: Iterable[str] = ()) -> str:
    """Stable string for ``value`` (see ``normalise``)."""
    return dumps(normalise(value, ignore_keys))


_PUNCT = re.compile(r"[^\w\s]+")


def loose(norm: Any) -> str:
    """Text used for the similarity measure: like ``dumps`` but with
    punctuation inside string values turned into spaces, so "paris, france"
    and "paris france?" compare as equal. Exact matching still uses ``dumps``."""

    def walk(v: Any) -> Any:
        if isinstance(v, str):
            return _WS.sub(" ", _PUNCT.sub(" ", v)).strip()
        if isinstance(v, dict):
            return {k: walk(x) for k, x in v.items()}
        if isinstance(v, list):
            return [walk(x) for x in v]
        return v

    return dumps(walk(norm))


def numbers(norm: Any) -> str:
    """Every number and boolean in a normalised value, with its path.

    Two calls whose numbers differ are never "near-identical": page 2 and
    page 3 of the same search are different calls, however long the rest of
    the arguments are.
    """
    out: list[tuple[str, Any]] = []

    def walk(v: Any, path: str) -> None:
        if isinstance(v, bool) or isinstance(v, (int, float)):
            out.append((path, v))
        elif isinstance(v, dict):
            for k in sorted(v):
                walk(v[k], f"{path}.{k}")
        elif isinstance(v, list):
            for i, item in enumerate(v):
                walk(item, f"{path}[{i}]")

    walk(norm, "")
    return json.dumps(out, separators=(",", ":"))


def fingerprint(tool: str, canonical_args: str) -> str:
    """Short hash of a tool name plus its canonical arguments."""
    h = hashlib.sha1()
    h.update(tool.encode("utf-8", "surrogatepass"))
    h.update(b"\x00")
    h.update(canonical_args.encode("utf-8", "surrogatepass"))
    return h.hexdigest()[:16]


def shingles(text: str, n: int = 3) -> frozenset[str]:
    """Character n-grams of ``text`` (first 4096 characters)."""
    text = text[:_SHINGLE_LIMIT]
    if len(text) <= n:
        return frozenset([text])
    return frozenset(text[i : i + n] for i in range(len(text) - n + 1))


def jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    """Jaccard similarity of two sets, 1.0 for two empty sets."""
    if not a and not b:
        return 1.0
    inter = len(a & b)
    return inter / (len(a) + len(b) - inter)


def similarity(a: str, b: str) -> float:
    """Trigram Jaccard similarity of two canonical strings, between 0 and 1."""
    if a == b:
        return 1.0
    return jaccard(shingles(a), shingles(b))


def preview(value: Any, limit: int = 80) -> str:
    """Short single-line rendering of a value for reports."""
    if isinstance(value, str):
        text = value
    else:
        try:
            text = json.dumps(value, ensure_ascii=False, default=str, sort_keys=True)
        except (TypeError, ValueError, RecursionError):
            text = repr(value)
    text = _WS.sub(" ", text).strip()
    if len(text) > limit:
        text = text[: limit - 3] + "..."
    return text
