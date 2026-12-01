"""Argument normalisation, fingerprints and a cheap similarity measure.

No ML, no dependencies. Two calls to the same tool are "near-identical" when
all three hold:

1. every number in their arguments is the same, including digit runs inside
   strings (``page=2`` in a URL, ``"page": "2"``, ``id-123``);
2. the character-trigram Jaccard similarity of their loosened arguments is at
   least the breaker's ``similarity`` (prose is case-folded and punctuation is
   dropped; identifiers such as paths and ids keep their case);
3. no word was swapped for a different word. Words may be added, dropped,
   truncated or have a one-letter typo (``figures``/``figure``,
   ``corporation``/``corp``), but ``'FR'`` -> ``'DE'`` or ``lyon`` -> ``nice``
   makes the calls different.

Exact repeats are found by hashing the normalised arguments.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import re
from collections import Counter
from typing import Any, Iterable

_WS = re.compile(r"\s+")
_ADDR = re.compile(r" at 0x[0-9a-fA-F]+")
_PUNCT = re.compile(r"[^\w\s]+")
_DIGITS = re.compile(r"\d+")
_WORD = re.compile(r"\w+")
_MAX_DEPTH = 20
_SHINGLE_LIMIT = 4096  # characters of the loose text used for trigram similarity
_LONG_STRING = 8192  # longer strings are cut to a head plus a hash of the whole
_PARSE_LIMIT = 1_000_000  # don't try to JSON-parse strings longer than this
_MAX_WORD_DIFF = 40


def safe_repr(value: Any) -> str:
    """``repr`` that never raises and drops memory addresses."""
    try:
        text = repr(value)
    except Exception:
        return f"<{type(value).__name__}>"
    return _ADDR.sub("", text)


def _sha(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8", "surrogatepass")).hexdigest()[:16]


def _cap(s: str) -> str:
    if len(s) <= _LONG_STRING:
        return s
    return f"{s[:_SHINGLE_LIMIT]}...<{len(s)} chars {_sha(s)}>"


def _key(k: Any) -> str:
    return k if isinstance(k, str) else f"{type(k).__name__}:{safe_repr(k)}"


def _normalise(value: Any, ignore_keys: frozenset[str], depth: int) -> Any:
    if depth > _MAX_DEPTH:
        # Don't drop what's below: hash it, so deep differences still count.
        try:
            text = json.dumps(value, sort_keys=True, default=safe_repr)
        except (TypeError, ValueError, RecursionError):
            text = safe_repr(value)
        return f"<deep {_sha(text)}>"
    if value is None or isinstance(value, bool) or isinstance(value, int):
        return value
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return repr(value)
        return round(value, 6)
    if isinstance(value, str):
        stripped = value.strip()
        # Tool arguments often arrive as a JSON string (OpenAI-style tool calls).
        if (
            len(stripped) <= _PARSE_LIMIT
            and stripped[:1] in ("{", "[")
            and stripped[-1:] in ("}", "]")
        ):
            try:
                return _normalise(json.loads(stripped), ignore_keys, depth + 1)
            except (ValueError, RecursionError):
                pass
        return _cap(stripped)
    if isinstance(value, (bytes, bytearray)):
        return f"<bytes {len(value)} {hashlib.sha1(bytes(value)).hexdigest()[:12]}>"
    if isinstance(value, dict):
        return {
            _key(k): _normalise(v, ignore_keys, depth + 1)
            for k, v in list(value.items())
            if _key(k) not in ignore_keys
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
        except Exception:
            pass
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        try:
            return _normalise(dataclasses.asdict(value), ignore_keys, depth + 1)
        except Exception:
            pass
    return _cap(safe_repr(value))


def normalise(value: Any, ignore_keys: Iterable[str] = ()) -> Any:
    """Normalised, JSON-safe copy of ``value`` used for exact matching.

    JSON strings are parsed, dict keys become strings (non-string keys get a
    type prefix, so ``1`` and ``"1"`` stay apart), floats are rounded to 6
    places, strings are stripped (case and inner spacing are kept), very long
    strings become a head plus a hash, and keys in ``ignore_keys`` are dropped
    at every level.
    """
    return _normalise(value, frozenset(ignore_keys), 0)


def dumps(norm: Any) -> str:
    return json.dumps(norm, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def canonical(value: Any, ignore_keys: Iterable[str] = ()) -> str:
    """Stable string for ``value`` (see ``normalise``)."""
    return dumps(normalise(value, ignore_keys))


def _loosen(s: str) -> str:
    # Prose (anything with a space in it) is compared case- and punctuation-
    # blind. Single tokens such as paths, URLs and ids keep their exact form:
    # src/Config.py and src/config.py are different files.
    if not _WS.search(s):
        return s
    return _WS.sub(" ", _PUNCT.sub(" ", s.casefold())).strip()


def loose(norm: Any) -> str:
    """Text used for the similarity measure (see the module docstring)."""

    def walk(v: Any) -> Any:
        if isinstance(v, str):
            return _loosen(v)
        if isinstance(v, dict):
            return {k: walk(x) for k, x in v.items()}
        if isinstance(v, list):
            return [walk(x) for x in v]
        return v

    return dumps(walk(norm))


def numbers(norm: Any) -> str:
    """Every number, boolean and digit run in a normalised value, with its path.

    Two calls whose numbers differ are never near-identical: page 2 and page 3
    are different calls whether the page is a JSON number, a string or part of
    a URL.
    """
    out: list[tuple[str, Any]] = []

    def walk(v: Any, path: str) -> None:
        if isinstance(v, bool) or isinstance(v, (int, float)):
            out.append((path, v))
        elif isinstance(v, str):
            for i, run in enumerate(_DIGITS.findall(v)):
                out.append((f"{path}#{i}", run.lstrip("0") or "0"))
        elif isinstance(v, dict):
            for k in sorted(v):
                walk(v[k], f"{path}.{k}")
        elif isinstance(v, list):
            for i, item in enumerate(v):
                walk(item, f"{path}[{i}]")

    walk(norm, "")
    return json.dumps(out, separators=(",", ":"))


def words(loose_text: str) -> Counter[str]:
    """Word tokens of the loose text, without pure numbers."""
    return Counter(w for w in _WORD.findall(loose_text[:_SHINGLE_LIMIT]) if not w.isdigit())


def _one_edit(a: str, b: str) -> bool:
    if abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b)) <= 1
    if len(a) > len(b):
        a, b = b, a
    i = 0
    while i < len(a) and a[i] == b[i]:
        i += 1
    return a[i:] == b[i + 1 :]


def close_words(a: str, b: str) -> bool:
    """Same word in another form: a prefix of the other, or a one-letter typo."""
    if a.startswith(b) or b.startswith(a):
        return True
    return min(len(a), len(b)) >= 4 and _one_edit(a, b)


def no_word_swapped(a: Counter[str], b: Counter[str]) -> bool:
    """True unless some word in ``a`` was replaced by an unrelated word in ``b``."""
    only_a = list((a - b).elements())
    only_b = list((b - a).elements())
    if not only_a or not only_b:
        return True  # words only added or only dropped
    if len(only_a) + len(only_b) > _MAX_WORD_DIFF:
        return False
    left = list(only_b)
    unmatched_a = 0
    for w in only_a:
        for j, x in enumerate(left):
            if close_words(w, x):
                del left[j]
                break
        else:
            unmatched_a += 1
    # a swap leaves unpaired words on both sides
    return unmatched_a == 0 or not left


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
    """Trigram Jaccard similarity of two strings, between 0 and 1."""
    if a == b:
        return 1.0
    return jaccard(shingles(a), shingles(b))


def fingerprint(tool: str, canonical_args: str) -> str:
    """Short hash of a tool name plus its canonical arguments."""
    h = hashlib.sha1()
    h.update(tool.encode("utf-8", "surrogatepass"))
    h.update(b"\x00")
    h.update(canonical_args.encode("utf-8", "surrogatepass"))
    return h.hexdigest()[:16]


def preview(value: Any, limit: int = 80) -> str:
    """Short single-line rendering of a value for reports. Never raises."""
    if isinstance(value, str):
        text = value[: limit * 4]
    else:
        try:
            text = json.dumps(value, ensure_ascii=False, default=safe_repr, sort_keys=True)
        except (TypeError, ValueError, RecursionError):
            text = safe_repr(value)
        text = text[: limit * 4]
    text = _WS.sub(" ", text).strip()
    if len(text) > limit:
        text = text[: limit - 3] + "..."
    return text
