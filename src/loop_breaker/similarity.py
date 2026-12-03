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
from typing import Any, Callable, Iterable

_WS = re.compile(r"\s+")
_ADDR = re.compile(r" at 0x[0-9a-fA-F]+")
_PUNCT = re.compile(r"[^\w\s]+")
_DIGITS = re.compile(r"\d+")
_WORD = re.compile(r"\w+")
_MAX_DEPTH = 20
_SHINGLE_LIMIT = 4096  # characters of the loose text used for trigram similarity
_LONG_STRING = 8192  # longer strings are cut to a head plus a hash of the whole
_PARSE_LIMIT = 1_000_000  # don't try to JSON-parse strings longer than this
_MASK_LIMIT = 262_144  # a longer answer is compared by its masked first and last 128 KB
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


def _letters(text: str | bytes) -> str:
    """A 20-letter hash of ``text`` (A-Z only, about 94 bits).

    Letters only, so nothing in ``mask_volatile`` or ``mask_digits`` (hex
    ids, digit runs, unix times) ever rewrites it: two long strings that
    differ anywhere keep different hashes after masking.
    """
    data = text if isinstance(text, bytes) else text.encode("utf-8", "surrogatepass")
    n = int.from_bytes(hashlib.sha1(data).digest(), "big")
    out = []
    for _ in range(20):
        n, r = divmod(n, 26)
        out.append(chr(65 + r))
    return "".join(out)


# The full-content hash of a long string, written so mask_digits can drop it
# (see _cap_result).
_FULL_HASH = re.compile(r"\bsha:[A-Z]{20}\b")


def _cap(s: str) -> str:
    if len(s) <= _LONG_STRING:
        return s
    return f"{s[:_SHINGLE_LIMIT]}...<{len(s)} chars sha:{_letters(s)}>"


def _cap_result(s: str, ids: set[str] | None = None) -> str:
    """Long strings in a tool's answer: two hashes of the whole text instead
    of a head, so a change anywhere in it is news.

    ``sha`` is taken after ``mask_volatile`` (a new duration or id at the end
    of a 14 KB test log is not news), ``nd`` after ``mask_digits`` as well,
    for the exact-repeat cap's "only numbers changed" check. ``mask_digits``
    drops the ``sha`` part, so only ``nd`` counts there.
    """
    if len(s) <= _LONG_STRING:
        return s
    if len(s) > _MASK_LIMIT:
        # Masking costs about half a millisecond per KB: past 256 KB, the
        # first and last 128 KB stand for the whole answer.
        half = _MASK_LIMIT // 2
        masked = mask_volatile(s[:half], ids) + "\n...\n" + mask_volatile(s[-half:], ids)
    else:
        masked = mask_volatile(s, ids)
    return f"<long text sha:{_letters(masked)} nd:{_letters(mask_digits(masked))}>"


def _key(k: Any) -> str:
    return k if isinstance(k, str) else f"{type(k).__name__}:{safe_repr(k)}"


def _normalise(value: Any, ignore_keys: frozenset[str], depth: int, cap: Callable[[str], str] = _cap) -> Any:
    if depth > _MAX_DEPTH:
        # Don't drop what's below: hash it, so deep differences still count.
        try:
            text = json.dumps(value, sort_keys=True, default=safe_repr)
        except (TypeError, ValueError, RecursionError):
            text = safe_repr(value)
        return f"<deep {_letters(text)}>"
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
                return _normalise(json.loads(stripped), ignore_keys, depth + 1, cap)
            except (ValueError, RecursionError):
                pass
        return cap(stripped)
    if isinstance(value, (bytes, bytearray)):
        return f"<bytes {len(value)} {_letters(bytes(value))}>"
    if isinstance(value, dict):
        return {
            _key(k): _normalise(v, ignore_keys, depth + 1, cap)
            for k, v in list(value.items())
            if _key(k) not in ignore_keys
        }
    if isinstance(value, (list, tuple)):
        return [_normalise(v, ignore_keys, depth + 1, cap) for v in value]
    if isinstance(value, (set, frozenset)):
        items = [_normalise(v, ignore_keys, depth + 1, cap) for v in value]
        return sorted(items, key=lambda x: json.dumps(x, sort_keys=True, default=str))
    # pydantic models, dataclasses
    dump = getattr(value, "model_dump", None)
    if callable(dump):
        try:
            return _normalise(dump(), ignore_keys, depth + 1, cap)
        except Exception:
            pass
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        try:
            return _normalise(dataclasses.asdict(value), ignore_keys, depth + 1, cap)
        except Exception:
            pass
    return cap(safe_repr(value))


def normalise(value: Any, ignore_keys: Iterable[str] = ()) -> Any:
    """Normalised, JSON-safe copy of ``value`` used for exact matching.

    JSON strings are parsed, dict keys become strings (non-string keys get a
    type prefix, so ``1`` and ``"1"`` stay apart), floats are rounded to 6
    places, strings are stripped (case and inner spacing are kept), very long
    strings become a head plus a hash, and keys in ``ignore_keys`` are dropped
    at every level.
    """
    return _normalise(value, frozenset(ignore_keys), 0)


def normalise_result(value: Any, ids: set[str] | None = None) -> Any:
    """``normalise`` for a tool's answer: a long string becomes two hashes of
    its whole text (see ``_cap_result``) rather than a head plus a hash, so
    an answer that changes past its first few KB is still a new answer.

    With ``ids``, the ids found while masking long strings are added to it
    (see ``mask_volatile``)."""
    if ids is None:
        return _normalise(value, frozenset(), 0, _cap_result)
    return _normalise(value, frozenset(), 0, lambda s: _cap_result(s, ids))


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


# Volatile tokens: parts of a result (or of a note's text) that change on
# every call without meaning anything new. Masked before results are used as
# evidence of progress, so "1 failed in 0.43s" and "1 failed in 0.45s" are the
# same answer. Plain numbers are NOT masked: a progress count going 5, 18, 33
# is real progress.
_DATETIME = re.compile(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?")
_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
_CLOCK = re.compile(r"\b\d{1,2}:\d{2}(?::\d{2}(?:\.\d+)?)?\b")  # 10:03, 10:03:07, 10:03:07.123
# durations: 0.43s, 12 ms, 3.2 sec, 1.5 seconds, 2 min
_DURATION = re.compile(r"\b\d+(?:\.\d+)?\s?(?:ms|s|sec|secs|seconds|min|mins|minutes)\b")
_UNIX = re.compile(r"\b1\d{9}(?:\d{3})?\b")  # unix timestamps (10 or 13 digits starting 1)

# Only what changes with the clock. The cycle rule masks these in arguments
# (a timestamped note in the cycle). Ids and plain dates are masked there
# only when one call of the round is the same every round (core.py): labelling
# then archiving each email, or a backfill per date, is a batch of different
# calls, not a cycle.
_TIMES = [
    (_DATETIME, "<time>"),
    (_CLOCK, "<time>"),
    (_DURATION, "<duration>"),
]

# In arguments a 10- or 13-digit number starting with 1 is only a unix time
# when the context says so: its key ("at", "ts", "created_at", "startTime")
# or the word just before it ("since=", "ts:", "until "). Otherwise it is
# kept: ISBN-10s, Amazon book ASINs and Date.now()-style ids look the same.
_TIME_WORDS = frozenset(
    "at ts time times timestamp timestamps epoch when since until before after "
    "date datetime start started end ended expires expiry expiration deadline "
    "created updated modified sent received scheduled due".split()
)
_CONTEXT = re.compile(r"([A-Za-z][A-Za-z0-9_.\-]*)\"?\s*[=:]?\s*\"?$")
_CAMEL = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])")


def _time_word(name: str) -> bool:
    parts = [w.lower() for chunk in re.split(r"[_.\-]+", name) for w in _CAMEL.findall(chunk)]
    return any(w in _TIME_WORDS for w in parts)


def _mask_unix_in_context(text: str) -> str:
    def repl(m: re.Match[str]) -> str:
        before = _CONTEXT.search(text, max(0, m.start() - 48), m.start())
        if before is not None and _time_word(before.group(1)):
            return "<time>"
        return m.group(0)

    return _UNIX.sub(repl, text)

_VOLATILE = [
    # ISO datetimes, optionally with fraction and zone, then plain dates
    (_DATETIME, "<time>"),
    (_DATE, "<time>"),
    (_CLOCK, "<time>"),
    # memory addresses in reprs: <Cart object at 0x7f3a2b1c4d50> (not 40-hex
    # wallet addresses or 64-hex hashes)
    (re.compile(r"\b0x[0-9a-fA-F]{6,16}\b"), "<addr>"),
    # random seeds printed by test runners: "Using --randomly-seed=1234"
    # (pytest-randomly), "seed: 1234", "random seed 1234"
    (re.compile(r"\b(seed)\b[\s=:]{1,3}\d+", re.IGNORECASE), r"\1=<seed>"),
    # UUIDs
    (re.compile(r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"), "<id>"),
    # message ids like <1eef@mail> or <abc.123@host>
    (re.compile(r"<[^<>\s@]+@[^<>\s]+>"), "<id>"),
    # prefixed ids: req_00000aa7, msg-8f3a2b, evt_k3j2h1, run_9921ab
    (re.compile(r"\b(?:req|request|msg|message|evt|event|trace|span|run|job|txn|ch|pi|in)[_-][0-9A-Za-z]{5,}\b"), "<id>"),
    # long hex runs (hashes, opaque ids)
    (re.compile(r"\b[0-9a-f]{12,}\b"), "<id>"),
    (_DURATION, "<duration>"),
    (_UNIX, "<time>"),
]
# The patterns above whose matches are ids or dates (an item a call can be
# about), as opposed to times of day, durations, addresses and seeds.
_ID_LIKE = frozenset({1, 5, 6, 7, 8, 10})
_MAX_ID_LEN = 128  # longer matches are not remembered as ids

# Wider id shapes, used only by the cycle rule (Breaker._fresh_ids) and only
# when a tool's answer made the id: an unlisted prefix with a digit in its
# tail (sbx_4kQ93nTz, sess-8Hn2kd91), and compact tokens of 16-64 letters and
# digits with both in them (r1800042377190366891, E2B-style sandbox ids,
# nanoids without - or _). Everywhere else they are kept: a batch over
# customers (cus_...) or a slug like release-20261101 stays as it is.
_WIDE_IDS = re.compile(
    r"\b[A-Za-z]{1,10}[_-](?=[A-Za-z]*\d)[A-Za-z0-9]{8,64}\b"
    r"|\b(?=[A-Za-z]*\d)(?=\d*[A-Za-z])[A-Za-z0-9]{16,64}\b"
)


def mask_volatile(text: str, ids: set[str] | None = None) -> str:
    """Replace timestamps, durations and ids in ``text`` with placeholders.

    With ``ids``, every id or date that is masked is added to it.
    """
    if ids is None:
        for pattern, repl in _VOLATILE:
            text = pattern.sub(repl, text)
        return text

    def keep(repl: str) -> Callable[[re.Match[str]], str]:
        def sub(m: re.Match[str]) -> str:
            if len(m.group(0)) <= _MAX_ID_LEN:
                ids.add(m.group(0))
            return repl

        return sub

    for i, (pattern, repl) in enumerate(_VOLATILE):
        text = pattern.sub(keep(repl) if i in _ID_LIKE else repl, text)
    return text


def mask_wide(text: str, wide: set[str]) -> str:
    """Mask the wider id shapes (after ``mask_volatile``), adding each one
    to ``wide``. Only the cycle rule uses this."""

    def sub(m: re.Match[str]) -> str:
        wide.add(m.group(0))
        return "<id>"

    return _WIDE_IDS.sub(sub, text)


def mask_times(text: str) -> str:
    """Replace datetimes, clock times, durations and unix timestamps in
    ``text`` with placeholders. Ids and plain dates are kept, and a 10- or
    13-digit number counts as a unix time only under a time-like key or
    after a time word (``{"at": 1764755000}``, ``since=1764755000``)."""
    for pattern, repl in _TIMES:
        text = pattern.sub(repl, text)
    return _mask_unix_in_context(text)


def mask_digits(text: str) -> str:
    """Replace every run of digits with ``#`` (after ``mask_volatile``).

    A long answer's full-content ``sha:`` hash is dropped too, so only its
    digit-blind ``nd:`` hash counts (see ``normalise_result``)."""
    return _DIGITS.sub("#", _FULL_HASH.sub("sha:", text))


_SHELL_SLEEP = re.compile(r"(?:^|[\s;&|(])(?:sleep\s+\d|Start-Sleep\b|timeout\s+/t\s+\d)|time\.sleep\(|asyncio\.sleep\(|setTimeout\(")


# Argument keys that hold something to run. Only these are checked for a
# sleep, so writing a file whose content calls time.sleep() is not a wait.
# Claude Code's Bash tool and SWE-agent's bash take "command"; Codex CLI's
# shell tool takes "command" as an argv list; code-execution tools take "code".
_COMMAND_KEYS = frozenset({"command", "cmd", "commands", "script", "code", "argv"})


def has_shell_sleep(norm: Any) -> bool:
    """True if a command in the arguments sleeps (``sleep 30 && gh run view``).

    Looks at the arguments when they are a plain string, and at values under
    command-like keys (``command``, ``cmd``, ``script``, ``code``...) at any depth.
    """

    def run(v: Any) -> bool:
        if isinstance(v, str):
            return bool(_SHELL_SLEEP.search(v))
        if isinstance(v, list):
            return any(run(x) for x in v)
        if isinstance(v, dict):
            return find(v)
        return False

    def find(v: Any) -> bool:
        if isinstance(v, dict):
            return any(run(x) if str(k).lower() in _COMMAND_KEYS else find(x) for k, x in v.items())
        if isinstance(v, list):
            return any(find(x) for x in v)
        return False

    return run(norm) if isinstance(norm, (str, list)) else find(norm)
