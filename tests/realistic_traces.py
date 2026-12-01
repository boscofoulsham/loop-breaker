"""Realistic tool-call traces: normal agent behaviour that must not trip, and
loops that must. Used by tests/test_realistic.py and by the table in the
README (run ``python tests/realistic_traces.py`` to regenerate it).

Each trace is a list of (tool, args, result) in call order. ``result`` None
means the result isn't known when the next call is made (parallel calls in
one model message).
"""

from __future__ import annotations

import base64
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from loop_breaker import Breaker, LoopDetected  # noqa: E402

Trace = list[tuple[str, Any, Any]]


def _cursor(n: int) -> str:
    return base64.b64encode(json.dumps({"after": f"item_{n * 50}", "v": 2}).encode()).decode()


NORMAL: dict[str, Trace] = {
    "poll a job until done (status changes)": [
        ("get_job_status", {"job_id": "job_123"}, {"status": s})
        for s in ["queued", "running", "running", "running", "done"]
    ],
    "poll a job: same answer 3 times, then done": [
        ("get_job_status", {"job_id": "job_77"}, {"status": s}) for s in ["running", "running", "running", "done"]
    ],
    "poll CI with a progress count": [
        ("get_checks", {"pr": 4812}, {"state": "in_progress", "completed": k, "total": 9}) for k in range(0, 9)
    ],
    "page through a URL (?page=N)": [
        ("http_get", {"url": f"https://api.example.com/v1/items?page={p}&per_page=100"}, f"100 items, page {p}")
        for p in range(1, 11)
    ],
    "page number sent as a string": [
        ("search", {"query": "open issues labelled bug in the payments service", "page": str(p)}, f"20 issues (page {p})")
        for p in range(1, 9)
    ],
    "cursor paging": [
        ("list_orders", {"status": "open", "cursor": _cursor(n)}, f"50 orders after {n * 50}") for n in range(8)
    ],
    "offset paging through a file": [
        ("read_file", {"path": "logs/app.log", "offset": o, "limit": 200}, f"lines {o}-{o + 200}") for o in range(0, 2000, 200)
    ],
    "SQL per country": [
        ("sql", {"query": f"SELECT id, name, email FROM customers WHERE country = '{c}' ORDER BY id LIMIT 100"}, f"{n} rows")
        for c, n in [("FR", 41), ("DE", 77), ("ES", 12), ("IT", 30), ("NL", 9)]
    ],
    "read sibling files": [
        ("read_file", {"file_path": f"/work/app/src/services/billing/{n}.py"}, f"# {n}")
        for n in ["invoice_service", "payment_service", "refund_service", "billing_service", "account_service"]
    ],
    "files that differ only in case": [
        ("read_file", {"path": p}, f"contents of {p}") for p in ["src/Config.py", "src/config.py", "src/CONFIG.py", "src/config.PY"]
    ],
    "search, then refine the query": [
        ("web_search", {"query": q}, r)
        for q, r in [
            ("python asyncio timeout", "10 results"),
            ("python asyncio wait_for timeout", "8 results"),
            ("python asyncio wait_for timeout example", "6 results"),
            ("asyncio.timeout context manager python 3.11", "5 results"),
            ("asyncio timeout vs wait_for", "7 results"),
        ]
    ],
    "retry a flaky request until it works": [
        ("http_get", {"url": "https://api.example.com/v1/report"}, r)
        for r in ["503 Service Unavailable", "503 Service Unavailable", "200 OK: report ready"]
    ],
    "edit, test, edit, test (tests change)": [
        step
        for i, out in enumerate(["3 failed", "2 failed", "1 failed", "all 24 passed"])
        for step in [
            ("edit_file", {"path": "src/cart.js", "old": f"line {i}", "new": f"fixed line {i}"}, "ok"),
            ("run_tests", {"command": "npm test"}, out),
        ]
    ],
    "git status between edits": [
        step
        for i in range(5)
        for step in [
            ("write_file", {"path": f"docs/part{i}.md", "content": f"part {i}"}, "written"),
            ("git_status", {}, f"{i + 1} files changed"),
        ]
    ],
}

LOOPS: dict[str, Trace] = {
    "same search, same empty result": [("search", {"query": "weather in Paris"}, "no results")] * 12,
    "rephrased search (case, punctuation), same result": [
        ("search", {"query": q}, "no results")
        for q in ["weather in Paris", "Weather in Paris?", "weather in paris", "weather in Paris!", "WEATHER IN PARIS"] * 2
    ],
    "edit/read cycle that never lands": [
        step
        for _ in range(8)
        for step in [
            ("read_file", {"path": "src/app.py"}, "def main():\n    pass\n"),
            ("edit_file", {"path": "src/app.py", "old": "pass", "new": "return 1"}, "error: old string not found"),
        ]
    ],
    "re-running the same failing test": [("bash", {"command": "pytest tests/test_cart.py"}, "1 failed: test_discount")] * 10,
    "six identical calls in one message": [("fetch", {"url": "https://example.com/a"}, None)] * 6,
    "poll that never changes": [("get_job_status", {"job_id": "job_9"}, {"status": "pending"})] * 30,
}


def run(trace: Trace, **limits: Any) -> int | None:
    """Return the 1-based index of the blocked call, or None if it never trips."""
    b = Breaker(**limits)
    for i, (tool, args, result) in enumerate(trace, 1):
        try:
            s = b.step(tool, args)
        except LoopDetected:
            return i
        if result is not None:
            b.record_result(result, s)
    return None


def table(thresholds=(3, 4, 5, 6), similarity: float = 0.85) -> str:
    rows = ["| loop_threshold | normal traces stopped (false positives) | loops caught | avg calls before a loop is stopped |", "|---|---|---|---|"]
    for t in thresholds:
        fp = [name for name, tr in NORMAL.items() if run(tr, loop_threshold=t, similarity=similarity)]
        caught = [run(tr, loop_threshold=t, similarity=similarity) for tr in LOOPS.values()]
        hits = [c for c in caught if c]
        avg = sum(c - 1 for c in hits) / len(hits) if hits else float("nan")
        rows.append(f"| {t}{' (default)' if t == 5 else ''} | {len(fp)} of {len(NORMAL)} | {len(hits)} of {len(LOOPS)} | {avg:.1f} |")
    return "\n".join(rows)


if __name__ == "__main__":
    print(table())
    print()
    for name, tr in {**NORMAL, **LOOPS}.items():
        print(f"{name}: {run(tr)}")
