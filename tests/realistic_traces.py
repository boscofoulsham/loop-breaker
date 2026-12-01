"""Realistic tool-call traces: normal agent behaviour that must not trip, and
loops that must. Used by tests/test_realistic.py and by the table in the
README (run ``python tests/realistic_traces.py`` to regenerate it).

NORMAL / LOOPS were written by the builder. REVIEW_NORMAL / REVIEW_LOOPS
(N1-N10, L1-L5) were written by an independent reviewer who hadn't seen the
detection rules' tuning; the default is chosen on both sets together.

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


# --- written by the independent reviewer (round 2) ---

REVIEW_NORMAL: dict[str, Trace] = {
    "N1 search refines its query": [
        ("web_search", {"query": q}, r)
        for q, r in [
            ("stripe webhook signature", "10 results: Stripe docs ..."),
            ("stripe webhook signature verification failed", "8 results: StackOverflow ..."),
            ("stripe webhook signature verification failed express", "6 results: express.raw ..."),
            ("stripe webhook signature verification failed express raw body", "4 results: bodyParser ..."),
            ("stripe webhook signature verification failed express raw body nextjs", "3 results: route handler ..."),
        ]
    ],
    "N2 parallel fan-out of related searches": [
        ("web_search", {"query": q}, None)
        for q in [
            "OpenAI agents SDK max_turns",
            "OpenAI agents SDK max_turns default",
            "OpenAI agents SDK max_turns error",
            "OpenAI agents SDK max_turns exceeded",
            "OpenAI agents SDK max_turns override",
        ]
    ],
    "N3 read several sibling files in turn": [
        ("read_file", {"path": p}, f"<contents of {p}>")
        for p in [
            "src/models/user.py",
            "src/models/users.py",
            "src/models/user_service.py",
            "src/models/user_schema.py",
            "src/models/user_settings.py",
            "src/models/user_session.py",
        ]
    ],
    "N4 retry a flaky API with exponential backoff (429 x4, then 200)": [
        s
        for i, r in enumerate(["429 Too Many Requests"] * 4 + ["200 OK: 312 records"])
        for s in ([("sleep", {"seconds": 2**i}, f"slept {2 ** i}s")] if i else [])
        + [("http_get", {"url": "https://api.example.com/v2/export"}, r)]
    ],
    "N5 poll CI with a wait tool: in_progress x6, then completed": [
        s
        for st in ["in_progress"] * 6 + ["completed: success"]
        for s in [
            ("wait", {"seconds": 30}, "waited 30s"),
            ("get_workflow_run", {"repo": "acme/api", "run": "deploy.yml"}, {"status": st}),
        ]
    ],
    "N6 poll an export: same answer 4 times, then ready": [
        ("get_export_status", {"export_id": "exp_abc"}, {"status": s}) for s in ["processing"] * 4 + ["ready"]
    ],
    "N7 batch of near-identical calls with different ids": [
        ("get_customer", {"customer_id": c, "expand": ["subscriptions", "invoices"]}, None)
        for c in ["cus_QbRtLmPx", "cus_ZpWnKcTe", "cus_HdVuYsJa", "cus_MfGoXiBr", "cus_TlCeNqUw", "cus_AyDkSvOh"]
    ],
    "N8 test-fix-test, test output changes each run": [
        s
        for i, out in enumerate(
            ["FAILED test_tax (3 failed)", "FAILED test_tax_rounding (2 failed)", "FAILED test_currency (1 failed)", "24 passed"]
        )
        for s in [
            ("edit_file", {"path": "billing/tax.py", "old": f"v{i}", "new": f"v{i + 1}"}, "edited"),
            ("bash", {"command": "pytest -q tests/billing"}, out),
        ]
    ],
    "N9 test-fix-test, same failure while different fixes are tried": [
        s
        for fix, out in [
            ("round(x, 2)", "1 failed: test_tax_rounding"),
            ("Decimal(x).quantize(Decimal('0.01'))", "1 failed: test_tax_rounding"),
            ("math.floor(x * 100) / 100", "1 failed: test_tax_rounding"),
            ("int(x * 100 + 0.5) / 100", "1 failed: test_tax_rounding"),
            ("Decimal(str(x)).quantize(Decimal('0.01'), ROUND_HALF_UP)", "24 passed"),
        ]
        for s in [
            ("edit_file", {"path": "billing/tax.py", "new": f"return {fix}"}, "edited"),
            ("bash", {"command": "pytest -q tests/billing"}, out),
        ]
    ],
    "N10 browser agent clicks Next through 6 result pages": [
        s
        for p in range(1, 7)
        for s in [
            ("extract_page_content", {"goal": "list product names and prices"}, f"page {p}: 20 products ..."),
            ("click_element", {"selector": "a[aria-label='Next page']"}, "clicked"),
        ]
    ],
}

REVIEW_LOOPS: dict[str, Trace] = {
    "L1 re-reading the same file between other calls": [
        s
        for _ in range(10)
        for s in [
            ("read_file", {"path": "config/settings.yaml"}, "db: {host: localhost}"),
            ("grep", {"pattern": "DATABASE_URL", "path": "src"}, "no matches"),
        ]
    ],
    "L2 search that only adds filler words, always empty": [
        ("search_docs", {"query": q}, "[]")
        for q in [
            "langgraph postgres checkpointer setup",
            "langgraph postgres checkpointer setup guide",
            "how to langgraph postgres checkpointer setup",
            "langgraph postgres checkpointer setup tutorial",
            "langgraph postgres checkpointer setup please",
            "langgraph postgres checkpointer setup docs",
            "langgraph postgres checkpointer setup",
        ]
        * 2
    ],
    "L3 same failing call, error carries a fresh request id": [
        (
            "create_charge",
            {"amount": 5000, "currency": "usd", "customer": "cus_QbRtLmPx"},
            {"error": "card_declined", "request_id": f"req_{i:08x}a7"},
        )
        for i in range(20)
    ],
    "L4 duplicate side effect: the same email sent again and again": [
        (
            "send_email",
            {"to": "ops@example.com", "subject": "Deploy finished", "body": "Deploy of api finished."},
            f"sent, message id <{i * 7919:x}@mail>",
        )
        for i in range(20)
    ],
    "L5 edit flip-flop with the same failing test": [
        s
        for i in range(8)
        for s in [
            ("edit_file", {"path": "app.py", "old": "a" if i % 2 else "b", "new": "b" if i % 2 else "a"}, "edited"),
            ("bash", {"command": "pytest -q"}, "1 failed: test_app"),
        ]
    ],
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


def table(thresholds=(4, 5, 6, 7, 8)) -> str:
    normal = {**NORMAL, **REVIEW_NORMAL}
    loops = {**LOOPS, **REVIEW_LOOPS}
    rows = [
        "| loop_threshold | false positives: builder's 14 | reviewer's 10 | all 24 | loops caught (of 11) | avg calls run before a caught loop is stopped |",
        "|---|---|---|---|---|---|",
    ]
    for t in thresholds:
        fp_b = sum(1 for tr in NORMAL.values() if run(tr, loop_threshold=t))
        fp_r = sum(1 for tr in REVIEW_NORMAL.values() if run(tr, loop_threshold=t))
        hits = [c for c in (run(tr, loop_threshold=t) for tr in loops.values()) if c]
        avg = sum(c - 1 for c in hits) / len(hits) if hits else float("nan")
        rows.append(
            f"| {t}{' (default)' if t == 6 else ''} | {fp_b} | {fp_r} | {fp_b + fp_r} | {len(hits)} | {avg:.1f} |"
        )
    return "\n".join(rows)


if __name__ == "__main__":
    print(table())
    print()
    for name, tr in {**NORMAL, **REVIEW_NORMAL, **LOOPS, **REVIEW_LOOPS}.items():
        print(f"{name}: {run(tr)}")
