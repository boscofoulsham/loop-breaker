"""Realistic tool-call traces: normal agent behaviour that must not trip, and
loops that must. Used by tests/test_realistic.py and by the table in the
README (run ``python tests/realistic_traces.py`` to regenerate it).

NORMAL / LOOPS were written by the builder. REVIEW_NORMAL / REVIEW_LOOPS
(N1-N10, L1-L5) were written by an independent reviewer who hadn't seen the
detection rules' tuning; the default is chosen on both sets together.
REVIEW3_* and REVIEW4_* come from later independent reviews, BUILDER3_* from
the builder after the round-3 redesign.

Each trace is a list of (tool, args, result) in call order. ``result`` None
means the result isn't known when the next call is made (parallel calls in
one model message).
"""

from __future__ import annotations

import base64
import json
import random
import sys
import uuid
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


# --- written by the independent reviewer (round 3) ---

def pytest_out(failed: int, passed: int, secs: float) -> str:
    # pytest always ends with a duration, so its output changes on every run
    head = f"{failed} failed, {passed} passed" if failed else f"{passed} passed"
    return f"FAILED tests/test_parser.py::test_edge - AssertionError\n==== {head} in {secs:.2f}s ===="


JOBS = ["Data Eng", "SRE", "PM", "ML Eng", "Designer", "Analyst", "QA", "DevRel", "CTO", "Sales", "Support"]
SEARCHES = [
    "EU AI Act general purpose model obligations", "EU AI Act GPAI code of practice", "EU AI Act 2024 timeline",
    "EU AI Act 2025 timeline", "EU AI Act 2026 timeline", "EU AI Act fines turnover", "EU AI Act high-risk annex III",
    "EU AI Act transparency article 50", "UK AI regulation white paper", "UK AI bill 2025", "US AI executive order 2023",
    "US AI executive order 2025", "California SB 1047 veto", "California SB 53", "Colorado AI Act delay",
    "China generative AI measures", "Japan AI promotion act", "Korea AI basic act", "Canada AIDA status",
    "Brazil AI bill PL 2338", "OECD AI principles update", "G7 Hiroshima process code", "ISO 42001 certification",
    "NIST AI RMF generative profile",
]

REVIEW3_NORMAL: dict[str, Trace] = {
    # SWE-agent: run reproduce.py after every edit; the traceback moves as the bug is narrowed down.
    "N11 SWE-agent: edit, then `python reproduce.py`, 11 rounds": [
        s
        for i in range(11)
        for s in [
            (
                "str_replace_editor",
                {"command": "str_replace", "path": "/repo/src/parser.py", "old_str": f"tok{i}", "new_str": f"tok{i + 1}"},
                f"The file /repo/src/parser.py has been edited (line {40 + i})",
            ),
            ("bash", {"command": "python reproduce.py"}, f"IndexError at parser.py:{40 + i}" if i < 10 else "OK: parsed 3 records"),
        ]
    ],
    # Claude Code: Read, Edit, pytest; one failure fixed per round.
    "N12 Claude Code: Read/Edit/pytest, fixing failures one by one": [
        s
        for i in range(8)
        for s in [
            ("Read", {"file_path": f"/work/app/src/mod{i}.py"}, f"<mod{i} source>"),
            ("Edit", {"file_path": f"/work/app/src/mod{i}.py", "old_string": "return None", "new_string": f"return value_{i}"}, "The file has been updated."),
            ("Bash", {"command": "pytest -q", "description": "Run tests"}, pytest_out(7 - i, 30 + i, 1.1 + i * 0.07)),
        ]
    ],
    # Computer use: an action, then a screenshot to see what happened; every screenshot differs.
    "N13 computer use: act, then screenshot, 12 times": [
        s
        for i in range(12)
        for s in [
            ("computer", {"action": "left_click", "coordinate": [200 + 37 * i, 310 + 11 * i]}, "clicked"),
            ("computer", {"action": "screenshot"}, f"<png {i:04d} {'abcdefghijkl'[i]}...>"),
        ]
    ],
    # Data pipeline: profile tables, submit a query, poll it while progress climbs.
    "N14 data pipeline: profile 6 tables, then poll a query with progress": (
        [
            s
            for t in ["orders", "customers", "line_items", "payments", "refunds", "shipments"]
            for s in [
                ("describe_table", {"table": f"analytics.{t}"}, f"{t}: 12 columns"),
                ("run_sql", {"sql": f"SELECT COUNT(*) FROM analytics.{t}"}, f"{len(t) * 1000} rows"),
            ]
        ]
        + [("submit_query", {"sql": "SELECT * FROM analytics.orders JOIN analytics.payments USING (order_id)"}, {"query_id": "q_81"})]
        + [("get_query_status", {"query_id": "q_81"}, {"state": "RUNNING", "progress": p}) for p in (5, 18, 33, 52, 71, 90)]
        + [("get_query_status", {"query_id": "q_81"}, {"state": "DONE", "progress": 100})]
    ),
    # Long research run: 24 searches (some differ only by a year) and 12 page fetches.
    "N15 research run: 24 searches + 12 fetches": [
        s
        for i, q in enumerate(SEARCHES)
        for s in [
            ("web_search", {"query": q, "num_results": 10}, f"10 results for {q!r}: ..."),
            *([("fetch_url", {"url": f"https://example.org/source/{i}"}, f"<article {i} text ...>")] if i % 2 == 0 else []),
        ]
    ],
    # Polling CI from a shell without a wait tool (Claude Code has none; the sleep is in the command).
    "N16 poll CI from the shell: `sleep 30 && gh run view`, in_progress x6, then success": [
        (
            "Bash",
            {"command": "sleep 30 && gh run view 9921 --json status,conclusion", "description": "Check CI"},
            '{"conclusion":"","status":"in_progress"}' if k < 6 else '{"conclusion":"success","status":"completed"}',
        )
        for k in range(7)
    ],
    # A long job whose status includes elapsed time (what README Limits advises), polled 14 times.
    "N17 poll a fine-tuning job whose status includes elapsed time, 14 polls": [
        ("get_job", {"job_id": "ft-abc123"}, {"status": "running" if k < 13 else "succeeded", "elapsed_s": 6 * k}) for k in range(14)
    ],
    # Data pipeline reading a queue through a stateful, argument-less tool.
    "N18 data pipeline: fetch_next_batch() 12 times, every batch different": [
        ("fetch_next_batch", {}, [{"id": f"evt_{k}_{j}", "type": ["click", "view", "buy"][(k + j) % 3]} for j in range(3)])
        for k in range(12)
    ],
    # browser-use style scraping: extract the page, click the Next button (same index), 11 pages.
    "N19 browser agent scrapes 11 result pages": [
        s
        for p in range(1, 12)
        for s in [
            ("extract_content", {"goal": "list job titles and companies"}, f"page {p}: 25 jobs, first: {JOBS[p - 1]} at ..."),
            ("click_element_by_index", {"index": 42}, "Clicked button with index 42: Next"),
        ]
    ],
    # Support agent working through 6 customers.
    "N20 support agent: customer, orders, email for 6 customers": [
        s
        for c in ["cus_Aa", "cus_Bb", "cus_Cc", "cus_Dd", "cus_Ee", "cus_Ff"]
        for s in [
            ("lookup_customer", {"email": f"{c[4:].lower()}@example.com"}, {"id": c}),
            ("list_orders", {"customer_id": c, "status": "delivered"}, f"3 orders for {c}"),
            ("send_email", {"to": f"{c[4:].lower()}@example.com", "template": "refund_update"}, f"sent <{c}@mail>"),
        ]
    ],
}


def _l7(rounds=15):
    return [
        s
        for i in range(rounds)
        for s in [
            ("Read", {"file_path": "/work/app/src/cart.py"}, "def total(items):\n    return sum(i.price for i in items)\n"),
            (
                "Edit",
                {"file_path": "/work/app/src/cart.py", "old_string": "return sum(i.price)", "new_string": "return sum(i.price * i.qty)"},
                "<tool_use_error>String to replace not found in file.</tool_use_error>",
            ),
            ("Bash", {"command": "pytest -q tests/test_cart.py", "description": "Run cart tests"}, pytest_out(1, 11, 0.41 + 0.013 * i)),
        ]
    ]


def _l9(rounds=8):
    qs = ["redis connection refused docker", "Redis connection refused Docker", "redis connection refused docker?"]
    return [("search", {"query": q}, {"results": [], "request_id": f"req_{i:06d}"}) for i, q in enumerate(qs * rounds)]


REVIEW3_LOOPS: dict[str, Trace] = {
    "L6 alternates two calls with the same answers": [
        s
        for _ in range(12)
        for s in [
            ("read_file", {"path": "deploy/values.yaml"}, "image: api:1.4.2\nreplicas: 2"),
            ("grep", {"pattern": "REDIS_URL", "path": "deploy"}, "no matches"),
        ]
    ],
    "L7 Read/Edit/pytest cycle that never lands; pytest prints a new duration": _l7(),
    "L8 alternates two calls, both results timestamped": [
        s
        for i in range(12)
        for s in [
            ("get_logs", {"service": "api", "lines": 20}, f"[2026-12-01T10:{i:02d}:07Z] ERROR redis: connection refused"),
            ("restart_service", {"service": "api"}, f"api restarted at 2026-12-01T10:{i:02d}:31Z"),
        ]
    ],
    "L9 rephrased search (case/punctuation); results carry a request id": _l9(),
    "L10 timestamped note each turn, then the same failing fetch and parse": [
        s
        for i in range(15)
        for s in [
            ("write_note", {"text": f"[10:{i:02d}] retrying export download"}, "saved"),
            ("http_get", {"url": "https://api.example.com/v1/export/latest"}, "403 Forbidden"),
            ("parse_csv", {"path": "/tmp/export.csv"}, "error: file is empty"),
        ]
    ],
}

# --- written by the independent reviewer (round 4), copied verbatim from
# tests/review/test_round4.py (tests/test_realistic.py checks the copy) ---
# Per-item batches keyed by ids and dates, a scrolling browser agent, a game
# agent, cycles hidden by object addresses and random seeds, a loop that
# comes back after a real fix, a 5-call round.

def _pytest_out(failed, passed, secs, head=""):
    body = f"{failed} failed, {passed} passed" if failed else f"{passed} passed"
    return f"{head}FAILED tests/test_cart.py::test_total - AssertionError\n==== {body} in {secs:.2f}s ===="


_rng = random.Random(4)
GMAIL_IDS = ["%016x" % _rng.getrandbits(64) for _ in range(12)]
TICKETS = [str(uuid.UUID(int=_rng.getrandbits(128))) for _ in range(10)]
ADDRS = ["0x7f%010x" % _rng.getrandbits(40) for _ in range(40)]
SEEDS = [_rng.randint(2_000_000_000, 4_000_000_000) for _ in range(40)]
FEED = ["post by @ana: launch day", "post by @raj: hiring", "post by @mei: benchmarks", "post by @tom: release notes"]


def _cart_cycle4(out, rounds=15):
    return [
        s
        for i in range(rounds)
        for s in [
            ("Read", {"file_path": "/work/app/src/cart.py"}, "def total(items):\n    return sum(i.price for i in items)\n"),
            (
                "Edit",
                {"file_path": "/work/app/src/cart.py", "old_string": "return sum(i.price)", "new_string": "return sum(i.price * i.qty)"},
                "<tool_use_error>String to replace not found in file.</tool_use_error>",
            ),
            ("Bash", {"command": "pytest -q tests/test_cart.py", "description": "Run cart tests"}, out(i)),
        ]
    ]


N21 = "N21 inbox cleanup: label + archive 12 newsletters (Gmail message ids)"
N22 = "N22 helpdesk triage: assign + tag 10 tickets keyed by UUID"
N23 = "N23 backfill 14 daily partitions: run, then check"
N25 = "N25 browser agent scrolls a long feed 8 times (scroll answers the same; the page goes to the model), then extracts"
N26 = "N26 game agent walks north 12 squares; only the position changes"

REVIEW4_NORMAL: dict[str, Trace] = {
    N21: [
        s
        for g in GMAIL_IDS
        for s in [
            ("gmail_add_label", {"message_id": g, "label": "Newsletters"}, {"ok": True}),
            ("gmail_archive", {"message_id": g}, {"ok": True}),
        ]
    ],
    N22: [
        s
        for t in TICKETS
        for s in [
            ("assign_ticket", {"ticket_id": t, "team": "billing"}, "assigned"),
            ("add_tag", {"ticket_id": t, "tag": "refund-request"}, "tagged"),
        ]
    ],
    N23: [
        s
        for d in range(1, 15)
        for s in [
            ("run_backfill", {"table": "events", "date": f"2026-11-{d:02d}"}, "backfill finished"),
            ("check_partition", {"table": "events", "date": f"2026-11-{d:02d}"}, "partition OK"),
        ]
    ],
    "N24 Claude Code: TodoWrite, Read, Edit, pytest; one failure fixed per round": [
        s
        for i in range(8)
        for s in [
            (
                "TodoWrite",
                {"todos": [{"content": f"fix test {j}", "status": "completed" if j < i else "pending"} for j in range(8)]},
                "Todos have been modified successfully.",
            ),
            ("Read", {"file_path": f"/work/app/src/mod{i}.py"}, f"<mod{i} source>"),
            ("Edit", {"file_path": f"/work/app/src/mod{i}.py", "old_string": "return None", "new_string": f"return value_{i}"}, "The file has been updated."),
            ("Bash", {"command": "pytest -q", "description": "Run tests"}, _pytest_out(7 - i, 30 + i, 1.2 + 0.05 * i)),
        ]
    ],
    N25: (
        [("scroll_down", {"amount": 1}, "Scrolled down the page by one page") for _ in range(8)]
        + [("extract_content", {"goal": "list the posts"}, "\n".join(FEED * 8))]
    ),
    N26: [("move", {"direction": "north"}, {"position": [3, 4 + k], "hp": 20}) for k in range(12)],
    "N27 support agent: look up 5 orders, refund 2": (
        [("lookup_order", {"order_id": f"A-10{k:02d}"}, {"status": "delivered" if k % 2 else "late", "total": 20 + k}) for k in range(5)]
        + [("refund_order", {"order_id": "A-1000", "amount": 20}, "refunded"), ("refund_order", {"order_id": "A-1002", "amount": 22}, "refunded")]
    ),
    "N28 SWE-agent scrolls through a 600-line file": (
        [("open", {"path": "/repo/src/parser.py"}, "[File: /repo/src/parser.py (600 lines total)]\n1: import re\n...")]
        + [
            ("scroll_down", {}, f"[File: /repo/src/parser.py (600 lines total)]\n({100 * k} more lines above)\n{100 * k + 1}: def rule_{k}(tok):\n...")
            for k in range(1, 6)
        ]
    ),
    "N29 watch an error counter: `sleep 60 && curl metrics`, 12 times, count rising": [
        ("Bash", {"command": "sleep 60 && curl -s localhost:9090/metrics | grep http_errors_total"}, f'http_errors_total{{code="500"}} {17 + 3 * k}')
        for k in range(12)
    ],
    "N30 SQL agent: 3 queries, a timeout retried once, then success": [
        ("run_sql", {"sql": "SELECT COUNT(*) FROM orders"}, "1204"),
        ("run_sql", {"sql": "SELECT status, COUNT(*) FROM orders GROUP BY status"}, "delivered 1100, late 104"),
        ("run_sql", {"sql": "SELECT * FROM orders o JOIN payments p USING (order_id) WHERE o.status = 'late'"}, "error: statement timeout"),
        ("run_sql", {"sql": "SELECT * FROM orders o JOIN payments p USING (order_id) WHERE o.status = 'late'"}, "104 rows"),
        ("run_sql", {"sql": "SELECT AVG(p.amount) FROM payments p"}, "41.07"),
    ],
}

L11 = "L11 Read/Edit/pytest cycle; the failure shows an object address (0x...)"
L12 = "L12 Read/Edit/pytest cycle; pytest-randomly prints a new seed each run"
L13 = "L13 same failing test run 8 times, a real fix, then stuck again for 40 runs"
L14 = "L14 browser agent clicks Submit, the form shows the same error"

REVIEW4_LOOPS: dict[str, Trace] = {
    L11: _cart_cycle4(lambda i: _pytest_out(1, 11, 0.4 + 0.01 * i).replace("AssertionError", f"assert <app.cart.Cart object at {ADDRS[i]}> == 30")),
    L12: _cart_cycle4(lambda i: _pytest_out(1, 11, 0.4 + 0.01 * i, head=f"Using --randomly-seed={SEEDS[i]}\n")),
    L13: (
        [("Bash", {"command": "npm test -- cart"}, "FAIL cart total: expected 30, got 20")] * 8
        + [("Edit", {"file_path": "src/cart.js", "old_string": "a", "new_string": f"b{i}"}, "The file has been updated.") for i in range(3)]
        + [("Bash", {"command": "npm test -- cart"}, "FAIL cart discount: expected 5, got 0")] * 40
    ),
    L14: [
        s
        for _ in range(8)
        for s in [
            ("click_element_by_index", {"index": 17}, "Clicked button with index 17: Submit"),
            ("extract_content", {"goal": "what does the form say"}, "Error: Phone number is required"),
        ]
    ],
    "L15 five-call round that never lands (TodoWrite, Read, Grep, Edit fails, test fails)": [
        s
        for _ in range(15)
        for s in [
            ("TodoWrite", {"todos": [{"content": "fix cart total", "status": "in_progress"}]}, "Todos have been modified successfully."),
            ("Read", {"file_path": "/work/app/src/cart.py"}, "<cart.py>"),
            ("Grep", {"pattern": "qty", "path": "/work/app/src"}, "No matches found"),
            (
                "Edit",
                {"file_path": "/work/app/src/cart.py", "old_string": "price)", "new_string": "price * qty)"},
                "<tool_use_error>String to replace not found in file.</tool_use_error>",
            ),
            ("Bash", {"command": "npm test -- cart"}, "FAIL cart total: expected 30, got 20"),
        ]
    ],
    "L16 posts the same Slack message again and again; each answer has a new ts": [
        ("slack_post_message", {"channel": "C024BE91L", "text": "Deploy finished"}, {"ok": True, "ts": f"1733220{k:03d}.00{k:04d}"}) for k in range(15)
    ],
}


# --- written by the builder in round 3, after the redesign ---
# Batches of different side effects that each get the same acknowledgement
# (why no_progress_steps is off by default), and duplicate side effects whose
# answer carries a new number each time (what the exact-repeat cap is for).

BUILDER3_NORMAL: dict[str, Trace] = {
    "B1 scaffold a project: write 15 files, each answers ok": [
        ("write_file", {"path": f"src/pkg/{m}.py", "content": f'"""{m}."""\n'}, "ok")
        for m in ["api", "cli", "config", "db", "errors", "jobs", "log", "models", "routes", "schemas", "auth", "cache", "mail", "queue", "util"]
    ],
    "B2 send a welcome email to 15 new users": [
        ("send_email", {"to": f"{u}@example.com", "template": "welcome"}, {"status": "sent"})
        for u in ["ana", "ben", "cai", "dev", "eli", "fay", "gus", "hal", "ivy", "jo", "kim", "lee", "max", "ned", "oz"]
    ],
    "B3 label 15 issues, no result recorded": [("add_label", {"issue": 100 + i, "label": "triaged"}, None) for i in range(15)],
    "B4 poll a job with a wait tool, progress climbing, 30 polls": [
        s
        for k in range(30)
        for s in [("wait", {"seconds": 20}, "waited"), ("get_job", {"id": "exp-7"}, {"state": "running", "done": 3 * k, "total": 90})]
    ],
}

BUILDER3_LOOPS: dict[str, Trace] = {
    "B5 creates the same issue again and again; the number goes up": [
        ("create_issue", {"repo": "acme/api", "title": "Login fails on Safari", "body": "Steps: ..."}, {"number": 812 + i, "url": f"https://github.com/acme/api/issues/{812 + i}"})
        for i in range(20)
    ],
    "B6 sends the same email again and again; the message number goes up": [
        ("send_email", {"to": "ops@example.com", "subject": "Deploy finished", "body": "api v2 is live"}, f"sent, message 4410{i:02d}")
        for i in range(20)
    ],
}


def run(trace: Trace, **limits: Any) -> int | None:
    """Stop mode: the 1-based index of the blocked call, or None if it never trips."""
    b = Breaker(**{"on_loop": "stop", **limits})
    for i, (tool, args, result) in enumerate(trace, 1):
        try:
            s = b.step(tool, args)
        except LoopDetected:
            return i
        if result is not None:
            b.record_result(result, s)
    return None


SETS = [
    ("builder", NORMAL, LOOPS),
    ("review 2", REVIEW_NORMAL, REVIEW_LOOPS),
    ("review 3", REVIEW3_NORMAL, REVIEW3_LOOPS),
    ("builder, round 3", BUILDER3_NORMAL, BUILDER3_LOOPS),
    ("review 4", REVIEW4_NORMAL, REVIEW4_LOOPS),
]


def run_warn(trace: Trace, **limits: Any) -> tuple[int | None, int]:
    """Default mode: (index of a hard-limit stop or None, number of warnings)."""
    b = Breaker(**limits)
    for i, (tool, args, result) in enumerate(trace, 1):
        try:
            s = b.step(tool, args)
        except LoopDetected:  # pragma: no cover - can't happen in warn mode
            return i, len(b.warnings)
        if result is not None:
            b.record_result(result, s)
    return None, len(b.warnings)


def table() -> str:
    """The README table. A warning at the defaults is exactly a stop with
    ``on_loop="stop"`` (the first warning is where stop mode stops), so one
    column covers both."""
    rows = [
        "| trace set | normal traces | flagged (false positives) | loops | caught | calls before a loop is flagged (avg) |",
        "|---|---|---|---|---|---|",
    ]
    totals: list[Any] = [0, 0, 0, 0, []]
    for label, normal, loops in SETS:
        flagged = sum(1 for tr in normal.values() if run(tr) is not None)
        hits = [h for h in (run(tr) for tr in loops.values()) if h]
        avg = sum(h - 1 for h in hits) / len(hits) if hits else float("nan")
        rows.append(f"| {label} | {len(normal)} | {flagged} | {len(loops)} | {len(hits)} | {avg:.1f} |")
        for k, v in enumerate((len(normal), flagged, len(loops), len(hits))):
            totals[k] += v
        totals[4].extend(hits)
    avg = sum(h - 1 for h in totals[4]) / len(totals[4])
    rows.append(f"| **all** | {totals[0]} | {totals[1]} | {totals[2]} | {totals[3]} | {avg:.1f} |")
    return "\n".join(rows)


if __name__ == "__main__":
    print(table())
    print()
    for label, normal, loops in SETS:
        for name, tr in {**normal, **loops}.items():
            print(f"{label}: {name}: {run(tr)}")
