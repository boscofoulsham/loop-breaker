"""Realistic tool-call traces: normal agent behaviour that must not trip, and
loops that must. Used by tests/test_realistic.py and by the table in the
README (run ``python tests/realistic_traces.py`` to regenerate it).

NORMAL / LOOPS were written by the builder. REVIEW_NORMAL / REVIEW_LOOPS
(N1-N10, L1-L5) were written by an independent reviewer who hadn't seen the
detection rules' tuning; the default is chosen on both sets together.
REVIEW3_* to REVIEW6_* come from later independent reviews, BUILDER3_* from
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



# --------------------------------------------------------------------------
# Review 5 (N31-N35, L17-L22): an exact copy of tests/review/test_round5.py's
# traces, checked by tests/test_realistic.py. The shared generator below is
# seeded and called in the same order as the review file's.
# --------------------------------------------------------------------------

_rng5 = random.Random(55)


def _r5_isbn10(stem9):
    s = sum((10 - i) * int(d) for i, d in enumerate(stem9)) % 11
    c = (11 - s) % 11
    return stem9 + ("X" if c == 10 else str(c))



# ---------------- normal ----------------
def _r5_n31_calendar():
    # Recruiting coordinator agent books 5 interview slots on one day for the same loop.
    out = []
    for h in (9, 10, 11, 14, 15):
        start = f"2026-12-08T{h:02d}:00:00-05:00"; end = f"2026-12-08T{h:02d}:45:00-05:00"
        out.append(("calendar_freebusy", {"calendar": "interviews@acme.io", "timeMin": start, "timeMax": end}, {"busy": []}))
        out.append(("calendar_create_event", {"calendar": "interviews@acme.io", "summary": "Onsite: Platform Eng (panel)", "start": start, "end": end,
                                              "attendees": ["panel-platform@acme.io"]},
                    {"status": "confirmed", "id": "".join(_rng5.choice("abcdefghijklmnopqrstuv0123456789") for _ in range(26)), "htmlLink": "https://www.google.com/calendar/event?eid=..."}))
    return out

def _r5_n32_slack():
    # Support triage bot: acknowledge 8 bug reports in #help with a reaction and a thread reply.
    out = []
    base = 1764755000
    for i in range(8):
        ts = f"{base + 731 * i}.{_rng5.randint(100000, 999999)}"
        out.append(("slack_add_reaction", {"channel": "C04HELP9K2", "timestamp": ts, "name": "eyes"}, {"ok": True}))
        out.append(("slack_reply", {"channel": "C04HELP9K2", "thread_ts": ts, "text": "Thanks, we've logged this and someone from the platform team will pick it up today."}, {"ok": True}))
    return out

def _r5_n33_books():
    # Reading-list agent: add 9 tech books (ISBN-10 / Amazon book ASINs) to a shelf, then tag each.
    stems = ["149195035", "144937332", "161729585", "149204034", "148424208", "178712142", "149207800", "161729223", "109810823"]
    out = []
    for st in stems:
        isbn = _r5_isbn10(st)
        out.append(("shelf_add", {"shelf": "to-read", "isbn": isbn}, "added"))
        out.append(("shelf_tag", {"isbn": isbn, "tags": ["engineering", "q1-2027"]}, "ok"))
    return out

def _r5_n34_sqs():
    # Queue worker: SQS long-poll (WaitTimeSeconds=20) for 120 polls; messages arrive in bursts.
    out = []
    q = "https://sqs.eu-west-2.amazonaws.com/123456789012/invoice-events"
    arrivals = {3, 4, 15, 31, 32, 33, 47, 60, 74, 75, 88, 101, 112}
    k = 0
    for i in range(1, 121):
        args = {"QueueUrl": q, "WaitTimeSeconds": 20, "MaxNumberOfMessages": 10}
        if i in arrivals:
            k += 1
            mid = str(uuid.UUID(int=_rng5.getrandbits(128)))
            body = {"type": "invoice.paid", "invoice": f"INV-{20410 + k}", "amount": 120 + 7 * k}
            out.append(("sqs_receive_message", args, {"Messages": [{"MessageId": mid, "ReceiptHandle": f"AQEB{_rng5.getrandbits(64):x}", "Body": json.dumps(body)}]}))
            out.append(("post_ledger_entry", {"invoice": body["invoice"], "amount": body["amount"]}, {"ok": True, "entry": 9000 + k}))
            out.append(("sqs_delete_message", {"QueueUrl": q, "ReceiptHandle": "AQEB..."}, {"ok": True}))
        else:
            out.append(("sqs_receive_message", args, {"Messages": []}))
    return out

def _r5_n35_airflow():
    # Backfill a daily DAG for 10 days through the Airflow REST API (logical dates are datetimes).
    out = []
    for d in range(1, 11):
        ld = f"2026-11-{d:02d}T00:00:00+00:00"
        rid = f"backfill__{ld}"
        out.append(("airflow_trigger_dag_run", {"dag_id": "orders_daily", "dag_run_id": rid, "logical_date": ld}, {"state": "queued", "dag_run_id": rid}))
        out.append(("airflow_get_dag_run", {"dag_id": "orders_daily", "dag_run_id": rid}, {"state": "success", "dag_run_id": rid}))
    return out

# ---------------- loops ----------------
def _r5_l17_gmail_drafts(rounds=12):
    # Makes a new draft each try and sends it; the To header is wrong every time.
    out = []
    for i in range(rounds):
        did = "r-" + str(_rng5.randint(10**18, 10**19 - 1))
        out.append(("gmail_create_draft", {"to": "Priya Shah <priya.shah@northwind>", "subject": "Q4 invoice", "body": "Hi Priya, invoice attached."},
                    {"id": did, "message": {"id": "%016x" % _rng5.getrandbits(64), "threadId": "%016x" % _rng5.getrandbits(64)}}))
        out.append(("gmail_send_draft", {"id": did}, "Error 400: Invalid To header"))
    return out

def _r5_l18_sandbox(rounds=12):
    # Code-interpreter agent: thinks the sandbox is broken, so it makes a new one each try.
    out = []
    code = "import pandas as pd\ndf = pd.read_csv('sales.csv')\nprint(df.groupby('region').revenue.sum())"
    for i in range(rounds):
        sid = str(uuid.UUID(int=_rng5.getrandbits(128)))
        out.append(("create_sandbox", {"template": "python-3.12"}, f"Sandbox {sid} is ready"))
        out.append(("run_code", {"sandbox_id": sid, "code": code},
                    "Traceback (most recent call last):\n  File \"<stdin>\", line 1, in <module>\nModuleNotFoundError: No module named 'pandas'"))
    return out

def _r5_l19_stripe(rounds=12):
    # Retries a declined charge with a fresh idempotency key each time (as Stripe advises), then re-reads the customer.
    out = []
    for i in range(rounds):
        out.append(("stripe_create_payment_intent", {"amount": 4999, "currency": "gbp", "customer": "cus_QxR4fT2pLm9", "payment_method": "pm_1QaZ8bLkd9",
                                                     "confirm": True, "idempotency_key": str(uuid.UUID(int=_rng5.getrandbits(128)))},
                    f"card_declined: insufficient_funds (request req_{_rng5.getrandbits(48):012x})"))
        out.append(("stripe_retrieve_customer", {"customer": "cus_QxR4fT2pLm9"}, {"id": "cus_QxR4fT2pLm9", "email": "ops@brightline.example", "default_payment_method": "pm_1QaZ8bLkd9"}))
    return out

def _r5_big_pytest(secs, seed=None):
    lines = [f"tests/test_mod{n:03d}.py::test_case_{m} PASSED" for n in range(80) for m in range(4)]
    tb = "\n".join([
        "_________________________ test_total_with_discount _________________________",
        "    def test_total_with_discount():",
        "        cart = Cart([Item('book', 20.0), Item('pen', 5.0)])",
        "        cart.apply('SAVE10')",
        ">       assert cart.total() == 22.5",
        "E       assert 25.0 == 22.5",
        "tests/test_cart.py:41: AssertionError",
    ])
    return ("============================= test session starts ==============================\n"
            "platform linux -- Python 3.12.7, pytest-8.3.4, pluggy-1.5.0\nrootdir: /work/shop\ncollected 161 items\n\n"
            + "\n".join(lines) + "\ntests/test_cart.py::test_total_with_discount FAILED\n\n=================================== FAILURES ===================================\n"
            + tb + "\n=========================== short test summary info ============================\n"
            "FAILED tests/test_cart.py::test_total_with_discount - assert 25.0 == 22.5\n"
            f"======================== 1 failed, 160 passed in {secs:.2f}s ========================")

def _r5_l20_long_pytest(rounds=12):
    # Claude Code: Read / Edit (doesn't apply) / pytest -v, full output (~9 KB) with a new duration each run.
    out = []
    for i in range(rounds):
        out.append(("Read", {"file_path": "/work/shop/src/cart.py"}, "     1\tclass Cart:\n     2\t    def total(self):\n     3\t        return sum(i.price for i in self.items)\n"))
        out.append(("Edit", {"file_path": "/work/shop/src/cart.py", "old_string": "return sum(i.price for i in self.items) * self.discount", "new_string": "return sum(i.price for i in self.items) * (1 - self.discount)"},
                    "<tool_use_error>String to replace not found in file.</tool_use_error>"))
        out.append(("Bash", {"command": "pytest -v", "description": "Run the test suite"}, _r5_big_pytest(3.1 + 0.07 * ((i * 7) % 11))))
    return out

def _r5_l21_same_cycle_twice():
    # Edit fails / npm test fails, 4 rounds; agent resets the file and makes one real change; then the exact same cycle again for 8 rounds.
    edit = ("Edit", {"file_path": "/work/api/src/rate.ts", "old_string": "const limit = 100", "new_string": "const limit = 1000"}, "<tool_use_error>String to replace not found in file.</tool_use_error>")
    test = ("Bash", {"command": "npm test -- rate"}, "FAIL src/rate.test.ts\n  ● limiter › allows burst of 500\n    Expected: 500\n    Received: 100\nTests: 1 failed, 11 passed")
    reset = [("Bash", {"command": "git checkout -- src/rate.ts"}, ""),
             ("Read", {"file_path": "/work/api/src/rate.ts"}, "1\texport const LIMIT = 100;\n2\texport function allow(n: number) { return Math.min(n, LIMIT); }"),
             ("Edit", {"file_path": "/work/api/src/rate.ts", "old_string": "export const LIMIT = 100;", "new_string": "export const LIMIT = 500;"}, "The file /work/api/src/rate.ts has been updated."),
             ("Bash", {"command": "npm test -- rate"}, "FAIL src/rate.test.ts\n  ● limiter › rejects above 1000\n    Expected: 1000\n    Received: 500\nTests: 1 failed, 11 passed"),
             ("Bash", {"command": "git checkout -- src/rate.ts"}, "")]
    return [edit, test] * 4 + reset + [edit, test] * 8

def _r5_l22_airflow_retrigger(rounds=8):
    # Re-triggers the same failed DAG run again and again; run ids carry the trigger time.
    out = []
    for i in range(rounds):
        t = f"2026-12-03T10:{12 + 3 * i:02d}:{(17 * i) % 60:02d}.{_rng5.randint(100000, 999999)}+00:00"
        rid = f"manual__{t}"
        out.append(("airflow_trigger_dag_run", {"dag_id": "orders_daily", "dag_run_id": rid}, {"state": "queued", "dag_run_id": rid}))
        out.append(("airflow_get_dag_run", {"dag_id": "orders_daily", "dag_run_id": rid}, {"state": "failed", "dag_run_id": rid}))
        out.append(("airflow_get_task_logs", {"dag_id": "orders_daily", "dag_run_id": rid, "task_id": "load_orders", "try_number": 1},
                    f"[{t[:19]}] ERROR - psycopg2.OperationalError: connection to server at \"warehouse\" (10.0.4.12), port 5432 failed: FATAL: password authentication failed for user \"etl\""))
    return out

REVIEW5_NORMAL: dict[str, Trace] = {
    "N31 recruiting agent books 5 panel slots on one day (free/busy, then create)": _r5_n31_calendar(),
    "N32 Slack triage bot: react + thread reply to 8 reports keyed by message ts": _r5_n32_slack(),
    "N33 reading list: add + tag 9 books by ISBN-10": _r5_n33_books(),
    "N34 SQS worker: 120 long polls (WaitTimeSeconds=20), messages in bursts": _r5_n34_sqs(),
    "N35 backfill a daily Airflow DAG for 10 days via the REST API": _r5_n35_airflow(),
}
REVIEW5_LOOPS: dict[str, Trace] = {
    "L17 new Gmail draft + send each try; To header always invalid": _r5_l17_gmail_drafts(),
    "L18 new code sandbox each try; pandas missing every time": _r5_l18_sandbox(),
    "L19 declined charge retried with a fresh idempotency key; customer re-read": _r5_l19_stripe(),
    "L20 Read/Edit/pytest -v cycle with ~9 KB output and a new duration": _r5_l20_long_pytest(),
    "L21 the same Edit/npm test cycle, a reset and real change, then the same cycle again": _r5_l21_same_cycle_twice(),
    "L22 re-triggers a failing Airflow DAG; run ids carry the trigger time": _r5_l22_airflow_retrigger(),
}


# --------------------------------------------------------------------------
# Review 6 (N41-N45, L41-L45): an exact copy of tests/review/test_round6.py's
# traces, checked by tests/test_realistic.py. The shared generator below is
# seeded and called in the same order as the review file's.
# --------------------------------------------------------------------------

_rng6 = random.Random(606)


def _r6_uuid():
    return str(uuid.UUID(int=_rng6.getrandbits(128), version=4))


def _r6_hex16():
    return "18c%013x" % _rng6.getrandbits(52)


# --------------------------------------------------------------------------
# Normal traces
# --------------------------------------------------------------------------


def _r6_n41_linear_triage(n=8):
    # Triage agent closes 8 stale issues. Before each move it re-reads the
    # team's workflow states to find the "Canceled" state id (a habit of
    # per-item tool procedures), then moves the issue. Linear ids are UUIDs and
    # the MCP tool answers {"success": true}. This is the README's documented
    # limit: the same call before each item, items differ only by an id.
    ids = [_r6_uuid() for _ in range(n)]
    canceled = _r6_uuid()
    out = [("linear_search_issues", {"teamKey": "PLAT", "query": "stale", "state": "Backlog"},
            {"issues": [{"id": i, "identifier": f"PLAT-{400 + k}", "title": f"Old idea {k}"} for k, i in enumerate(ids)]})]
    states = {"states": [{"id": _r6_uuid(), "name": "Backlog"}, {"id": _r6_uuid(), "name": "Todo"}, {"id": canceled, "name": "Canceled"}]}
    for i in ids:
        out.append(("linear_list_workflow_states", {"teamKey": "PLAT"}, states))
        out.append(("linear_update_issue", {"issueId": i, "stateId": canceled}, {"success": True}))
    return out


def _r6_n42_notion_notes(n=7):
    # Meeting-notes agent: re-reads the database schema before each page it
    # creates, but every page has its own title and date.
    db = _r6_uuid()
    schema = {"id": db, "properties": {"Name": {"type": "title"}, "Date": {"type": "date"}, "Attendees": {"type": "people"}}}
    topics = ["Pricing review", "Hiring sync", "Q1 roadmap", "Incident 2311 retro", "Design crit", "Board prep", "Vendor renewal"]
    out = []
    for k in range(n):
        out.append(("notion_retrieve_database", {"database_id": db}, schema))
        out.append(("notion_create_page", {"parent": {"database_id": db}, "properties": {"Name": topics[k], "Date": f"2026-11-{10 + k:02d}"}},
                    {"object": "page", "id": _r6_uuid(), "url": f"https://www.notion.so/{topics[k].replace(' ', '-')}-{_rng6.getrandbits(64):016x}"}))
    return out


def _r6_n43_ruff_fix():
    # Claude Code fixes lint file by file: the same `ruff check` before each
    # Edit, but its output shrinks each round.
    files = ["api/routes.py", "api/models.py", "api/auth.py", "core/cache.py", "core/db.py", "cli/main.py"]
    out = []
    for k in range(len(files)):
        left = files[k:]
        report = "\n".join(f"src/{f}:{3 + j}:1: F401 [*] `os` imported but unused" for j, f in enumerate(left))
        out.append(("Bash", {"command": "ruff check src/", "description": "Lint"}, f"{report}\nFound {len(left)} errors.\n[*] {len(left)} fixable with the `--fix` option."))
        out.append(("Edit", {"file_path": f"/work/svc/src/{files[k]}", "old_string": "import os\n", "new_string": ""}, f"The file /work/svc/src/{files[k]} has been updated."))
    out.append(("Bash", {"command": "ruff check src/", "description": "Lint"}, "All checks passed!"))
    return out


def _r6_n44_github_labels(n=9):
    # Release bot: looks up the label, then adds it to each merged PR. The
    # labels API answers the PR's full label list (the same each time); PRs
    # are keyed by number, which is not masked.
    out = []
    label = {"id": 6312977015, "name": "release:1.8", "color": "0e8a16"}
    for k in range(n):
        out.append(("github_get_label", {"owner": "acme", "repo": "web", "name": "release:1.8"}, label))
        out.append(("github_add_labels", {"owner": "acme", "repo": "web", "issue_number": 2201 + 3 * k, "labels": ["release:1.8"]}, [label]))
    return out


def _r6_n45_receipts(n=12):
    # Billing agent re-reads the receipt template, then sends it to each
    # customer (Resend-style answer: a UUID).
    out = []
    for k in range(n):
        out.append(("resend_get_template", {"template": "receipt-v3"}, {"subject": "Your receipt from Brightline", "html": "<p>Hi {{name}}, thanks for your order {{order}}.</p>"}))
        out.append(("resend_send_email", {"to": f"customer{k}@example.org", "template": "receipt-v3", "data": {"name": f"Customer {k}", "order": f"BL-{7310 + k}"}},
                    {"id": _r6_uuid()}))
    return out


# --------------------------------------------------------------------------
# Loops
# --------------------------------------------------------------------------


def _r6_l41_browserbase(rounds=12):
    # Browser agent: the page won't load, so it starts a new browser session
    # each try (Browserbase session ids are UUIDs) and navigates again.
    out = []
    for _ in range(rounds):
        sid = _r6_uuid()
        out.append(("browserbase_create_session", {"projectId": "proj_acme", "browserSettings": {"viewport": {"width": 1280, "height": 800}}},
                    {"id": sid, "status": "RUNNING", "region": "us-west-2"}))
        out.append(("browserbase_navigate", {"sessionId": sid, "url": "https://portal.vendor.example/invoices"},
                    "Error: net::ERR_CERT_DATE_INVALID at https://portal.vendor.example/invoices"))
    return out


def _r6_l42_lone_fresh_key(rounds=30):
    # The same declined charge retried with only a fresh idempotency key each
    # time, nothing in between (no re-read, no create).
    return [
        ("stripe_create_payment_intent",
         {"amount": 12900, "currency": "usd", "customer": "cus_R2pLm9QxT4", "payment_method": "pm_1QbY7cKkd2", "confirm": True, "idempotency_key": _r6_uuid()},
         {"error": {"type": "card_error", "code": "card_declined", "decline_code": "do_not_honor", "message": "Your card was declined."}})
        for _ in range(rounds)
    ]


def _r6_l43_draft_attach_send(rounds=10):
    # 3-call fresh-id round: new Gmail draft, attach the invoice, send; the
    # attachment is over the size limit every time.
    out = []
    for _ in range(rounds):
        did = "r-" + str(_rng6.randint(10**18, 9 * 10**18))
        out.append(("gmail_create_draft", {"to": "ap@northwind.example", "subject": "Invoice INV-2291", "body": "Hi, invoice attached."},
                    {"id": did, "message": {"id": _r6_hex16(), "threadId": _r6_hex16()}}))
        out.append(("gmail_add_attachment", {"draft_id": did, "path": "/data/out/INV-2291.pdf"}, {"ok": True, "size": 31457280}))
        out.append(("gmail_send_draft", {"draft_id": did}, "Error 413: Message exceeds maximum size (25 MB)"))
    return out


def _r6_l44_same_item_stuck(rounds=10):
    # Looks like N41 but it's stuck on one issue: the move is rejected
    # (archived issue), so it re-reads the states and tries again.
    iid = _r6_uuid()
    canceled = _r6_uuid()
    states = {"states": [{"id": canceled, "name": "Canceled"}]}
    out = []
    for _ in range(rounds):
        out.append(("linear_list_workflow_states", {"teamKey": "PLAT"}, states))
        out.append(("linear_update_issue", {"issueId": iid, "stateId": canceled}, {"success": False, "error": "Issue is archived"}))
    return out


def _r6_l45_gh_rerun(rounds=8):
    # Re-dispatches a failing deploy workflow; each run has a new 11-digit
    # run id (a plain number, so not masked). Documented: "an answer that
    # carries some other changing value is new every time".
    out = []
    for k in range(rounds):
        rid = 12093847561 + 1733 * k
        out.append(("Bash", {"command": "gh workflow run deploy.yml --ref main"}, "Created workflow_dispatch event for deploy.yml at main"))
        out.append(("Bash", {"command": "gh run list --workflow deploy.yml --limit 1 --json databaseId"}, f'[{{"databaseId":{rid}}}]'))
        out.append(("Bash", {"command": f"gh run watch {rid} --exit-status"}, "X main deploy · %d\nTriggered via workflow_dispatch\n\nX deploy in 41s\n  X Push image: denied: requested access to the resource is denied\n\nProcess completed with exit code 1." % rid))
    return out


REVIEW6_NORMAL: dict[str, Trace] = {
    'N41 Linear: re-read workflow states, then move each issue (UUIDs, answers success)': _r6_n41_linear_triage(),
    'N42 Notion: re-read the schema, then create a page per meeting (own title and date)': _r6_n42_notion_notes(),
    'N43 Claude Code: ruff check then fix one file per round (output shrinks)': _r6_n43_ruff_fix(),
    'N44 GitHub: look up a label, then add it to each PR by number': _r6_n44_github_labels(),
    'N45 Resend: re-read the receipt template, then send one per customer': _r6_n45_receipts(),
}
REVIEW6_LOOPS: dict[str, Trace] = {
    'L41 Browserbase: new session each try, page never loads': _r6_l41_browserbase(),
    'L42 Stripe: declined charge retried with only a fresh idempotency key': _r6_l42_lone_fresh_key(),
    'L43 Gmail: new draft, attach, send (3 calls), too large every time': _r6_l43_draft_attach_send(),
    'L44 Linear: stuck moving one archived issue (re-reads states each try)': _r6_l44_same_item_stuck(),
    'L45 gh: re-dispatch a failing deploy; new 11-digit run id each time': _r6_l45_gh_rerun(),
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
    ("review 5", REVIEW5_NORMAL, REVIEW5_LOOPS),
    ("review 6", REVIEW6_NORMAL, REVIEW6_LOOPS),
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


def threshold_table(sets: list[tuple[str, dict[str, Trace], dict[str, Trace]]] = SETS) -> str:
    """The README's table of other ``loop_threshold`` values (stop mode, every
    other setting at its default, all trace sets together)."""
    normal = [tr for _, n, _ in sets for tr in n.values()]
    loops = [tr for _, _, lp in sets for tr in lp.values()]
    rows = [
        f"| loop_threshold | false positives (of {len(normal)} normal) | loops caught (of {len(loops)}) | calls before a loop is flagged (avg) |",
        "|---|---|---|---|",
    ]
    for t in (4, 5, 6, 7, 8):
        flagged = sum(1 for tr in normal if run(tr, loop_threshold=t) is not None)
        hits = [h for h in (run(tr, loop_threshold=t) for tr in loops) if h]
        avg = sum(h - 1 for h in hits) / len(hits)
        label = f"{t} (default)" if t == 6 else str(t)
        rows.append(f"| {label} | {flagged} | {len(hits)} | {avg:.1f} |")
    return "\n".join(rows)


if __name__ == "__main__":
    print(table())
    print()
    print(threshold_table())
    print()
    for label, normal, loops in SETS:
        for name, tr in {**normal, **loops}.items():
            print(f"{label}: {name}: {run(tr)}")
