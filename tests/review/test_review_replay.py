"""Independent review: `loop-breaker replay` on malformed and odd traces.

Every case runs the real CLI in a subprocess. The tool must never print a Python
traceback, and must not say "no limit hit" (exit 0) for a file it couldn't read.
"""

import json
import subprocess
import sys

import pytest


def replay(tmp_path, content, *args, binary=False):
    p = tmp_path / "trace.jsonl"
    if binary:
        p.write_bytes(content)
    else:
        p.write_text(content, encoding="utf-8")
    r = subprocess.run([sys.executable, "-m", "loop_breaker", "replay", str(p), *args], capture_output=True, text=True)
    return r


@pytest.mark.parametrize(
    "line",
    [
        '{"tool": "a", "input_tokens": "abc"}',
        '{"tool": "a", "cost": "lots"}',
        '{"tool": "a", "input_tokens": Infinity}',
        '{"tool": "a", "output_tokens": NaN}',
        '{"tool": "a", "tokens": [1, 2]}',
        '{"tool": "a", "cost": {"usd": 1}}',
    ],
    ids=["str-tokens", "str-cost", "inf-tokens", "nan-tokens", "list-tokens", "dict-cost"],
)
def test_bug_bad_numeric_fields_give_a_clean_error_not_a_traceback(tmp_path, line):
    r = replay(tmp_path, line + "\n")
    assert "Traceback" not in r.stderr, r.stderr[-400:]
    assert r.returncode == 1


def test_bug_non_utf8_file_gives_a_clean_error(tmp_path):
    r = replay(tmp_path, b'\xff\xfe{"tool": "a"}\n', binary=True)
    assert "Traceback" not in r.stderr, r.stderr[-400:]
    assert r.returncode == 1


def test_bug_json_array_file_is_not_reported_as_a_clean_run(tmp_path):
    # A JSON array (not JSONL) has no usable lines; exit 0 says "wouldn't have tripped".
    r = replay(tmp_path, json.dumps([{"tool": "a"}] * 10) + "\n")
    assert r.returncode != 0 or "warning" in r.stderr.lower(), (r.returncode, r.stdout, r.stderr)


def test_bug_file_with_no_events_is_not_reported_as_a_clean_run(tmp_path):
    r = replay(tmp_path, '"hello"\n42\n[1,2]\n{"type": "assistant", "message": "oops"}\n')
    assert r.returncode != 0 or "warning" in r.stderr.lower(), (r.returncode, r.stdout, r.stderr)


def test_pretty_printed_json_warns_per_line(tmp_path):
    r = replay(tmp_path, json.dumps({"tool": "a", "args": {"q": 1}}, indent=2) + "\n")
    assert "not JSON" in r.stderr


def test_negative_and_float_tokens_are_clamped(tmp_path):
    r = replay(tmp_path, '{"tool": "a", "input_tokens": -500, "output_tokens": 1.9}\n', "--json")
    out = json.loads(r.stdout)
    assert out["input_tokens"] == 0 and out["tokens"] >= 0


def test_null_and_object_tool_names_do_not_crash(tmp_path):
    # builder (round 2, review2 low 3): a tool name that isn't a string is now
    # an error (exit 1) instead of a call named "None"
    r = replay(tmp_path, '{"tool": null, "args": null}\n{"tool": {"x": 1}, "args": [1, 2]}\n')
    assert r.returncode == 1 and "Traceback" not in r.stderr and "tool must be a non-empty string" in r.stderr


def test_claude_lines_with_wrong_shapes_do_not_crash(tmp_path):
    lines = [
        {"type": "assistant", "message": {"id": "m1", "content": "just text", "usage": None}},
        {"type": "assistant", "message": {"id": "m2", "content": [{"type": "tool_use"}], "usage": []}},
        {"type": "user", "message": {"content": [{"type": "tool_result"}]}},
        {"type": "user", "message": {"content": "plain"}},
        {"type": "result", "total_cost_usd": "1.0"},
        {"type": "system", "session_id": "s"},
    ]
    r = replay(tmp_path, "\n".join(json.dumps(x) for x in lines) + "\n", "--format", "claude")
    assert "Traceback" not in r.stderr, r.stderr[-400:]


def test_claude_duplicate_message_ids_count_usage_once(tmp_path):
    msg = {"type": "assistant", "message": {"id": "m1", "usage": {"input_tokens": 100, "output_tokens": 5}, "content": [{"type": "tool_use", "id": "t1", "name": "Read", "input": {"p": 1}}]}}
    msg2 = {"type": "assistant", "message": {"id": "m1", "usage": {"input_tokens": 100, "output_tokens": 5}, "content": [{"type": "tool_use", "id": "t2", "name": "Read", "input": {"p": 2}}]}}
    r = replay(tmp_path, json.dumps(msg) + "\n" + json.dumps(msg2) + "\n", "--json")
    out = json.loads(r.stdout)
    assert out["tokens"] == 105 and out["steps"] == 2


def test_cost_total_line_trips_cost_budget(tmp_path):
    lines = [{"tool": "a"}, {"tool": "b"}]
    content = "\n".join(json.dumps(x) for x in lines) + "\n" + json.dumps({"type": "result", "total_cost_usd": 5.0}) + "\n"
    r = replay(tmp_path, content, "--max-cost-usd", "1")
    # generic format: a claude "result" line is ignored, so the cost never arrives
    assert r.returncode == 0

