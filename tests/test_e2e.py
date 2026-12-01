"""End to end: the toy agent, the CLI, and replays of realistic recorded runs."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from loop_breaker import Breaker, BudgetExceeded, LoopDetected
from loop_breaker.demo import run_toy_agent
from loop_breaker.replay import ReplayClock, read_events, replay

FIXTURES = Path(__file__).parent / "fixtures"
SRC = Path(__file__).resolve().parents[1] / "src"


def run_cli(*args, stdin=None):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SRC) + os.pathsep + env.get("PYTHONPATH", "")
    return subprocess.run(
        [sys.executable, "-m", "loop_breaker", *args],
        capture_output=True,
        text=True,
        input=stdin,
        env=env,
        timeout=60,
    )


# ------------------------------------------------------------- toy agent


def test_toy_agent_that_loops_forever_is_stopped_with_the_right_report():
    lines = []
    trip = run_toy_agent(Breaker(name="toy"), lines.append)
    assert isinstance(trip, LoopDetected)
    r = trip.report
    assert r.reason == "repeat"
    assert r.steps == 5  # turns 1-5 ran, turn 6 was blocked
    assert r.blocked.tool == "search" and r.blocked.index == 6
    assert [s.index for s in r.recent] == [1, 2, 3, 4, 5]
    assert all(s.result == "no results" for s in r.recent)
    assert r.tokens > 0
    assert len(lines) == 6


def test_toy_agent_hits_the_step_budget_when_loop_detection_is_off():
    trip = run_toy_agent(Breaker(max_steps=12, loop_threshold=None), lambda _: None)
    assert isinstance(trip, BudgetExceeded)
    assert trip.reason == "steps" and trip.report.steps == 12


def test_toy_agent_hits_the_token_budget():
    trip = run_toy_agent(Breaker(max_tokens=5_000, loop_threshold=None), lambda _: None)
    assert isinstance(trip, BudgetExceeded) and trip.reason == "tokens"
    assert trip.report.tokens > 5_000


def test_toy_agent_hits_the_cost_budget():
    trip = run_toy_agent(
        Breaker(max_cost_usd=0.02, price_per_mtok=(3.0, 15.0), loop_threshold=None), lambda _: None
    )
    assert trip.reason == "cost" and trip.report.cost_usd > 0.02


# ------------------------------------------------------------------ CLI


def test_cli_demo():
    p = run_cli("demo")
    assert p.returncode == 0, p.stderr
    assert "turn 1: model asks for search('weather in Paris')" in p.stdout
    assert "loop-breaker stopped [toy-agent]: search was called 4 times with near-identical arguments" in p.stdout
    assert "blocked  search" in p.stdout


def test_cli_version():
    p = run_cli("--version")
    assert p.returncode == 0 and "loop-breaker 0.1.0" in p.stdout


def test_cli_replay_claude_stream_json_finds_the_edit_loop():
    p = run_cli("replay", str(FIXTURES / "claude_stream.jsonl"))
    assert p.returncode == 2, p.stderr
    assert "replayed claude trace: 12 tool calls in file" in p.stdout
    assert "would have stopped before tool call 9 of 12" in p.stdout
    assert "Edit was called 4 times with the same arguments" in p.stdout


def test_cli_replay_json_output():
    p = run_cli("replay", str(FIXTURES / "claude_stream.jsonl"), "--json")
    assert p.returncode == 2
    d = json.loads(p.stdout)
    assert d["reason"] == "repeat" and d["format"] == "claude"
    assert d["steps"] == 8 and d["blocked"]["tool"] == "Edit"
    # the parallel Read + Grep share one message id: usage is counted once.
    # The 4th Edit was requested (its model call is counted) but blocked.
    assert d["input_tokens"] == 2400 + sum(2600 + 300 * i for i in range(4)) + sum(2800 + 300 * i for i in range(3))


def test_cli_replay_claude_time_budget_uses_timestamps():
    p = run_cli("replay", str(FIXTURES / "claude_stream.jsonl"), "--max-seconds", "60", "--loop-threshold", "0")
    assert p.returncode == 2
    assert "over max_seconds=60" in p.stdout


def test_cli_replay_claude_cost_from_result_line():
    p = run_cli("replay", str(FIXTURES / "claude_stream.jsonl"), "--loop-threshold", "0", "--max-cost-usd", "0.4")
    assert p.returncode == 2
    assert "spent $0.4123, over max_cost_usd=$0.4" in p.stdout


def test_cli_replay_clean_run_exits_zero():
    p = run_cli("replay", str(FIXTURES / "claude_stream.jsonl"), "--loop-threshold", "0")
    assert p.returncode == 0, p.stdout
    assert "no limit hit" in p.stdout


def test_cli_replay_generic_trace_no_progress():
    p = run_cli("replay", str(FIXTURES / "generic_trace.jsonl"), "--no-progress-steps", "4")
    assert p.returncode == 2
    assert "4 steps in a row made no progress" in p.stdout
    # paging through results (page=1..5) is not a loop
    p2 = run_cli("replay", str(FIXTURES / "generic_trace.jsonl"))
    assert p2.returncode == 0


def test_cli_replay_from_stdin():
    data = "\n".join(json.dumps({"tool": "ping", "args": {}}) for _ in range(5))
    p = run_cli("replay", "-", stdin=data)
    assert p.returncode == 2 and "ping was called 4 times" in p.stdout


def test_cli_replay_missing_file_and_bad_limits():
    p = run_cli("replay", "/nonexistent/file.jsonl")
    assert p.returncode == 1 and "can't read" in p.stderr
    p = run_cli("replay", str(FIXTURES / "generic_trace.jsonl"), "--similarity", "3")
    assert p.returncode == 1 and "similarity" in p.stderr


def test_cli_replay_warns_about_bad_lines_and_missing_timestamps(tmp_path):
    f = tmp_path / "trace with spaces ü.jsonl"
    f.write_text('{"tool": "a", "args": {"x": 1}}\r\nnot json\r\n\r\n{"tool": "b"}\r\n', encoding="utf-8")
    p = run_cli("replay", str(f), "--max-seconds", "5")
    assert p.returncode == 0
    assert "line 2: not JSON" in p.stderr
    assert "no timestamps" in p.stderr


# ------------------------------------------------------- replay library


def test_replay_library_api_matches_cli():
    lines = (FIXTURES / "claude_stream.jsonl").read_text().splitlines()
    events, fmt, warnings = read_events(lines)
    assert fmt == "claude" and not warnings
    clock = ReplayClock()
    b = Breaker(clock=clock)
    res = replay(events, b, clock)
    assert isinstance(res.trip, LoopDetected)
    assert res.tool_calls_in_file == 12 and res.timed


def test_unknown_format_raises():
    with pytest.raises(ValueError):
        read_events(["{}"], "xml")
