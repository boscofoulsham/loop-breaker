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
EXAMPLE = Path(__file__).resolve().parents[1] / "src" / "loop_breaker" / "examples" / "claude_stream.jsonl"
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
    trip = run_toy_agent(Breaker(name="toy", on_loop="stop"), lines.append)
    assert isinstance(trip, LoopDetected)
    r = trip.report
    assert r.reason == "repeat"
    assert r.steps == 7  # turns 1-7 ran, turn 8 was blocked
    assert r.blocked.tool == "search" and r.blocked.index == 8
    assert [s.index for s in r.recent] == [1, 2, 3, 4, 5, 6, 7]
    assert all(s.result == "no results" for s in r.recent)
    assert r.tokens > 0
    assert len(lines) == 8


def test_toy_agent_warns_by_default_and_a_hard_limit_stops_it():
    lines = []
    b = Breaker(name="toy", max_steps=12, on_warning=lambda w: lines.append(f"! {w.message}"))
    trip = run_toy_agent(b, lines.append)
    assert isinstance(trip, BudgetExceeded) and trip.reason == "steps"
    assert [(w.kind, w.step.index) for w in b.warnings] == [("repeat", 8)]
    assert lines[8].startswith("! search was called 6 times with near-identical arguments")
    assert trip.report.warnings == [str(b.warnings[0])]


def test_toy_agent_refuses_to_run_forever():
    # Root cause of the old hanging tests: in warn mode nothing ever stops the
    # toy agent unless the breaker has a hard limit. It now says so at once.
    with pytest.raises(ValueError, match="hard limit"):
        run_toy_agent(Breaker(name="toy"), lambda _: None)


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
    assert "turn 8: model asks for search('Weather in Paris')\n  ! search was called 6 times with near-identical arguments" in p.stdout
    assert "loop-breaker stopped [toy-agent]: hit max_steps=12; step 13" in p.stdout
    assert "loop warnings (1)" in p.stdout and "blocked  search" in p.stdout


def test_cli_version():
    p = run_cli("--version")
    assert p.returncode == 0 and "loop-breaker 0.1.0" in p.stdout


def test_cli_replay_claude_stream_json_finds_the_test_loop():
    # Default: warn. Exit 3 means "loop warnings, nothing stopped".
    p = run_cli("replay", str(EXAMPLE))
    assert p.returncode == 3, p.stderr
    assert "replayed claude trace: 18 tool calls in file" in p.stdout
    assert "would have warned 1 time; with --on-loop stop it would have stopped before tool call 9 of 18" in p.stdout
    assert "no limit hit" in p.stdout
    # Edit #1 got "updated" and the first test run was new; from then on
    # Bash -> Edit is the same pair with the same answers, 3 rounds by call 9.
    cycle = "the same 2 calls (Bash -> Edit) went round 3 times with the same results"
    assert f"warning [{EXAMPLE}] at step 9: {cycle}" in p.stdout
    s = run_cli("replay", str(EXAMPLE), "--on-loop", "stop")
    assert s.returncode == 2, s.stderr
    assert "would have stopped before tool call 9 of 18" in s.stdout
    assert f"loop-breaker stopped [{EXAMPLE}]: {cycle}" in s.stdout


def test_cli_replay_json_output():
    p = run_cli("replay", str(EXAMPLE), "--json", "--on-loop", "stop")
    assert p.returncode == 2
    d = json.loads(p.stdout)
    assert d["reason"] == "cycle" and d["format"] == "claude"
    assert d["steps"] == 8 and d["blocked"]["tool"] == "Edit" and d["blocked"]["index"] == 9
    # the parallel Read + Grep share one message id: usage is counted once.
    # The 4th Edit was requested (its model call is counted) but blocked.
    assert d["input_tokens"] == 2400 + sum(2600 + 300 * i for i in range(4)) + sum(2800 + 300 * i for i in range(3))
    w = json.loads(run_cli("replay", str(EXAMPLE), "--json").stdout)
    assert w["reason"] is None and len(w["warnings"]) == 1 and w["steps"] == 18


def test_cli_replay_claude_time_budget_uses_timestamps():
    p = run_cli("replay", str(EXAMPLE), "--max-seconds", "60", "--loop-threshold", "0")
    assert p.returncode == 2
    assert "over max_seconds=60" in p.stdout


def test_cli_replay_claude_cost_from_result_line():
    p = run_cli("replay", str(EXAMPLE), "--loop-threshold", "0", "--max-cost-usd", "0.5")
    assert p.returncode == 2
    assert "spent $0.6187, over max_cost_usd=$0.5" in p.stdout


def test_cli_replay_clean_run_exits_zero():
    off = ["--loop-threshold", "0", "--max-exact-repeats", "0", "--cycle-repeats", "0", "--no-progress-steps", "0"]
    p = run_cli("replay", str(EXAMPLE), *off)
    assert p.returncode == 0, p.stdout
    assert "no limit hit" in p.stdout


def test_cli_replay_generic_trace_no_progress():
    p = run_cli("replay", str(FIXTURES / "generic_trace.jsonl"), "--no-progress-steps", "4", "--on-loop", "stop")
    assert p.returncode == 2
    assert "4 steps in a row made no progress" in p.stdout
    w = run_cli("replay", str(FIXTURES / "generic_trace.jsonl"), "--no-progress-steps", "4")
    assert w.returncode == 3 and "4 steps in a row made no progress" in w.stdout
    # paging through results (page=1..5) is not a loop
    p2 = run_cli("replay", str(FIXTURES / "generic_trace.jsonl"))
    assert p2.returncode == 0


def test_cli_replay_from_stdin():
    data = "\n".join(json.dumps({"tool": "ping", "args": {}}) for _ in range(7))
    p = run_cli("replay", "-", "--on-loop", "stop", stdin=data)
    assert p.returncode == 2 and "ping was called 6 times" in p.stdout
    assert run_cli("replay", "-", stdin=data).returncode == 3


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
    lines = (EXAMPLE).read_text().splitlines()
    events, fmt, warnings = read_events(lines)
    assert fmt == "claude" and not warnings
    clock = ReplayClock()
    b = Breaker(clock=clock, on_loop="stop")
    res = replay(events, b, clock)
    assert isinstance(res.trip, LoopDetected)
    assert res.tool_calls_in_file == 18 and res.timed
    clock = ReplayClock()
    b = Breaker(clock=clock)
    res = replay(events, b, clock)
    assert res.trip is None and [w.step.index for w in b.warnings] == [9]


def test_unknown_format_raises():
    with pytest.raises(ValueError):
        read_events(["{}"], "xml")


def test_cli_replay_example_flag_works_without_a_clone():
    p = run_cli("replay", "--example")
    assert p.returncode == 3
    assert "with --on-loop stop it would have stopped before tool call 9 of 18" in p.stdout
    assert run_cli("replay", "--example", "--on-loop", "stop").returncode == 2
    assert run_cli("replay").returncode == 1
    assert run_cli("replay", str(EXAMPLE), "--example").returncode == 1


def test_cli_replay_rejects_garbage_loudly(tmp_path):
    f = tmp_path / "t.jsonl"
    f.write_text("[1, 2]\n\"text\"\n", encoding="utf-8")
    p = run_cli("replay", str(f))
    assert p.returncode == 1
    assert "found no tool calls or usage" in p.stderr and "not an object" in p.stderr
    f.write_text('{"tool": "a", "cost": "lots"}\n', encoding="utf-8")
    p = run_cli("replay", str(f))
    assert p.returncode == 1 and "cost must be a number" in p.stderr and "Traceback" not in p.stderr


def test_cli_replay_bom_truncated_and_bad_tool_names(tmp_path):
    line = '{"tool": "search", "args": {"q": "x"}, "result": "none"}\n'
    f = tmp_path / "bom.jsonl"
    f.write_bytes(b"\xef\xbb\xbf" + (line * 6).encode())
    assert run_cli("replay", str(f), "--on-loop", "stop").returncode == 2
    f.write_text(line * 3 + '{"tool": "sear', encoding="utf-8")
    p = run_cli("replay", str(f))
    assert p.returncode == 1 and "truncated" in p.stderr
    f.write_text('{"tool": 123}\n', encoding="utf-8")
    p = run_cli("replay", str(f))
    assert p.returncode == 1 and "tool must be a non-empty string" in p.stderr


def test_cli_replay_names_the_right_call_when_a_budget_runs_out_on_a_model_call(tmp_path):
    f = tmp_path / "t.jsonl"
    line = '{{"tool": "search", "args": {{"q": "{q}"}}, "result": "r{q}", "input_tokens": 120, "output_tokens": 30, "cost": 0.001}}\n'
    f.write_text("".join(line.format(q=i) for i in range(7)), encoding="utf-8")
    p = run_cli("replay", str(f), "--max-cost-usd", "0.004")
    assert p.returncode == 2
    # the 5th model call pushes spend to $0.005; tool calls 1-4 ran, the 5th didn't
    assert "would have stopped before tool call 5 of 7" in p.stdout and "4 steps run" in p.stdout
    p = run_cli("replay", str(f), "--max-cost-usd", "0.0065")
    assert p.returncode == 2 and "would have stopped before tool call 7 of 7" in p.stdout
    # a final model call (the answer) after the last tool call crosses it
    with f.open("a", encoding="utf-8") as fh:
        fh.write('{"input_tokens": 200, "output_tokens": 50, "cost": 0.001}\n')
    p = run_cli("replay", str(f), "--max-cost-usd", "0.0075")
    assert p.returncode == 2 and "would have stopped after the last tool call (7)" in p.stdout
