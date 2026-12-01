"""Command line: ``loop-breaker demo`` and ``loop-breaker replay FILE``."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Sequence

from . import __version__
from .core import Breaker
from .replay import ReplayClock, TraceError, read_events, replay

EXAMPLE = Path(__file__).parent / "examples" / "claude_stream.jsonl"

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_TRIPPED = 2


def _limit_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("limits (all optional)")
    g.add_argument("--max-steps", type=int, help="tool calls allowed")
    g.add_argument("--max-seconds", type=float, help="wall time allowed (uses timestamps in the file)")
    g.add_argument("--max-tokens", type=int, help="input + output tokens allowed")
    g.add_argument("--max-cost-usd", type=float, help="spend allowed in USD")
    g.add_argument("--loop-window", type=int, default=20, help="recent calls compared (default 20)")
    g.add_argument("--loop-threshold", type=int, default=6, help="similar calls that count as a loop (default 6, 0 = off)")
    g.add_argument("--similarity", type=float, default=0.85, help="0-1, how alike args must be (default 0.85)")
    g.add_argument("--no-progress-steps", type=int, help="stop after N steps with no new results")
    g.add_argument("--exclude-tool", action="append", default=[], metavar="NAME", help="never treat NAME as a loop (repeatable)")
    g.add_argument("--ignore-arg-key", action="append", default=[], metavar="KEY", help="drop KEY before comparing args (repeatable)")
    g.add_argument("--price", nargs=2, type=float, metavar=("IN", "OUT"), help="USD per million input/output tokens")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="loop-breaker",
        description="A circuit breaker for AI agents. Use the Python API in your agent; "
        "use this CLI to try it out or to replay a recorded run.",
    )
    p.add_argument("--version", action="version", version=f"loop-breaker {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("demo", help="run a toy agent that loops forever and watch it get stopped")

    r = sub.add_parser(
        "replay",
        help="replay a recorded run (Claude Code stream-json or a generic JSONL trace) and show where it would have stopped",
    )
    r.add_argument("file", nargs="?", help="JSONL file, or - for stdin")
    r.add_argument(
        "--example",
        action="store_true",
        help="replay the bundled example (a Claude Code run stuck re-running a failing test)",
    )
    r.add_argument("--format", choices=["auto", "claude", "generic"], default="auto")
    r.add_argument("--json", action="store_true", help="print the report as JSON")
    _limit_args(r)
    return p


def _cmd_replay(a: argparse.Namespace) -> int:
    if a.example:
        if a.file:
            print("loop-breaker: give a file or --example, not both", file=sys.stderr)
            return EXIT_ERROR
        a.file = str(EXAMPLE)
        label = "example"
    elif not a.file:
        print("loop-breaker: replay needs a FILE (or - for stdin, or --example)", file=sys.stderr)
        return EXIT_ERROR
    else:
        label = a.file if a.file != "-" else "stdin"
    try:
        if a.file == "-":
            lines = sys.stdin.read().splitlines()
        else:
            # utf-8-sig: Windows PowerShell 5.1 writes a BOM with -Encoding utf8
            with open(a.file, encoding="utf-8-sig") as fh:
                lines = fh.read().splitlines()
    except OSError as e:
        print(f"loop-breaker: can't read {a.file}: {e.strerror or e}", file=sys.stderr)
        return EXIT_ERROR
    except UnicodeDecodeError:
        print(f"loop-breaker: {a.file} isn't UTF-8 text; expected JSONL", file=sys.stderr)
        return EXIT_ERROR

    try:
        events, fmt, warnings = read_events(lines, a.format)
    except TraceError as e:
        for w in e.warnings[:20]:
            print(f"warning: {w}", file=sys.stderr)
        print(f"loop-breaker: {label}: {e}", file=sys.stderr)
        return EXIT_ERROR
    for w in warnings:
        print(f"warning: {w}", file=sys.stderr)

    try:
        clock = ReplayClock()
        breaker = Breaker(
            max_steps=a.max_steps,
            max_seconds=a.max_seconds,
            max_cost_usd=a.max_cost_usd,
            max_tokens=a.max_tokens,
            loop_window=a.loop_window,
            loop_threshold=a.loop_threshold or None,
            similarity=a.similarity,
            no_progress_steps=a.no_progress_steps,
            exclude_tools=a.exclude_tool,
            ignore_arg_keys=a.ignore_arg_key,
            price_per_mtok=tuple(a.price) if a.price else None,
            name=label,
            clock=clock,
        )
    except (ValueError, TypeError) as e:
        print(f"loop-breaker: {e}", file=sys.stderr)
        return EXIT_ERROR

    result = replay(events, breaker, clock)
    report = breaker.report()
    if a.max_seconds is not None and not result.timed:
        print("warning: no timestamps in the file, so --max-seconds can't fire", file=sys.stderr)

    if a.json:
        out = report.to_dict()
        out["format"] = fmt
        out["tool_calls_in_file"] = result.tool_calls_in_file
        print(json.dumps(out, indent=2, default=str))
    else:
        print(f"replayed {fmt} trace: {result.tool_calls_in_file} tool calls in file")
        if result.trip is not None:
            blocked = report.blocked.index if report.blocked else report.steps
            print(f"would have stopped before tool call {blocked} of {result.tool_calls_in_file}")
        print(report)
    return EXIT_TRIPPED if result.trip is not None else EXIT_OK


def main(argv: Sequence[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    try:
        if a.command == "demo":
            from .demo import main as demo_main

            demo_main()
            return EXIT_OK
        return _cmd_replay(a)
    except BrokenPipeError:
        # `loop-breaker replay ... | head`: the reader went away; that's fine.
        try:
            sys.stdout = open(os.devnull, "w")
        except OSError:  # pragma: no cover
            pass
        return EXIT_OK if a.command == "demo" else EXIT_ERROR


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
