# loop-breaker

A circuit breaker for AI agents: it stops a run when the agent repeats itself, stops making progress, or goes over a step, time, token or cost budget, and tells you what happened.

## The problem

Agents get stuck. They call the same tool with the same arguments again and again, or keep rephrasing a search that returns nothing, and every turn costs tokens. The built-in limits don't always hold: in Agno, `tool_call_limit` blocks the tools but the model keeps getting called ([agno#8304](https://github.com/agno-agi/agno/issues/8304)); in n8n, retry-on-fail after "max iterations" can restart the agent indefinitely ([n8n#37779](https://github.com/n8n-io/n8n/issues/37779)); Gemini CLI had to add loop detection for models that repeat themselves ([gemini-cli#3934](https://github.com/google-gemini/gemini-cli/issues/3934)). And a [Show HN on agent guardrails](https://news.ycombinator.com/item?id=48192383) (retry nudges, step enforcement, max-iteration errors) is a good read on why limits with context matter.

loop-breaker is one small library you can put under any agent loop, with thin adapters for LangGraph, the OpenAI Agents SDK, Pydantic AI and CrewAI.

## Demo

```text
$ loop-breaker demo
turn 1: model asks for search('weather in Paris')
turn 2: model asks for search('Paris weather forecast')
turn 3: model asks for search('Weather in Paris')
turn 4: model asks for search('paris weather today')
turn 5: model asks for search('weather in Paris?')
turn 6: model asks for search('weather in  paris')
turn 7: model asks for search('weather in Paris')

loop-breaker stopped [toy-agent]: search was called 5 times with near-identical arguments in the last 7 steps and got the same result each time
  usage    6 steps run | 0.0s | 9,905 tokens | $0.0327
  limits   max_steps=25, max_tokens=60000, loop_threshold=5, loop_window=20, similarity=0.85
  blocked  search {"query": "weather in Paris"}
  last steps
    #1   search {"query": "weather in Paris"}   -> no results
    #2   search {"query": "Paris weather forecast"}   -> no results
    #3   search {"query": "Weather in Paris"}   -> no results
    #4   search {"query": "paris weather today"}   -> no results
    #5   search {"query": "weather in Paris?"}   -> no results
    #6   search {"query": "weather in paris"}   -> no results
  most repeated calls
    5x  search {"query": "weather in Paris"}
```

<!-- demo.gif: record with vhs demo.tape -->

The toy agent in `loop-breaker demo` is scripted (no API key, no network). The 7th call never ran: it was the 5th near-identical search that came back empty.

## Quickstart

```bash
pip install loop-breaker        # Python 3.10+, no dependencies
loop-breaker demo
```

From a clone: `pip install -e .` instead of the first line.

In your own agent loop, call `breaker.step()` before each tool call, `breaker.record_result()` after it, and `breaker.record_usage()` after each model call. Or wrap your tools with `@breaker.guard`, which does the first two for you:

```python
from loop_breaker import Breaker, BreakerTripped

breaker = Breaker(max_steps=50, max_seconds=300, max_tokens=200_000)

@breaker.guard                      # every call goes through breaker.step()
def search(query: str) -> str:
    return "no results"

try:
    while True:                     # an agent that never gives up
        breaker.record_usage(input_tokens=1200, output_tokens=40)
        search("latest Python release")
except BreakerTripped as stop:
    print(stop)                     # what happened, in plain text
    log = stop.report.to_dict()     # or as a dict for your logs
```

```text
loop-breaker stopped [agent]: search was called 5 times with the same arguments in the last 5 steps and got the same result each time
  usage    4 steps run | 0.0s | 6,200 tokens | cost unknown
  limits   max_steps=50, max_seconds=300, max_tokens=200000, loop_threshold=5, loop_window=20, similarity=0.85
  blocked  search {"query": "latest Python release"}
  last steps
    #1   search {"query": "latest Python release"}   -> no results
    #2   search {"query": "latest Python release"}   -> no results
    #3   search {"query": "latest Python release"}   -> no results
    #4   search {"query": "latest Python release"}   -> no results
  most repeated calls
    5x  search {"query": "latest Python release"}
```

`BreakerTripped` has two subclasses: `LoopDetected` (`reason` is `"repeat"` or `"no_progress"`) and `BudgetExceeded` (`"steps"`, `"time"`, `"tokens"` or `"cost"`).

A Breaker tracks one run. `with breaker:` starts a new run (it resets a breaker that has been used), and so does `breaker.new_run()`. `breaker.fresh()` gives you an untouched copy with the same limits, for runs that happen at the same time.

## Framework adapters

Each adapter is a small file on top of the framework's own public hook API, and is tested in CI against the real package with a stub model (no API calls). Install the extra you need.

**LangGraph** (`pip install "loop-breaker[langgraph]"`): a LangChain callback handler, so it works for any graph or runnable, sync or async. It resets the breaker when a new top-level run starts, so one callback can serve runs one after another; give runs that overlap a callback each (`LoopBreakerCallback(breaker.fresh())`).

```python
from loop_breaker import Breaker
from loop_breaker.langgraph import LoopBreakerCallback

breaker = Breaker(max_steps=40, max_tokens=200_000)
graph.invoke(inputs, config={"callbacks": [LoopBreakerCallback(breaker)]})   # raises LoopDetected / BudgetExceeded
```

**OpenAI Agents SDK** (`pip install "loop-breaker[openai-agents]"`): run hooks. The SDK wraps errors raised in hooks in its own `UserError`, so use `find_trip` to get ours back. The hooks reset the breaker when a new run starts; overlapping runs need a hooks object each.

```python
from agents import Runner
from loop_breaker import Breaker, find_trip
from loop_breaker.openai_agents import LoopBreakerHooks

breaker = Breaker(max_steps=40, max_cost_usd=2.0, price_per_mtok=(1.25, 10.0))
try:
    result = await Runner.run(agent, "...", hooks=LoopBreakerHooks(breaker))
except Exception as exc:
    trip = find_trip(exc)
    if trip is None:
        raise
    print(trip.report)
```

**Pydantic AI** (`pip install "loop-breaker[pydantic-ai]"`): a capability. Our exceptions come out of `agent.run()` unchanged. The breaker you pass is a template: each run of the agent, including runs at the same time, gets its own copy, so an agent defined once at module level is fine. `cap.last_breaker` is the copy the latest run used.

```python
from pydantic_ai import Agent
from loop_breaker import Breaker
from loop_breaker.pydantic_ai import LoopBreakerCapability

cap = LoopBreakerCapability(Breaker(max_seconds=120))
agent = Agent(model, capabilities=[cap])
```

**CrewAI** (`pip install "loop-breaker[crewai]"`): execution hooks, registered while the `with` block is open. CrewAI swallows hook errors other than its own `HookAborted`, so the adapter blocks the looping tool call and then aborts the run at the next model call. Entering `guard()` resets a used breaker; use one block per kickoff.

```python
from loop_breaker import Breaker, find_trip
from loop_breaker.crewai import guard

breaker = Breaker(max_steps=30, max_seconds=600)
with guard(breaker):
    try:
        crew.kickoff()
    except Exception as exc:
        print(find_trip(exc) or exc)
```

Each adapter takes `reset_each_run=False` (Pydantic AI: `per_run=False`; CrewAI: `guard(breaker, reset=False)`) if you want one budget across several runs.

Tested versions (exact pins in [`ci/tested-versions.txt`](ci/tested-versions.txt); CI also runs the newest allowed versions): langgraph 1.2.24 with langchain-core 1.8.5 (and LangChain 1.5.2's `create_agent`), openai-agents 0.26.1, pydantic-ai-slim 2.77.0, crewai 1.15.47.

Planned, not shipped: Agno, smolagents, AutoGen, Google ADK. Until then, `@breaker.guard` on your tool functions plus `record_usage()` after model calls works with anything.

## What the frameworks already have, and what this adds

Use the built-in limits; they're good. loop-breaker is for what they don't cover, and for getting the same limits and the same report everywhere.

| Framework | Built in (checked in the installed source) | loop-breaker adds |
|---|---|---|
| LangGraph 1.2 | `recursion_limit` (default is now 10,007 supersteps); LangChain's `create_agent` has model- and tool-call-limit middleware | repeat and no-progress detection, token/cost/time budgets, the report |
| OpenAI Agents SDK 0.26 | `max_turns` (default 10) | repeat and no-progress detection, token/cost/time budgets, the report |
| Pydantic AI 2.77 | `UsageLimits`: requests (default 50), tool calls, tokens, cost | repeat and no-progress detection, wall-clock limit, the report |
| CrewAI 1.15 | `max_iter` (default 25), `max_execution_time`, `max_rpm`; after 5 identical calls in a row with the same result it stops the agent's tool calls and lets it answer with what it has | repeats across a window (not only back-to-back) and with near-identical args, token and cost budgets, stopping the whole run, the report |

The other differences: one exception type and one report across frameworks, near-identical matching (case, spacing, key order, punctuation), and a breaker that stays tripped, so a framework that catches the first exception is stopped at its next model or tool call.

[loopbuster](https://github.com/liuchunwei732-cmyk/loopbuster) is a similar project with more detection strategies (cycles, output stagnation, adaptive thresholds), a Redis backend and a dashboard. loop-breaker is smaller: it raises through each framework's own hook API instead of returning a decision you check, and its adapters are tested against the current releases.

## Replay a recorded run

Want to know where your limits would have stopped a past run? Replay it. Exit code 2 means it would have tripped, 0 means it wouldn't, 1 means the file couldn't be read (not JSONL, bad numbers, nothing to replay). `--example` replays a bundled Claude Code run that keeps re-running a failing test; the Edit calls in it don't trip first because their result changed once ("updated", then "not found").

```text
$ loop-breaker replay --example --max-seconds 600
replayed claude trace: 18 tool calls in file
would have stopped before tool call 12 of 18
loop-breaker stopped [example]: Bash was called 5 times with the same arguments in the last 9 steps and got the same result each time
  usage    11 steps run | 161.0s | 36,630 tokens | cost unknown
  limits   max_seconds=600, loop_threshold=5, loop_window=20, similarity=0.85
  blocked  Bash {"command": "npm test -- cart", "description": "Run cart tests"}
  last steps
    #2   Grep {"path": "/work/shop-api/src", "pattern": "applyDiscount"}   -> src/cart.js:14: export function apply...
    #3   Edit {"file_path": "/work/shop-api/src/cart.js", "new_string": "return a...   -> The file /work/shop-api/src/cart.js h...
    #4   Bash {"command": "npm test -- cart", "description": "Run cart tests"}   -> FAIL tests/cart.test.js ● cart total ...
    #5   Edit {"file_path": "/work/shop-api/src/cart.js", "new_string": "return a...   -> <tool_use_error>String to replace not...
    #6   Bash {"command": "npm test -- cart", "description": "Run cart tests"}   -> FAIL tests/cart.test.js ● cart total ...
    #7   Edit {"file_path": "/work/shop-api/src/cart.js", "new_string": "return a...   -> <tool_use_error>String to replace not...
    #8   Bash {"command": "npm test -- cart", "description": "Run cart tests"}   -> FAIL tests/cart.test.js ● cart total ...
    #9   Edit {"file_path": "/work/shop-api/src/cart.js", "new_string": "return a...   -> <tool_use_error>String to replace not...
    #10  Bash {"command": "npm test -- cart", "description": "Run cart tests"}   -> FAIL tests/cart.test.js ● cart total ...
    #11  Edit {"file_path": "/work/shop-api/src/cart.js", "new_string": "return a...   -> <tool_use_error>String to replace not...
  most repeated calls
    5x  Edit {"file_path": "/work/shop-api/src/cart.js", "new_string": "return a...
    5x  Bash {"command": "npm test -- cart", "description": "Run cart tests"}
```

Formats (auto-detected, or `--format`):

- Claude Code / Claude Agent SDK `stream-json` output: `claude -p "..." --output-format stream-json --verbose > run.jsonl`. Message shapes are from the [Agent SDK reference](https://code.claude.com/docs/en/agent-sdk/typescript); usage is counted once per message id, as the [cost-tracking guide](https://code.claude.com/docs/en/agent-sdk/cost-tracking) says.
- A generic JSONL trace you can write from anything: `{"tool": "search", "args": {...}, "result": "...", "input_tokens": 120, "output_tokens": 30, "cost": 0.001, "t": 12.5}`. Only `tool` is required; a line with no `tool` but with tokens or cost is a model call.

All the limits below are available as flags (`loop-breaker replay --help`), plus `--json`.

## How it works

- `step(tool, args)` normalises the arguments (sorted keys, JSON strings parsed, floats rounded, `ignore_arg_keys` dropped) and hashes them.
- It compares the call with the last `loop_window` calls to the same tool. Two calls match if their hashes are equal, or if all of these hold:
  - every number is the same, including digit runs inside strings, so `?page=2` and `?page=3`, `"page": "2"` and `"page": "3"`, or `id-123` and `id-124` never match (`1` and `1.0` are different calls too);
  - the character-trigram similarity of the arguments is at least `similarity`, with prose compared case- and punctuation-blind (single tokens such as paths keep their case, so `src/Config.py` and `src/config.py` differ);
  - no word was swapped for a different one: `figures`/`figure` or `corporation`/`corp` match, `country = 'FR'`/`'DE'` don't.
- When `loop_threshold` matching calls are in the window, the call is blocked with `LoopDetected`, unless the results recorded for those calls differ. A poll whose answer is still changing (`queued`, `running`, `running`, `done`) is not a loop. A poll that got the same answer 4 times is stopped before the 5th. Without results (no `record_result`, or several calls fired in one model message), only the arguments are compared.
- With `no_progress_steps=N`, it also stops after N steps in a row whose result had been seen before (or, if you don't record results, whose call had been seen before).
- `record_usage()` adds tokens and cost (yours, or from `price_per_mtok`) and checks those budgets. Wall time is checked on every event.
- Once tripped, every later `step`, `check` and `record_usage` raises the same exception, until a new run starts.
- No dependencies, no network calls, no telemetry. Thread-safe.

### Why the default is 5

`tests/realistic_traces.py` has 14 traces of normal agent work (polling a job, paging by URL, string page numbers and cursors, SQL per country, sibling and case-different files, refining a search, retrying a flaky request, edit-and-test cycles) and 6 loops (identical and rephrased searches with the same empty result, an edit/read cycle, a failing test re-run, 6 identical calls in one message, a poll that never changes). With the other settings at their defaults (`python tests/realistic_traces.py`):

| loop_threshold | normal traces stopped (false positives) | loops caught | avg calls before a loop is stopped |
|---|---|---|---|
| 3 | 2 of 14 | 6 of 6 | 2.3 |
| 4 | 1 of 14 | 6 of 6 | 3.5 |
| 5 (default) | 0 of 14 | 6 of 6 | 4.7 |
| 6 | 0 of 14 | 6 of 6 | 5.8 |

At 4, a poll that says "running" three times and then "done" is stopped before the 4th poll; at 3, so is the third try of a request that failed twice with a 503. These are hand-written traces, not a benchmark of real agents.

## Settings

| Argument | Default | Meaning |
|---|---|---|
| `max_steps` | off | tool calls allowed; the next one is blocked |
| `max_seconds` | off | wall time from the first event (or `with breaker:`) |
| `max_tokens` | off | input + output tokens |
| `max_cost_usd` | off | spend; needs costs from `record_usage(cost=)`, the adapter, or `price_per_mtok` |
| `loop_window` | 20 | recent calls compared |
| `loop_threshold` | 5 | matching calls in the window that count as a loop (`None` = off) |
| `similarity` | 0.85 | 0-1; `1.0` = exact matches only |
| `no_progress_steps` | off | stop after N steps with nothing new |
| `exclude_tools` | none | tools never treated as loops (`sleep`, long polls) |
| `ignore_arg_keys` | none | argument keys to ignore when comparing (request ids, timestamps) |
| `price_per_mtok` | none | `(input_usd, output_usd)` per million tokens |

## Limits

- It checks at events: before a tool call, before and after a model call. It can't interrupt a single call that hangs. A stalled stream like the ones in [claude-code#26224](https://github.com/anthropics/claude-code/issues/26224) and [claude-code#46987](https://github.com/anthropics/claude-code/issues/46987) needs a client-side timeout, not this.
- Token and cost budgets are checked after the model call that crossed them, so a run can go over by one call's worth.
- Polling: a poll that got the same answer 4 times looks exactly like a loop and the 5th is stopped. If your jobs run longer than that, put the status tool in `exclude_tools` (then only `max_steps` and the budgets apply to it) or return something that changes, such as elapsed time.
- Results that change every time (a timestamp or request id in the output) hide a loop from repeat detection, and so does one changed result anywhere in the window: a call that got a different answer once and then sticks is only stopped once that answer is more than `loop_window` steps back. The step, time, token and cost budgets still apply.
- The similarity measure is cheap string matching, not semantics. "weather in Paris" and "what's the forecast for Paris" don't match. Code edits that differ only in whitespace or case inside a sentence do match.
- Cost is only known if something reports it. Pydantic AI reports a best-effort cost per response; for the other adapters set `price_per_mtok` or the report says "cost unknown" and `max_cost_usd` never fires.
- If a framework catches our exception, the breaker stays tripped and the run stops at the next model or tool call instead (LangGraph `ToolNode(handle_tool_errors=True)`, CrewAI's blocked tool call). LangGraph and Pydantic AI hand you our exception as is; the OpenAI Agents SDK and CrewAI wrap it in their own, so use `find_trip(exc)` or `breaker.tripped` (Pydantic AI: `cap.last_breaker`). `find_trip` also follows `__context__`, so an error raised while handling a trip is traced back to it.
- Runs that overlap need their own breaker in LangGraph, the OpenAI Agents SDK and CrewAI (Pydantic AI does this for you). CrewAI hooks are global to the process while `guard()` is open.
- OpenAI Agents SDK: hosted tools (web search, file search, code interpreter) don't fire `on_tool_start`, and `Agent.as_tool` sub-runs don't get the parent's hooks, so the breaker doesn't see those calls (their model calls in the main run still count).
- The adapters are tested with stub models, not live APIs. Framework APIs change; the CI job against the newest allowed versions is there to catch that.
- `crewai` and `openai-agents` currently need different major versions of `openai`, so their extras can't be installed together.
- Replay: Claude Code's per-message `output_tokens` is a placeholder per the cost-tracking guide, so replayed token totals undercount output; `total_cost_usd` only arrives at the end of the run. Claude Code's on-disk session transcripts (`~/.claude/projects/...`) look similar but their format isn't documented; they may or may not replay correctly.

## Licence

MIT. See [LICENSE](LICENSE).
