"""LangGraph adapter against the real langgraph + langchain-core packages.

The model is a stub chat model; nothing talks to an API.
"""

import asyncio
import itertools

import pytest

pytest.importorskip("langgraph")
pytest.importorskip("langchain_core")

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel  # noqa: E402
from langchain_core.messages import AIMessage  # noqa: E402
from langchain_core.tools import tool  # noqa: E402
from langgraph.graph import START, MessagesState, StateGraph  # noqa: E402
from langgraph.prebuilt import ToolNode, tools_condition  # noqa: E402

from loop_breaker import Breaker, BudgetExceeded, LoopDetected  # noqa: E402
from loop_breaker.langgraph import LoopBreakerCallback  # noqa: E402

TOOL_RUNS = []


@tool
def search(query: str) -> str:
    """Search the web."""
    TOOL_RUNS.append(query)
    return "no results"


def tool_call(i, query):
    return AIMessage(
        content="",
        tool_calls=[{"name": "search", "args": {"query": query}, "id": f"call_{i}"}],
        usage_metadata={"input_tokens": 100, "output_tokens": 10, "total_tokens": 110},
    )


def looping_messages():
    for i in itertools.count():
        yield tool_call(i, "weather in Paris")


def finishing_messages():
    yield tool_call(0, "weather in Paris")
    yield tool_call(1, "weather in Lyon")
    yield AIMessage(content="Sunny in both.", usage_metadata={"input_tokens": 100, "output_tokens": 5, "total_tokens": 105})


def build_graph(messages, handle_tool_errors=None):
    model = GenericFakeChatModel(messages=messages)

    def agent(state):
        return {"messages": [model.invoke(state["messages"])]}

    tools = ToolNode([search]) if handle_tool_errors is None else ToolNode([search], handle_tool_errors=handle_tool_errors)
    g = StateGraph(MessagesState)
    g.add_node("agent", agent)
    g.add_node("tools", tools)
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", tools_condition)
    g.add_edge("tools", "agent")
    return g.compile()


@pytest.fixture(autouse=True)
def _clear():
    TOOL_RUNS.clear()


def test_looping_graph_is_stopped():
    breaker = Breaker(on_loop="stop")
    app = build_graph(looping_messages())
    with pytest.raises(LoopDetected) as ei:
        app.invoke({"messages": [("user", "weather?")]}, config={"callbacks": [LoopBreakerCallback(breaker)]})
    r = ei.value.report
    assert r.steps == 5 and r.blocked.tool == "search"
    assert TOOL_RUNS == ["weather in Paris"] * 5  # the 6th call never ran
    assert r.input_tokens == 600 and r.output_tokens == 60  # 6 model calls
    assert r.recent[0].result == "no results"


def test_looping_graph_is_stopped_async():
    breaker = Breaker(on_loop="stop", loop_threshold=3)
    app = build_graph(looping_messages())

    async def run():
        await app.ainvoke({"messages": [("user", "weather?")]}, config={"callbacks": [LoopBreakerCallback(breaker)]})

    with pytest.raises(LoopDetected):
        asyncio.run(run())
    assert len(TOOL_RUNS) == 2


def test_token_budget():
    breaker = Breaker(max_tokens=300, loop_threshold=None)
    app = build_graph(looping_messages())
    with pytest.raises(BudgetExceeded) as ei:
        app.invoke({"messages": [("user", "weather?")]}, config={"callbacks": [LoopBreakerCallback(breaker)]})
    assert ei.value.reason == "tokens" and ei.value.report.tokens == 330


def test_finishing_graph_is_untouched():
    cb = LoopBreakerCallback(Breaker(max_steps=10))
    app = build_graph(finishing_messages())
    out = app.invoke({"messages": [("user", "weather?")]}, config={"callbacks": [cb]})
    assert out["messages"][-1].content == "Sunny in both."
    assert cb.last_breaker.tripped is None and cb.last_breaker.steps == 2
    assert cb.breaker.steps == 0  # the breaker you pass is a template


def test_still_stops_when_toolnode_swallows_errors():
    # handle_tool_errors=True turns every tool exception into a ToolMessage.
    # The breaker stays tripped, so the next model call raises.
    breaker = Breaker(on_loop="stop", loop_threshold=3)
    app = build_graph(looping_messages(), handle_tool_errors=True)
    with pytest.raises(LoopDetected):
        app.invoke({"messages": [("user", "weather?")]}, config={"callbacks": [LoopBreakerCallback(breaker)]})
    assert len(TOOL_RUNS) == 2


def test_reused_callback_resets_between_runs():
    breaker = Breaker(max_steps=3)
    cb = LoopBreakerCallback(breaker)
    for _ in range(3):  # 2 tool calls per run; max_steps=3 is per run
        out = build_graph(finishing_messages()).invoke({"messages": [("user", "q")]}, config={"callbacks": [cb]})
        assert out["messages"][-1].content == "Sunny in both."
        assert cb.last_breaker.steps == 2 and cb.last_breaker.tripped is None


def test_per_run_false_keeps_one_budget():
    breaker = Breaker(max_steps=3)
    cb = LoopBreakerCallback(breaker, per_run=False)
    build_graph(finishing_messages()).invoke({"messages": [("user", "q")]}, config={"callbacks": [cb]})
    with pytest.raises(BudgetExceeded):
        build_graph(finishing_messages()).invoke({"messages": [("user", "q")]}, config={"callbacks": [cb]})


def test_concurrent_runs_on_one_callback_are_isolated():
    import asyncio

    cb = LoopBreakerCallback(Breaker(max_steps=3))

    async def go():
        return await asyncio.gather(
            *[build_graph(finishing_messages()).ainvoke({"messages": [("user", "q")]}, config={"callbacks": [cb]}) for _ in range(4)]
        )

    outs = asyncio.run(go())  # 8 tool calls in total, 2 per run: fine per run
    assert all(o["messages"][-1].content == "Sunny in both." for o in outs)
    assert cb._runs.active() == 0  # nothing left behind once the runs end


def test_default_warns_once_and_the_step_limit_stops_the_loop():
    # The default: loop detection warns, a hard limit stops the run.
    seen = []
    cb = LoopBreakerCallback(Breaker(max_steps=12, on_warning=seen.append))
    app = build_graph(looping_messages())
    with pytest.raises(BudgetExceeded) as ei:
        app.invoke({"messages": [("user", "weather?")]}, config={"callbacks": [cb]})
    assert ei.value.reason == "steps"
    assert TOOL_RUNS == ["weather in Paris"] * 12
    assert [(w.kind, w.step.index) for w in seen] == [("repeat", 6)]
    assert cb.last_breaker.warnings == seen  # the per-run copy keeps them
    assert ei.value.report.warnings == [str(seen[0])]


def test_langchain_does_not_log_our_own_trips_as_callback_errors(caplog):
    # review6 Low 3: with raise_error=True, langchain-core logs "Error in
    # LoopBreakerCallback.on_tool_start callback: ..." and then re-raises.
    # The adapter's logging filter drops that line for our own exceptions
    # (sync and async), and only for those.
    def run_sync():
        build_graph(looping_messages()).invoke(
            {"messages": [("user", "weather?")]}, config={"callbacks": [LoopBreakerCallback(Breaker(max_steps=3))]}
        )

    def run_async():
        asyncio.run(build_graph(looping_messages()).ainvoke(
            {"messages": [("user", "weather?")]}, config={"callbacks": [LoopBreakerCallback(Breaker(on_loop="stop", loop_threshold=3))]}
        ))

    for run, exc in ((run_sync, BudgetExceeded), (run_async, LoopDetected)):
        caplog.clear()
        with caplog.at_level("WARNING", logger="langchain_core.callbacks.manager"), pytest.raises(exc):
            run()
        assert [r for r in caplog.records if r.name == "langchain_core.callbacks.manager"] == []

    # Anything else a callback raises (here: the user's own on_warning) is
    # still logged by LangChain.
    class Mine(Exception):
        pass

    def on_warning(w):
        raise Mine("stop here")

    caplog.clear()
    with caplog.at_level("WARNING", logger="langchain_core.callbacks.manager"), pytest.raises(Mine):
        build_graph(looping_messages()).invoke(
            {"messages": [("user", "weather?")]},
            config={"callbacks": [LoopBreakerCallback(Breaker(max_steps=20, on_warning=on_warning))]},
        )
    assert any("Mine(" in r.getMessage() for r in caplog.records if r.name == "langchain_core.callbacks.manager")


def test_log_filter_checks_the_handler_and_the_exception():
    # Only our own handler's own trips are dropped: the same message from
    # another handler, or our handler raising something else, is kept.
    import logging

    from loop_breaker.langgraph import _DropOurTrips

    LoopBreakerCallback(Breaker())  # registers the handler name
    f = _DropOurTrips()

    def rec(handler, text):
        return logging.LogRecord("langchain_core.callbacks.manager", logging.WARNING, __file__, 1,
                                 "Error in %s.%s callback: %s", (handler, "on_tool_start", text), None)

    assert not f.filter(rec("LoopBreakerCallback", "LoopDetected('x')"))
    assert not f.filter(rec("LoopBreakerCallback", "BudgetExceeded('x')"))
    assert f.filter(rec("OtherHandler", "LoopDetected('x')"))
    assert f.filter(rec("LoopBreakerCallback", "RuntimeError('boom')"))
