"""Independent review: LangGraph adapter, adversarial cases (real langgraph, stub model)."""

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
from langgraph.types import RetryPolicy  # noqa: E402

from loop_breaker import Breaker, BudgetExceeded, LoopDetected, find_trip  # noqa: E402
from loop_breaker.langgraph import LoopBreakerCallback  # noqa: E402

RUNS = []


@tool
def search(query: str) -> str:
    """Search the web."""
    RUNS.append(query)
    return "no results"


@tool
async def asearch(query: str) -> str:
    """Search the web (async tool)."""
    RUNS.append(query)
    return "no results"


@tool
def job_status(job_id: str) -> str:
    """Check a job."""
    RUNS.append(job_id)
    return ["queued", "running", "running", "running", "done"][min(len(RUNS) - 1, 4)]


def msg(i, calls):
    return AIMessage(
        content="",
        tool_calls=[{"name": n, "args": a, "id": f"c{i}_{k}"} for k, (n, a) in enumerate(calls)],
        usage_metadata={"input_tokens": 10, "output_tokens": 1, "total_tokens": 11},
    )


def build(messages, tools, retry=None, handle_tool_errors=None):
    model = GenericFakeChatModel(messages=messages)

    def agent(state):
        return {"messages": [model.invoke(state["messages"])]}

    tn = ToolNode(tools) if handle_tool_errors is None else ToolNode(tools, handle_tool_errors=handle_tool_errors)
    g = StateGraph(MessagesState)
    g.add_node("agent", agent, retry_policy=retry) if retry else g.add_node("agent", agent)
    g.add_node("tools", tn)
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", tools_condition)
    g.add_edge("tools", "agent")
    return g.compile()


@pytest.fixture(autouse=True)
def _clear():
    RUNS.clear()


def test_parallel_identical_tool_calls_in_one_message_are_stopped():
    breaker = Breaker(on_loop="stop", loop_threshold=4)  # builder: default is now 5
    msgs = iter([msg(0, [("search", {"query": "paris"})] * 6)])
    app = build(msgs, [search])
    with pytest.raises(LoopDetected):
        app.invoke({"messages": [("user", "q")]}, config={"callbacks": [LoopBreakerCallback(breaker)]})
    assert len(RUNS) == 3


def test_async_tool_in_async_graph_is_stopped():
    breaker = Breaker(on_loop="stop", loop_threshold=4)  # builder: default is now 5
    app = build((msg(i, [("asearch", {"query": "x"})]) for i in itertools.count()), [asearch])

    async def go():
        await app.ainvoke({"messages": [("user", "q")]}, config={"callbacks": [LoopBreakerCallback(breaker)]})

    with pytest.raises(LoopDetected):
        asyncio.run(go())
    assert len(RUNS) == 3


def test_stream_mode_is_stopped_too():
    breaker = Breaker(max_steps=2, loop_threshold=None)
    app = build((msg(i, [("search", {"query": f"q{i}"})]) for i in itertools.count()), [search])
    with pytest.raises(BudgetExceeded):
        for _ in app.stream({"messages": [("user", "q")]}, config={"callbacks": [LoopBreakerCallback(breaker)]}):
            pass
    assert RUNS == ["q0", "q1"]


def test_node_retry_policy_does_not_defeat_the_stop():
    breaker = Breaker(max_tokens=25, loop_threshold=None)
    app = build(
        (msg(i, [("search", {"query": f"q{i}"})]) for i in itertools.count()),
        [search],
        retry=RetryPolicy(max_attempts=3, initial_interval=0.01, retry_on=Exception),
    )
    with pytest.raises(BudgetExceeded):
        app.invoke({"messages": [("user", "q")]}, config={"callbacks": [LoopBreakerCallback(breaker)]})
    assert len(RUNS) <= 3


def test_handle_tool_errors_callable_still_stops():
    breaker = Breaker(on_loop="stop", loop_threshold=3)
    app = build((msg(i, [("search", {"query": "x"})]) for i in itertools.count()), [search], handle_tool_errors=lambda e: "oops")
    with pytest.raises(LoopDetected):
        app.invoke({"messages": [("user", "q")]}, config={"callbacks": [LoopBreakerCallback(breaker)]})


def test_fp_polling_tool_in_a_real_graph():
    breaker = Breaker()
    script = [msg(i, [("job_status", {"job_id": "j1"})]) for i in range(5)] + [AIMessage(content="done")]
    app = build(iter(script), [job_status])
    out = app.invoke({"messages": [("user", "q")]}, config={"callbacks": [LoopBreakerCallback(breaker)]})
    assert out["messages"][-1].content == "done"


def test_create_agent_from_langchain_is_stopped():
    agents = pytest.importorskip("langchain.agents")
    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel as Fake

    class ToolFake(Fake):
        def bind_tools(self, tools, **kw):
            return self

    breaker = Breaker(on_loop="stop", loop_threshold=4)  # builder: default is now 5
    agent = agents.create_agent(ToolFake(messages=(msg(i, [("search", {"query": "x"})]) for i in itertools.count())), tools=[search])
    with pytest.raises(LoopDetected):
        agent.invoke({"messages": [("user", "q")]}, config={"callbacks": [LoopBreakerCallback(breaker)]})
    assert len(RUNS) == 3
