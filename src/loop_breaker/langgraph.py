"""LangGraph / LangChain adapter: a callback handler.

    from loop_breaker import Breaker
    from loop_breaker.langgraph import LoopBreakerCallback

    breaker = Breaker(max_steps=40, max_tokens=200_000)
    graph.invoke(inputs, config={"callbacks": [LoopBreakerCallback(breaker)]})

Works for any LangGraph graph (prebuilt agents or your own StateGraph with
ToolNode) and plain LangChain runnables, sync or async.

API this relies on (checked against langchain-core 1.8.5 / langgraph 1.2.24):
- BaseCallbackHandler.on_tool_start(serialized, input_str, *, run_id, inputs, ...),
  on_tool_end, on_tool_error, on_chat_model_start, on_llm_start, on_llm_end
  https://reference.langchain.com/python/langchain-core/callbacks/base/BaseCallbackHandler
- ``raise_error = True`` makes the callback manager re-raise our exception
  instead of logging it.
  https://reference.langchain.com/python/langchain-core/callbacks/base/BaseCallbackHandler/raise_error
  (the behaviour itself is only documented in the source:
  langchain_core/callbacks/manager.py, handle_event)
- Token counts come from AIMessage.usage_metadata (input_tokens / output_tokens),
  read from the installed source (langchain_core/messages/ai.py); older
  integrations put OpenAI-style counts in llm_output["token_usage"].
- Callbacks go in ``config={"callbacks": [...]}``, the same config dict that
  carries ``recursion_limit``:
  https://docs.langchain.com/oss/python/langgraph/errors/GRAPH_RECURSION_LIMIT

ToolNode re-raises errors that aren't tool-invocation errors by default, so
the breaker's exception reaches your code. If you set
``handle_tool_errors=True`` ToolNode turns it into a ToolMessage instead; the
breaker stays tripped and the next model call raises it again.
"""

from __future__ import annotations

import threading
from typing import Any
from uuid import UUID

try:
    from langchain_core.callbacks import BaseCallbackHandler
except ImportError as e:  # pragma: no cover - depends on what's installed
    raise ImportError(
        "loop_breaker.langgraph needs langchain-core>=1.8. Install it with: pip install 'loop-breaker[langgraph]'"
    ) from e

from .core import Breaker, Step

__all__ = ["LoopBreakerCallback"]


def _usage_from_result(response: Any) -> tuple[int | None, int | None]:
    """Sum input/output tokens over every generation in an LLMResult."""
    tin = tout = 0
    found = False
    for gen_list in getattr(response, "generations", None) or []:
        for gen in gen_list:
            msg = getattr(gen, "message", None)
            meta = getattr(msg, "usage_metadata", None) if msg is not None else None
            if meta:
                tin += int(meta.get("input_tokens", 0) or 0)
                tout += int(meta.get("output_tokens", 0) or 0)
                found = True
    if not found:
        # Older/plain LLMs report through llm_output["token_usage"] (OpenAI naming).
        out = getattr(response, "llm_output", None) or {}
        usage = out.get("token_usage") or out.get("usage") or {}
        if isinstance(usage, dict) and usage:
            tin = int(usage.get("prompt_tokens", usage.get("input_tokens", 0)) or 0)
            tout = int(usage.get("completion_tokens", usage.get("output_tokens", 0)) or 0)
            found = True
    return (tin, tout) if found else (None, None)


class LoopBreakerCallback(BaseCallbackHandler):
    """Feeds every tool call and model call in a LangChain/LangGraph run to a Breaker.

    The breaker is reset when a new top-level run starts (``invoke``,
    ``ainvoke``, ``stream``...), so one callback can be reused for runs one
    after another. Runs going at the same time need a callback and a breaker
    each (``breaker.fresh()``). Pass ``reset_each_run=False`` to keep one
    budget across several runs.
    """

    raise_error = True  # re-raise instead of logging
    run_inline = True  # run in the caller's thread/loop so the raise reaches the run

    def __init__(self, breaker: Breaker, *, reset_each_run: bool = True) -> None:
        super().__init__()
        self.breaker = breaker
        self.reset_each_run = reset_each_run
        self._steps: dict[UUID, Step] = {}
        self._roots: set[UUID] = set()
        self._lock = threading.Lock()

    # run boundaries ----------------------------------------------------------

    def on_chain_start(self, serialized: Any, inputs: Any, *, run_id: UUID, parent_run_id: UUID | None = None, **kwargs: Any) -> None:
        if parent_run_id is not None:
            return
        with self._lock:
            first = not self._roots
            self._roots.add(run_id)
        if first and self.reset_each_run:
            self.breaker.new_run()

    def _root_done(self, run_id: UUID, parent_run_id: UUID | None) -> None:
        if parent_run_id is None:
            with self._lock:
                self._roots.discard(run_id)

    def on_chain_end(self, outputs: Any, *, run_id: UUID, parent_run_id: UUID | None = None, **kwargs: Any) -> None:
        self._root_done(run_id, parent_run_id)

    def on_chain_error(self, error: BaseException, *, run_id: UUID, parent_run_id: UUID | None = None, **kwargs: Any) -> None:
        self._root_done(run_id, parent_run_id)

    # model calls -----------------------------------------------------------

    def on_chat_model_start(self, serialized: Any, messages: Any, *, run_id: UUID, **kwargs: Any) -> None:
        self.breaker.check()

    def on_llm_start(self, serialized: Any, prompts: Any, *, run_id: UUID, **kwargs: Any) -> None:
        self.breaker.check()

    def on_llm_end(self, response: Any, *, run_id: UUID, **kwargs: Any) -> None:
        tin, tout = _usage_from_result(response)
        if tin is None and tout is None:
            self.breaker.check()
            return
        self.breaker.record_usage(input_tokens=tin, output_tokens=tout)

    # tool calls ------------------------------------------------------------

    def on_tool_start(
        self,
        serialized: dict[str, Any] | None,
        input_str: str,
        *,
        run_id: UUID,
        inputs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        name = kwargs.get("name") or (serialized or {}).get("name") or "tool"
        args = inputs if inputs is not None else input_str
        step = self.breaker.step(name, args)
        with self._lock:
            self._steps[run_id] = step

    def on_tool_end(self, output: Any, *, run_id: UUID, **kwargs: Any) -> None:
        with self._lock:
            step = self._steps.pop(run_id, None)
        if step is not None:
            # ToolNode returns a ToolMessage; compare its content, not its id.
            self.breaker.record_result(getattr(output, "content", output), step)

    def on_tool_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        with self._lock:
            step = self._steps.pop(run_id, None)
        if step is not None:
            self.breaker.record_result(f"error: {type(error).__name__}: {error}", step)
