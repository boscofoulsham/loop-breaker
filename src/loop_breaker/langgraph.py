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
- ``raise_error = True`` makes the callback manager re-raise our exception.
  It still logs it first, at WARNING on ``langchain_core.callbacks.manager``
  ("Error in LoopBreakerCallback.on_tool_start callback: ..."), then
  re-raises. This module adds a logging filter that drops that one line for
  our own BudgetExceeded / LoopDetected (the exception itself still reaches
  your code); anything else a callback raises is logged as before.
  https://reference.langchain.com/python/langchain-core/callbacks/base/BaseCallbackHandler/raise_error
  (the behaviour itself is only documented in the source:
  langchain_core/callbacks/manager.py, handle_event and
  _ahandle_event_for_handler, langchain-core 1.8.5)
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

import logging
import threading
from typing import Any
from uuid import UUID

try:
    from langchain_core.callbacks import BaseCallbackHandler
except ImportError as e:  # pragma: no cover - depends on what's installed
    raise ImportError(
        "loop_breaker.langgraph needs langchain-core>=1.8. Install it with: pip install 'loop-breaker[langgraph]'"
    ) from e

from ._runs import PerRun
from .core import Breaker, Step

__all__ = ["LoopBreakerCallback"]

# Class names of LoopBreakerCallback and its subclasses (the log record only
# carries the handler's class name and the exception's repr).
_HANDLER_NAMES: set[str] = set()
_OUR_EXCEPTIONS = ("BudgetExceeded(", "LoopDetected(")


class _DropOurTrips(logging.Filter):
    """Drop LangChain's "Error in <handler>.<event> callback: <exc>" line when
    the handler is ours and the exception is our own trip, which LangChain
    re-raises straight after logging it (raise_error=True)."""

    def filter(self, record: logging.LogRecord) -> bool:
        args = record.args
        return not (
            record.msg == "Error in %s.%s callback: %s"
            and isinstance(args, tuple)
            and len(args) == 3
            and args[0] in _HANDLER_NAMES
            and isinstance(args[2], str)
            and args[2].startswith(_OUR_EXCEPTIONS)
        )


logging.getLogger("langchain_core.callbacks.manager").addFilter(_DropOurTrips())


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

    The breaker you pass is a template: each top-level run (``invoke``,
    ``ainvoke``, ``stream``, every input of ``batch``...) gets its own copy,
    so one callback can serve runs one after another or at the same time.
    ``last_breaker`` is the copy used by the most recent run. Pass
    ``per_run=False`` to share the breaker itself (one budget) across runs.
    """

    raise_error = True  # re-raise (LangChain logs it first; see _DropOurTrips)
    run_inline = True  # run in the caller's thread/loop so the raise reaches the run

    def __init__(self, breaker: Breaker, *, per_run: bool = True) -> None:
        super().__init__()
        _HANDLER_NAMES.add(type(self).__name__)
        self.breaker = breaker
        self._runs = PerRun(breaker, per_run)
        self._steps: dict[UUID, tuple[Breaker, Step]] = {}
        self._root_of: dict[UUID, UUID] = {}
        self._members: dict[UUID, set[UUID]] = {}
        self._lock = threading.RLock()

    @property
    def last_breaker(self) -> Breaker | None:
        return self._runs.last

    # run bookkeeping --------------------------------------------------------

    def _enter(self, run_id: UUID, parent_run_id: UUID | None) -> Breaker:
        """Record a run that just started; return its root run's breaker."""
        with self._lock:
            if parent_run_id is None:
                root = run_id
            else:
                root = self._root_of.get(parent_run_id, parent_run_id)
            self._root_of[run_id] = root
            self._members.setdefault(root, set()).add(run_id)
        return self._runs.for_key(root)

    def _of(self, run_id: UUID) -> Breaker:
        with self._lock:
            root = self._root_of.get(run_id, run_id)
        return self._runs.for_key(root)

    def _leave(self, run_id: UUID, parent_run_id: UUID | None) -> None:
        if parent_run_id is not None:
            return
        with self._lock:
            for member in self._members.pop(run_id, ()):
                self._root_of.pop(member, None)
                self._steps.pop(member, None)
            self._root_of.pop(run_id, None)
        self._runs.drop_key(run_id)

    def on_chain_start(self, serialized: Any, inputs: Any, *, run_id: UUID, parent_run_id: UUID | None = None, **kwargs: Any) -> None:
        self._enter(run_id, parent_run_id)

    def on_chain_end(self, outputs: Any, *, run_id: UUID, parent_run_id: UUID | None = None, **kwargs: Any) -> None:
        self._leave(run_id, parent_run_id)

    def on_chain_error(self, error: BaseException, *, run_id: UUID, parent_run_id: UUID | None = None, **kwargs: Any) -> None:
        self._leave(run_id, parent_run_id)

    # model calls -----------------------------------------------------------

    def on_chat_model_start(self, serialized: Any, messages: Any, *, run_id: UUID, parent_run_id: UUID | None = None, **kwargs: Any) -> None:
        self._enter(run_id, parent_run_id).check()

    def on_llm_start(self, serialized: Any, prompts: Any, *, run_id: UUID, parent_run_id: UUID | None = None, **kwargs: Any) -> None:
        self._enter(run_id, parent_run_id).check()

    def on_llm_end(self, response: Any, *, run_id: UUID, parent_run_id: UUID | None = None, **kwargs: Any) -> None:
        breaker = self._of(run_id)
        try:
            tin, tout = _usage_from_result(response)
            if tin is None and tout is None:
                breaker.check()
                return
            breaker.record_usage(input_tokens=tin, output_tokens=tout)
        finally:
            self._leave(run_id, parent_run_id)

    def on_llm_error(self, error: BaseException, *, run_id: UUID, parent_run_id: UUID | None = None, **kwargs: Any) -> None:
        self._leave(run_id, parent_run_id)

    # tool calls ------------------------------------------------------------

    def on_tool_start(
        self,
        serialized: dict[str, Any] | None,
        input_str: str,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        inputs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        breaker = self._enter(run_id, parent_run_id)
        name = kwargs.get("name") or (serialized or {}).get("name") or "tool"
        args = inputs if inputs is not None else input_str
        try:
            step = breaker.step(name, args)
        except Exception:
            self._leave(run_id, parent_run_id)
            raise
        with self._lock:
            self._steps[run_id] = (breaker, step)

    def on_tool_end(self, output: Any, *, run_id: UUID, parent_run_id: UUID | None = None, **kwargs: Any) -> None:
        with self._lock:
            entry = self._steps.pop(run_id, None)
        if entry is not None:
            # ToolNode returns a ToolMessage; compare its content, not its id.
            entry[0].record_result(getattr(output, "content", output), entry[1])
        self._leave(run_id, parent_run_id)

    def on_tool_error(self, error: BaseException, *, run_id: UUID, parent_run_id: UUID | None = None, **kwargs: Any) -> None:
        with self._lock:
            entry = self._steps.pop(run_id, None)
        if entry is not None:
            entry[0].record_result(f"error: {type(error).__name__}: {error}", entry[1])
        self._leave(run_id, parent_run_id)
