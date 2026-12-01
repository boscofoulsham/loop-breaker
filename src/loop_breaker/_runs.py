"""One Breaker per run, made from a template. Used by the framework adapters."""

from __future__ import annotations

import threading
import weakref
from typing import Any, Callable, Hashable

from .core import Breaker


class PerRun:
    """Hands out ``template.fresh()`` once per run key.

    Keys are either hashable ids (LangGraph root run ids) or live objects
    that identify a run (the OpenAI Agents SDK's per-run usage object, a
    CrewAI crew copy). Live objects are held weakly: when one is garbage
    collected its breaker is dropped, and a new object that happens to get
    the same ``id()`` doesn't inherit it.

    With ``per_run=False`` every run shares the template itself.
    """

    def __init__(self, template: Breaker, per_run: bool = True) -> None:
        self.template = template
        self.per_run = per_run
        self.last: Breaker | None = None
        self._by_key: dict[Hashable, Breaker] = {}
        self._by_obj: dict[int, tuple[Callable[[], Any], Breaker]] = {}
        self._lock = threading.RLock()  # weakref callbacks may fire while held

    def _new(self) -> Breaker:
        b = self.template.fresh()
        self.last = b
        return b

    def for_key(self, key: Hashable) -> Breaker:
        if not self.per_run:
            self.last = self.template
            return self.template
        with self._lock:
            b = self._by_key.get(key)
            if b is None:
                b = self._by_key[key] = self._new()
            return b

    def drop_key(self, key: Hashable) -> None:
        with self._lock:
            self._by_key.pop(key, None)

    def for_object(self, obj: Any) -> Breaker:
        if not self.per_run:
            self.last = self.template
            return self.template
        k = id(obj)
        with self._lock:
            entry = self._by_obj.get(k)
            if entry is not None and entry[0]() is obj:
                return entry[1]
            b = self._new()
            try:
                ref: Callable[[], Any] = weakref.ref(obj, lambda r, k=k: self._forget(k, r))
            except TypeError:
                ref = lambda: obj  # noqa: E731 - kept until clear()
            self._by_obj[k] = (ref, b)
            return b

    def _forget(self, k: int, ref: Any) -> None:
        with self._lock:
            entry = self._by_obj.get(k)
            if entry is not None and entry[0] is ref:
                del self._by_obj[k]

    def clear(self) -> None:
        with self._lock:
            self._by_key.clear()
            self._by_obj.clear()

    def active(self) -> int:
        with self._lock:
            return len(self._by_key) + len(self._by_obj)
