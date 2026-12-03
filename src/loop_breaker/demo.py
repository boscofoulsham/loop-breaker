"""A toy agent that never stops, used by ``loop-breaker demo`` and the tests.

The "model" is scripted: it searches, gets nothing back, and keeps asking the
same question in slightly different words. No network, no API key.
"""

from __future__ import annotations

import itertools
from typing import Callable, Iterator

from .core import Breaker, BreakerTripped

QUERIES = [
    "weather in Paris",
    "Paris weather forecast",
    "Weather in Paris",
    "weather in Paris?",
    "weather in  paris",
    "WEATHER IN PARIS",
]


def scripted_model() -> Iterator[tuple[str, dict[str, str]]]:
    """Yields (tool, args) forever, like a model stuck on one idea: two
    different searches, then the first one again and again in other words."""
    yield "search", {"query": QUERIES[0]}
    yield "search", {"query": QUERIES[1]}
    for q in itertools.cycle(QUERIES[2:] + QUERIES[:1]):
        yield "search", {"query": q}


MAX_TURNS = 1000  # backstop: the toy agent never stops by itself


def run_toy_agent(breaker: Breaker, say: Callable[[str], None] = print) -> BreakerTripped:
    """Run the toy agent under ``breaker`` until the breaker stops it.

    Loop detection only warns by default, so the breaker needs a hard limit
    (``max_steps``, ``max_seconds``, ``max_tokens`` or ``max_cost_usd``) or
    ``on_loop="stop"`` to ever stop this agent. Without one this raises
    ``ValueError`` straight away instead of running forever.
    """
    hard = (breaker.max_steps, breaker.max_seconds, breaker.max_tokens, breaker.max_cost_usd)
    if breaker.on_loop != "stop" and all(v is None for v in hard):
        raise ValueError(
            "the toy agent loops forever and loop detection only warns by default: "
            "give the Breaker a hard limit (e.g. max_steps=12) or on_loop=\"stop\""
        )

    @breaker.guard
    def search(query: str) -> str:
        return "no results"

    model = scripted_model()
    try:
        with breaker:
            for turn in range(1, MAX_TURNS + 1):
                breaker.check()  # before each model call
                tool, args = next(model)
                breaker.record_usage(input_tokens=900 + 120 * turn, output_tokens=35)
                say(f"turn {turn}: model asks for {tool}({args['query']!r})")
                search(**args)
    except BreakerTripped as trip:
        return trip
    raise RuntimeError(f"the breaker didn't stop the toy agent within {MAX_TURNS} turns")


def main(say: Callable[[str], None] = print) -> BreakerTripped:
    breaker = Breaker(
        max_steps=12,
        max_tokens=60_000,
        price_per_mtok=(3.0, 15.0),
        name="toy-agent",
        on_warning=lambda w: say(f"  ! {w.message}"),
    )
    trip = run_toy_agent(breaker, say)
    say("")
    say(str(trip))
    return trip
