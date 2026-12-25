"""
Routing regression tests for DaThinker v0.2.

These tests ensure:
1. Deterministic routing under heuristic router
2. Agent selection matches expected patterns
3. Routing traces are properly generated
4. Router switching works correctly

Run with: python -m pytest tests/test_routing.py -v
Or: python tests/test_routing.py
"""

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import pytest

from dathinker.router import (
    RouterV0Heuristic,
    RouterV1LLM,
    RouterV2Hybrid,
    RouterType,
    RoutingTrace,
    AgentScore,
    create_router,
)


@dataclass
class RoutingTestCase:
    """Test case for routing behavior."""
    name: str
    input_text: str
    expected_agents: list[str]  # Agents that should be selected
    excluded_agents: list[str]  # Agents that should NOT be selected
    min_confidence: float = 0.0
    description: str = ""


# ===== Routing Regression Test Cases =====

ROUTING_TEST_CASES = [
    # Clarifier should trigger on vague language
    RoutingTestCase(
        name="vague_quantifiers",
        input_text="I think we need to do better and improve things a lot more",
        expected_agents=["clarifier"],
        excluded_agents=[],
        description="Vague quantifiers should trigger Clarifier",
    ),
    RoutingTestCase(
        name="undefined_references",
        input_text="It's been causing problems with the system and they keep ignoring it",
        expected_agents=["clarifier"],
        excluded_agents=[],
        description="Undefined references (it, they, the system) should trigger Clarifier",
    ),
    RoutingTestCase(
        name="multiple_goals",
        input_text="I want to improve productivity, reduce costs, increase quality, and make everyone happy",
        expected_agents=["clarifier"],
        excluded_agents=[],
        description="Multiple goals should trigger Clarifier",
    ),

    # Advocate should trigger on certainty/strong claims
    RoutingTestCase(
        name="strong_certainty",
        input_text="Obviously this is the only way forward and everyone knows it",
        expected_agents=["advocate"],
        excluded_agents=[],
        description="Strong certainty language should trigger Advocate",
    ),
    RoutingTestCase(
        name="absolute_claims",
        input_text="This approach always works and there's never any downside",
        expected_agents=["advocate"],
        excluded_agents=[],
        description="Absolute claims (always/never) should trigger Advocate",
    ),
    RoutingTestCase(
        name="moral_certainty",
        input_text="What they did was completely wrong and immoral, they should be ashamed",
        expected_agents=["advocate"],
        excluded_agents=[],
        description="Moral certainty should trigger Advocate",
    ),

    # Expander should trigger when stuck or narrow framing
    RoutingTestCase(
        name="stuck_feeling",
        input_text="I don't know what to do anymore, I'm completely stuck and need help",
        expected_agents=["expander"],
        excluded_agents=[],
        description="Stuck language should trigger Expander",
    ),
    RoutingTestCase(
        name="narrow_framing",
        input_text="I have no choice but to either quit or accept this, there's no other option",
        expected_agents=["expander"],
        excluded_agents=[],
        description="Either/or narrow framing should trigger Expander",
    ),
    RoutingTestCase(
        name="seeking_direction",
        input_text="What should I do here? What do you think would be the best approach?",
        expected_agents=["expander"],
        excluded_agents=[],
        description="Seeking direction should trigger Expander",
    ),

    # Synthesizer should trigger on complex/multi-topic input
    RoutingTestCase(
        name="multi_perspective",
        input_text="On one hand the data suggests growth, but on the other hand the market is volatile",
        expected_agents=["synthesizer"],
        excluded_agents=[],
        description="Multi-perspective input should trigger Synthesizer",
    ),
    RoutingTestCase(
        name="long_complex_input",
        input_text="First, we need to consider the technical implications of this decision. " * 15,
        expected_agents=["synthesizer"],
        excluded_agents=[],
        description="Long input should trigger Synthesizer",
    ),

    # Socratic as default
    RoutingTestCase(
        name="neutral_statement",
        input_text="I've been thinking about my career lately",
        expected_agents=["socratic"],
        excluded_agents=[],
        description="Neutral input should default to Socratic",
    ),
    RoutingTestCase(
        name="question_input",
        input_text="Why do you think people make the choices they do?",
        expected_agents=["socratic"],
        excluded_agents=[],
        description="Questions should engage Socratic",
    ),

    # Mixed signals - multiple agents
    RoutingTestCase(
        name="vague_and_certain",
        input_text="It's obviously too much and everyone agrees it needs to change",
        expected_agents=["clarifier", "advocate"],
        excluded_agents=[],
        description="Both vague and certain language should trigger both agents",
    ),
    RoutingTestCase(
        name="stuck_and_narrow",
        input_text="I'm stuck between only two options and have no idea what to do",
        expected_agents=["expander"],
        excluded_agents=["synthesizer"],
        description="Stuck with narrow framing should prioritize Expander",
    ),
]


@pytest.mark.parametrize("case", ROUTING_TEST_CASES, ids=lambda c: c.name)
async def test_routing_case(case):
    trace = await RouterV0Heuristic().route(case.input_text)
    selected = set(trace.selected_agents)
    if case.expected_agents:
        assert selected & set(case.expected_agents), case.description
    assert not selected & set(case.excluded_agents), case.description
    assert trace.confidence >= case.min_confidence


async def test_router_determinism():
    router = RouterV0Heuristic()
    text = "Obviously we need to improve things and do better"
    results = {tuple((await router.route(text)).selected_agents) for _ in range(5)}
    assert len(results) == 1


async def test_router_trace_completeness():
    trace = await RouterV0Heuristic().route("Test input for trace completeness")
    assert set(trace.to_dict()) >= {
        "router_type", "input_summary", "agent_scores", "selected_agents",
        "selection_order", "confidence", "reasoning", "fallback_used", "llm_override",
    }


def test_router_factory():
    client = StubClient("{}")
    for router_type in RouterType:
        assert create_router(router_type, client).router_type == router_type
    with pytest.raises(ValueError):
        create_router(RouterType.LLM)


async def test_agent_score_structure():
    trace = await RouterV0Heuristic().route("Obviously this is too vague and I'm stuck")
    assert len(trace.agent_scores) == 5
    assert all(0 <= s.score <= 1 for s in trace.agent_scores)


class StubClient:
    """Returns a canned router reply, or raises it if it is an exception."""

    def __init__(self, reply):
        self.reply = reply

    async def chat(self, messages, **kwargs):
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


@pytest.mark.parametrize("agents, expected", [
    (["Socratic", "Advocate"], ["socratic", "advocate"]),
    (["Socrates", " EXPANDER "], ["socratic", "expander"]),
    ("clarifier, advocate", ["clarifier", "advocate"]),
    (["socratic"] * 3, ["socratic"]),
    (["bogus", "clarifier"], ["clarifier"]),
    (["socratic", "advocate", "clarifier", "expander"], ["socratic", "advocate", "clarifier"]),
])
async def test_llm_router_normalizes_agent_names(agents, expected):
    reply = json.dumps({"agents": agents, "scores": {}, "reasoning": "r"})
    trace = await RouterV1LLM(StubClient(reply)).route("hello")
    assert trace.selection_order == expected
    assert not trace.fallback_used


@pytest.mark.parametrize("reply", [
    '{"agents": ["bogus"]}', '{"agents": []}', '{"agents": null}', "{}",
    "not json", RuntimeError("404 Not Found"),
])
async def test_llm_router_reports_fallback(reply, caplog):
    trace = await RouterV1LLM(StubClient(reply)).route("hello")
    assert trace.selection_order == ["socratic"]
    assert trace.fallback_used
    assert "LLM routing failed" in caplog.text


async def test_hybrid_does_not_present_llm_failure_as_override():
    text = "I want to care for my aging parents, keep my job in another city, and not resent either choice."
    trace = await RouterV2Hybrid(StubClient(RuntimeError("404 Not Found"))).route(text)
    assert trace.selection_order
    assert trace.fallback_used
    assert not trace.llm_override
    assert "404" in trace.reasoning


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
