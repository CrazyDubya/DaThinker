"""Live smoke tests: these call OpenRouter and spend credit.

Excluded by default. Run with: pytest tests/test_harness.py -m live
"""

import os

import pytest

from dathinker.agents import (
    ClarifierAgent,
    DevilsAdvocateAgent,
    PerspectiveExpanderAgent,
    SocraticAgent,
    SynthesizerAgent,
)
from dathinker.openrouter import Message, OpenRouterClient
from dathinker.orchestrator import ThinkingMode, ThinkingOrchestrator
from dathinker.position import Position, ask_about
from dathinker.router import RouterType

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(not os.environ.get("OPENROUTER_API_KEY"), reason="OPENROUTER_API_KEY not set"),
]


@pytest.mark.parametrize("model", sorted(OpenRouterClient.MODELS))
async def test_configured_model_is_available(model):
    reply = await OpenRouterClient().chat(
        [Message(role="user", content="Say hello.")], model=model, max_tokens=20
    )
    assert reply.strip()


@pytest.mark.parametrize("agent_class", [
    SocraticAgent, DevilsAdvocateAgent, ClarifierAgent, SynthesizerAgent, PerspectiveExpanderAgent,
])
async def test_agent_replies_with_a_question(agent_class):
    response = await agent_class(OpenRouterClient()).think("I think social media is bad for society.")
    assert "?" in response.content


async def test_parallel_mode():
    orchestrator = ThinkingOrchestrator()
    orchestrator.start_session("Ethics", ThinkingMode.PARALLEL)
    responses = await orchestrator.think_parallel(
        "Is it ever okay to lie?", agent_names=["socratic", "advocate"]
    )
    assert [r.agent_name for r in responses] == ["Socrates", "Advocate"]


async def test_adaptive_mode_with_llm_router():
    orchestrator = ThinkingOrchestrator()
    orchestrator.set_router(RouterType.LLM)
    orchestrator.start_session("Career decisions", ThinkingMode.ADAPTIVE)
    responses, trace = await orchestrator.think_adaptive(
        "I'm thinking about quitting my job to start a company."
    )
    assert not trace.fallback_used, trace.reasoning
    assert len(responses) == len(trace.selection_order) >= 1


async def test_synthesis_and_next_step():
    orchestrator = ThinkingOrchestrator()
    orchestrator.start_session("Personal growth", ThinkingMode.SINGLE)
    await orchestrator.think_with_agent("I procrastinate because I fear failure.", "socratic")
    synthesis = await orchestrator.synthesize_session()
    assert synthesis.tldr and "could not be read" not in synthesis.tldr[0], synthesis.raw_text
    assert (await orchestrator.get_smallest_uncertainty_reducer()).strip()


async def test_position_gets_its_own_question():
    position = Position("I should quit my job to start a bakery", "I love baking", 85)
    question, tailored = await ask_about(OpenRouterClient(), "Work", position)
    assert tailored, question
