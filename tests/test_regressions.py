"""One test per bug found in the full code review."""

import asyncio
import io
import logging
import os
import signal
import threading
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from rich.console import Console

from dathinker import cli
from dathinker.agents import SocraticAgent
from dathinker.agents.base import MAX_HISTORY_MESSAGES
from dathinker.config import DaThinkerConfig
from dathinker.openrouter import OpenRouterClient, extract_json
from dathinker.orchestrator import MultiLevelSynthesis, ThinkingOrchestrator
from dathinker.router import RouterV0Heuristic, RouterV1LLM, RouterV2Hybrid


def make_client(*replies):
    client = MagicMock()
    client.chat = AsyncMock(side_effect=list(replies) or None, return_value="Why?")
    return client


def make_session(*replies, topic="Moving to Lisbon"):
    client = make_client(*replies)
    orchestrator = ThinkingOrchestrator(client)
    orchestrator.start_session(topic)
    return orchestrator, client


def last_request(client):
    return "\n".join(m.content for m in client.chat.await_args.kwargs["messages"])


async def run_cli(monkeypatch, *lines, client=None):
    output = io.StringIO()
    remaining = iter(lines)
    monkeypatch.setattr(cli, "OpenRouterClient", lambda: client or make_client())
    monkeypatch.setattr(cli, "console", Console(file=output, width=200, theme=cli.custom_theme))

    def ask(*args, **kwargs):
        line = next(remaining, "/quit")
        if isinstance(line, BaseException):
            raise line
        return line
    monkeypatch.setattr(cli.Prompt, "ask", ask)
    await cli.run_interactive_session()
    return output.getvalue().split("Started thinking session")[-1]


# ===== What the agents know =====

async def test_agents_are_told_the_topic():
    orchestrator, client = make_session()
    await orchestrator.think_with_agent("Hello", "socratic")
    assert "Moving to Lisbon" in last_request(client)


async def test_agent_knows_turns_it_sat_out():
    orchestrator, client = make_session()
    await orchestrator.think_with_agent("My mother is ill", "socratic")
    await orchestrator.think_with_agent("So I might stay", "advocate")
    assert last_request(client).count("My mother is ill") == 1


async def test_other_replies_come_after_older_history():
    orchestrator, client = make_session()
    agent = orchestrator.agents["socratic"]
    first = await agent.think("Older message")
    await agent.think("Newest message", other_agents_input=[first])
    request = last_request(client)
    assert request.index("Older message") < request.index("already replied") < request.index("Newest message")


async def test_history_is_bounded():
    orchestrator, _ = make_session()
    for i in range(MAX_HISTORY_MESSAGES):
        await orchestrator.think_with_agent(f"Message {i}", "socratic")
    for agent in orchestrator.agents.values():
        assert len(agent.conversation_history) == MAX_HISTORY_MESSAGES
        assert agent.conversation_history[0].role == "user"


async def test_documented_goals_and_pins_reach_agents():
    orchestrator, client = make_session()
    orchestrator.add_goal("Decide by June")
    orchestrator.pin("Rent stays flat")
    await orchestrator.think_with_agent("Hello", "socratic")
    assert "Decide by June" in last_request(client) and "Rent stays flat" in last_request(client)


# ===== One agent failing =====

async def test_parallel_keeps_replies_when_one_agent_fails():
    orchestrator, _ = make_session("Why?", RuntimeError("down"), "Why?", "Why?", "Why?")
    assert len(await orchestrator.think_parallel("Hi")) == 4
    assert len(orchestrator.active_session.history) == 5


async def test_parallel_raises_when_all_agents_fail():
    orchestrator, _ = make_session(*[RuntimeError("down")] * 5)
    with pytest.raises(RuntimeError):
        await orchestrator.think_parallel("Hi")
    assert orchestrator.active_session.history == []


async def test_adaptive_records_replies_already_shown():
    orchestrator, _ = make_session("Why?", RuntimeError("down"))
    text = "Obviously this is the best and only way, I'm stuck, what should I do, everyone knows it's perfect"
    responses, trace = await orchestrator.think_adaptive(text)
    assert len(trace.selection_order) > 1 and len(responses) == 1
    assert len(orchestrator.active_session.history) == 2


async def test_unknown_parallel_agent_is_an_error():
    orchestrator, _ = make_session()
    with pytest.raises(ValueError, match="bogus"):
        await orchestrator.think_parallel("Hi", agent_names=["socratic", "bogus"])


# ===== Synthesis =====

@pytest.mark.parametrize("reply, tldr", [
    ('{"tldr": ["a"], "key_claims": "one", "next_moves": [{"action": "x", "priority": null}]}', ["a"]),
    ('Sure:\n```json\n{"tldr": ["a"], "key_claims": null, "next_moves": null}\n```', ["a"]),
    ("## TL;DR\n- a", ["a"]),
    ("nonsense", ["The model's synthesis could not be read. Try /synthesize again."]),
])
async def test_every_synthesis_reply_is_one_type_the_cli_can_print(monkeypatch, reply, tldr):
    orchestrator, _ = make_session("Why?", reply, reply)
    await orchestrator.think_with_agent("Hello", "socratic")
    synthesis = await orchestrator.synthesize_session("memo")
    assert isinstance(synthesis, MultiLevelSynthesis)
    assert (synthesis.tldr, synthesis.style) == (tldr, "memo")
    monkeypatch.setattr(cli, "console", Console(file=io.StringIO(), theme=cli.custom_theme))
    cli.print_synthesis(synthesis)


async def test_agents_points_cannot_be_credited_to_the_user():
    orchestrator, client = make_session(
        "You assume your pension survives. Does it?",
        '{"tldr": ["t"], "key_claims": ["c"], "evidence": ["e"], "assumptions": ["a"], "open_questions": ["leak"]}',
        '{"open_questions": ["q"], "conflicts": ["x"], "next_moves": ["n"], "key_claims": ["leak"]}',
    )
    await orchestrator.think_with_agent("I want to leave nursing", "socratic")
    synthesis = await orchestrator.synthesize_session()

    mirror, review = ["\n".join(m.content for m in c.kwargs["messages"]) for c in client.chat.await_args_list[1:]]
    assert "leave nursing" in mirror and "pension" not in mirror
    assert "leave nursing" in review and "pension" in review
    assert (synthesis.key_claims, synthesis.evidence, synthesis.assumptions) == (["c"], ["e"], ["a"])
    assert (synthesis.open_questions, synthesis.conflicts, synthesis.next_moves) == (["q"], ["x"], ["n"])


async def test_synthesis_reports_an_outage():
    orchestrator, _ = make_session("Why?", RuntimeError("down"), RuntimeError("down"))
    await orchestrator.think_with_agent("Hello", "socratic")
    with pytest.raises(RuntimeError, match="down"):
        await orchestrator.synthesize_session()


async def test_next_step_uses_latest_questions_and_cli_assumptions():
    orchestrator, client = make_session()
    await orchestrator.think_with_agent("Hello", "socratic")
    orchestrator.active_session.questions = [f"Q{i}?" for i in range(9)]
    orchestrator.pin_assumption("Rent stays flat")
    await orchestrator.get_smallest_uncertainty_reducer()
    request = last_request(client)
    assert "['Q4?', 'Q5?', 'Q6?', 'Q7?', 'Q8?']" in request and "Rent stays flat" in request


# ===== Reply parsing =====

def test_questions_are_not_duplicated_or_mixed_with_other_sections():
    response = SocraticAgent(make_client())._parse_response(
        "### Questions to Consider:\n- What if A?\n1. Why B?\n"
        "### The Hidden Complexity:\n- A statement\n"
        "### What You Might Explore:\n- Try C"
    )
    assert response.questions == ["What if A?", "Why B?"]
    assert response.proposals == ["Try C"]


def test_headers_are_not_questions():
    response = SocraticAgent(make_client())._parse_response("### What If You're Wrong?\nWhat would change?")
    assert response.questions == ["What would change?"]


# ===== Routing =====

@pytest.mark.parametrize("reply", [
    '{"agents": ["advocate"], "scores": {"advocate": 8}}',
    '{"agents": ["advocate"], "scores": {"advocate": "high"}}',
    '{"agents": ["advocate"], "scores": ["advocate"]}',
    'Sure! {"agents": ["advocate"]} Hope that helps.',
])
async def test_llm_choice_survives_bad_scores_and_chatter(reply):
    trace = await RouterV1LLM(make_client(reply)).route("Hi")
    assert trace.selection_order == ["advocate"]
    assert 0 <= trace.confidence <= 1


async def test_hybrid_follows_the_llm_it_consulted():
    text = "I took some of it home"  # one weak signal: the heuristic is unsure
    assert (await RouterV0Heuristic().route(text)).confidence < 0.6
    trace = await RouterV2Hybrid(make_client('{"agents": ["expander"]}')).route(text)
    assert trace.selection_order == ["expander"] and trace.llm_override


async def test_periodic_synthesis_happens():
    assert "synthesizer" in (await RouterV0Heuristic().route("The plan stands", turn_count=5)).selection_order


async def test_trace_marks_exactly_the_selected_agents():
    trace = await RouterV0Heuristic().route("I took some of the bread home, x")
    assert trace.fallback_used
    assert [s["agent"] for s in trace.to_dict()["agent_scores"] if s["selected"]] == ["Socrates"]


# ===== Network client =====

def transport_client(monkeypatch, *responses):
    calls = iter(responses)
    seen = []

    def handler(request):
        seen.append(request)
        reply = next(calls)
        if isinstance(reply, Exception):
            raise reply
        return reply
    client = OpenRouterClient(api_key="test-key")
    client.RETRY_DELAYS = [0, 0, 0]
    client._create_client = lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return client, seen


GOOD = httpx.Response(200, json={"choices": [{"message": {"content": "Hi?"}}]})


@pytest.mark.parametrize("failure", [
    httpx.Response(502, text="<html>"),
    httpx.Response(200, json={"error": {"message": "Provider down"}}),
    httpx.ConnectTimeout("slow"),
    httpx.ReadError("dropped"),
])
async def test_temporary_failures_are_retried(monkeypatch, failure):
    client, seen = transport_client(monkeypatch, failure, GOOD)
    assert await client.chat([]) == "Hi?"
    assert len(seen) == 2


async def test_permanent_failures_are_explained_at_once(monkeypatch):
    client, seen = transport_client(monkeypatch, httpx.Response(402, json={"error": {"message": "No credit"}}))
    with pytest.raises(RuntimeError, match="402, No credit"):
        await client.chat([])
    assert len(seen) == 1


def test_extract_json_needs_an_object():
    with pytest.raises(ValueError):
        extract_json("[1, 2]")


# ===== Settings =====

def test_config_repr_hides_the_api_key():
    assert "SECRET" not in repr(DaThinkerConfig(openrouter_api_key="SECRET"))


def test_importing_does_not_turn_on_request_logging():
    assert not logging.getLogger("httpx").isEnabledFor(logging.INFO)


async def test_cli_uses_configured_router(monkeypatch):
    monkeypatch.setenv("DATHINKER_ROUTER", "llm")
    assert "Router: llm" in await run_cli(monkeypatch, "topic")
    monkeypatch.setenv("DATHINKER_ROUTER", "magic")
    assert "Router: heuristic" in await run_cli(monkeypatch, "topic")


# ===== CLI =====

@pytest.mark.parametrize("line", [
    "/pin see [/b]", "/goal [/b]", "/constraint [/b]", "/[/b]", "/commit [/b]", "/history [/b]", "think [/b]",
])
async def test_square_brackets_do_not_crash_or_vanish(monkeypatch, line):
    client = make_client()
    client.chat.return_value = "Why [/b]?"
    shown = await run_cli(
        monkeypatch, "topic [/b]", line, "50", "50", "a", "v", "r", "50",
        "/assumptions", "/constraints", "/goal", "/summary", "/trace", "/history", client=client,
    )
    assert "Error" not in shown
    assert "[/b]" in shown


async def test_bare_slash_shows_help(monkeypatch):
    assert "Core Commands" in await run_cli(monkeypatch, "topic", "/")


async def test_single_mode_uses_one_agent(monkeypatch):
    shown = await run_cli(monkeypatch, "topic", "/mode single", "Hello", "/summary")
    assert "talking to socratic" in shown and "Selected:" not in shown and "Mode: single" in shown


async def test_nextstep_command_exists(monkeypatch):
    assert "Start by sharing" in await run_cli(monkeypatch, "topic", "/nextstep")


async def test_leaving_at_the_topic_prompt_is_quiet(monkeypatch):
    await run_cli(monkeypatch, EOFError())
    await run_cli(monkeypatch, KeyboardInterrupt())


@pytest.mark.skipif(os.name == "nt", reason="POSIX signals")
async def test_ctrl_c_cancels_a_request_but_not_the_session(monkeypatch):
    client = make_client()

    async def hang(**kwargs):
        threading.Timer(0.05, os.kill, (os.getpid(), signal.SIGINT)).start()
        await asyncio.sleep(30)
    client.chat = hang
    previous = signal.signal(signal.SIGINT, cli._on_sigint)
    try:
        shown = await run_cli(monkeypatch, "topic", "Hello", "/router", client=client)
    finally:
        signal.signal(signal.SIGINT, previous)
    assert shown.index("Interrupted") < shown.index("Current router")
