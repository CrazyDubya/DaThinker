import io
import os
from unittest.mock import AsyncMock, MagicMock

import pytest
from rich.console import Console

from dathinker import cli
from dathinker.orchestrator import ThinkingOrchestrator
from dathinker.position import (
    STANDARD_QUESTION,
    Position,
    PositionCheck,
    ask_about,
    load_checks,
    parse_confidence,
    save_check,
    single_question,
)

BEFORE = Position("I should quit", "I'm bored", 80)
QUESTION = "What has boredom told you about past jobs?"


def make_client(*replies):
    client = MagicMock()
    client.chat = AsyncMock(side_effect=replies)
    return client


@pytest.fixture
def screen(monkeypatch):
    output = io.StringIO()
    monkeypatch.setattr(cli, "console", Console(file=output, width=200, theme=cli.custom_theme))
    return output


def type_in(monkeypatch, *lines):
    remaining = iter(lines)

    def fake_input(*args, **kwargs):
        try:
            return next(remaining)
        except StopIteration:
            raise EOFError
    monkeypatch.setattr(Console, "input", fake_input)
    return remaining


@pytest.mark.parametrize("text, expected", [
    ("70", 70), (" 70 % ", 70), ("0", 0), ("100", 100),
    ("101", None), ("-5", None), ("7.5", None), ("high", None), ("", None), ("٧٠", None),
])
def test_parse_confidence(text, expected):
    assert parse_confidence(text) == expected


@pytest.mark.parametrize("reply, expected", [
    (QUESTION, QUESTION),
    (f' "{QUESTION}"\n', QUESTION),
    ("如果你错了，会是什么原因？", "如果你错了，会是什么原因？"),
    ('"Success" means what to you?', '"Success" means what to you?'),
    ("What would a 2.5% raise change?", "What would a 2.5% raise change?"),
    (f"You should stay. {QUESTION}", None),
    (f"Great point! {QUESTION}", None),
    (f"{QUESTION} And why?", None),
    ("你应该留下。为什么要走？", None),
    (f"Here is one:\n{QUESTION}", None),
    ("You should stay.", None),
    ("w" * 400 + "?", None),
    ("", None),
])
def test_single_question(reply, expected):
    assert single_question(reply) == expected


@pytest.mark.parametrize("view, confidence", [(" ", 50), ("x", -1), ("x", 101)])
def test_invalid_position_is_rejected(view, confidence):
    with pytest.raises(ValueError):
        Position(view, "", confidence)


async def test_question_is_retried_once():
    client = make_client("You should stay.", QUESTION)
    assert await ask_about(client, "work", BEFORE) == (QUESTION, True)


@pytest.mark.parametrize("replies", [
    ("Stay.", "Stay. Agreed?"),
    (RuntimeError("Connection failed"),),
])
async def test_standard_question_when_model_does_not_deliver(replies):
    client = make_client(*replies)
    assert await ask_about(client, "work", BEFORE) == (STANDARD_QUESTION, False)
    assert client.chat.await_count == len(replies)


async def test_position_is_sent_as_user_text_only():
    client = make_client(QUESTION)
    await ask_about(client, "work", BEFORE)
    system, user = client.chat.await_args.kwargs["messages"]
    assert BEFORE.view not in system.content
    assert user.role == "user" and "I should quit" in user.content and "80%" in user.content


def test_rewording_only_case_or_spacing_is_not_a_change():
    check = PositionCheck(BEFORE, QUESTION, "a", Position("i should  quit.", "The pay", 60))
    assert not check.view_changed
    assert check.reason_changed
    assert check.confidence_change == -20


async def test_agents_see_the_revised_position():
    client = make_client(*[QUESTION] * 2)
    orchestrator = ThinkingOrchestrator(client)
    orchestrator.start_session("work")
    orchestrator.record_position_check(
        PositionCheck(BEFORE, QUESTION, "a", Position("I should ask for new work", "Cheaper to try", 65))
    )
    await orchestrator.think_with_agent("What next?", "socratic")
    sent = "\n".join(m.content for m in client.chat.await_args.kwargs["messages"])
    assert "65% confident" in sent and "I should ask for new work" in sent
    assert "I should quit" not in sent
    orchestrator.start_session("other")
    assert orchestrator._build_thinking_context() is None


async def test_full_flow(monkeypatch, screen):
    orchestrator = ThinkingOrchestrator(make_client(QUESTION))
    session = orchestrator.start_session("work")
    type_in(monkeypatch, "", "I should quit [now]", "I'm bored", "very", "80",
            "It always passes", "", "It may pass", "", "55%")
    await cli.run_position_check(orchestrator)

    check = session.position_checks[0]
    assert check.before == Position("I should quit [now]", "I'm bored", 80)
    assert check.answer == "It always passes"
    assert check.after == Position("I should quit [now]", "It may pass", 55)
    shown = screen.getvalue()
    assert "I should quit [now] (unchanged)" in shown
    assert "80% → 55% (-25 points)" in shown


async def test_interrupted_flow_records_nothing(monkeypatch, screen):
    orchestrator = ThinkingOrchestrator(make_client(QUESTION))
    session = orchestrator.start_session("work")
    type_in(monkeypatch, "bored", "80")
    with pytest.raises(EOFError):
        await cli.run_position_check(orchestrator, "I should quit")
    assert session.position_checks == []


async def test_commands_in_a_session_that_ends_with_closed_input(monkeypatch, screen):
    monkeypatch.setattr(cli, "OpenRouterClient", lambda: make_client(QUESTION))
    type_in(monkeypatch, "work", "/positions", "/commit I should quit", "", "80", "Hm", "", "", "80", "/positions")
    await cli.run_interactive_session()
    shown = screen.getvalue()
    assert "No positions yet" in shown
    assert shown.count("What changed") == 2
    assert "80% → 80% (unchanged)" in shown


# ===== Saved positions =====

CHECK = PositionCheck(BEFORE, QUESTION, "It passes\n\"always\" 🍞", Position("I should wait", "", 60))


def test_saved_checks_read_back_in_order():
    path = save_check("work", CHECK)
    save_check("home", PositionCheck(BEFORE, QUESTION, "a", BEFORE))
    saved, unreadable = load_checks()
    assert [s.topic for s in saved] == ["work", "home"] and unreadable == 0
    assert saved[0].check == CHECK
    assert path.stat().st_mode & 0o077 == 0 or os.name == "nt"


def test_no_saved_checks():
    assert load_checks() == ([], 0)


def test_damaged_lines_are_skipped_and_counted():
    path = save_check("work", CHECK)
    with open(path, "a") as f:
        f.write('[]\n{"when": 5}\n{"cut sho')  # no newline: an interrupted write
    save_check("home", CHECK)
    saved, unreadable = load_checks()
    assert [s.topic for s in saved] == ["work", "home"]
    assert unreadable == 3


@pytest.mark.parametrize("save, topics", [(True, ["work"]), (False, [])])
async def test_flow_saves_unless_turned_off(monkeypatch, screen, save, topics):
    orchestrator = ThinkingOrchestrator(make_client(QUESTION))
    orchestrator.start_session("work")
    type_in(monkeypatch, "", "80", "Hm", "", "", "70")
    await cli.run_position_check(orchestrator, "I should quit", save=save)
    assert [s.topic for s in load_checks()[0]] == topics


async def test_failure_to_save_keeps_the_result(monkeypatch, screen):
    def fail(*args):
        raise PermissionError("read-only")
    monkeypatch.setattr(cli, "save_check", fail)
    orchestrator = ThinkingOrchestrator(make_client(QUESTION))
    session = orchestrator.start_session("work")
    type_in(monkeypatch, "", "80", "Hm", "", "", "70")
    await cli.run_position_check(orchestrator, "I should quit")
    assert len(session.position_checks) == 1
    assert "Could not save" in screen.getvalue()


def test_history_filters_and_counts(screen):
    save_check("work", CHECK)
    save_check("home", PositionCheck(BEFORE, QUESTION, "a", BEFORE))
    saved, _ = load_checks()
    cli.print_history(saved)
    cli.print_history(saved, "WAIT")
    cli.print_history(saved, "zebra")
    shown = screen.getvalue()
    assert "2 positions: you changed the view in 1, grew more confident in 0 and less confident in 1" in shown
    assert "1 position: you changed the view in 1" in shown
    assert "No saved positions mention that" in shown
