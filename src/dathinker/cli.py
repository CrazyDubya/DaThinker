"""Command-line interface for DaThinker."""

import asyncio
import signal
from typing import Awaitable, TypeVar

from rich.console import Console
from rich.markdown import Markdown
from rich.markup import escape
from rich.panel import Panel
from rich.prompt import Prompt
from rich.table import Table
from rich.theme import Theme

from .config import load_config
from .openrouter import OpenRouterClient
from .orchestrator import MultiLevelSynthesis, ThinkingOrchestrator, ThinkingMode
from .agents import AgentResponse
from .position import Position, PositionCheck, SavedCheck, load_checks, parse_confidence, save_check
from .router import RouterType, RoutingTrace

# Custom theme for different agents
AGENT_COLORS = {
    "socrates": "cyan",
    "advocate": "red",
    "clarifier": "yellow",
    "synthesizer": "green",
    "expander": "magenta",
}

custom_theme = Theme({
    "agent.socratic": "cyan",
    "agent.advocate": "red",
    "agent.clarifier": "yellow",
    "agent.synthesizer": "green",
    "agent.expander": "magenta",
    "user": "bold white",
    "info": "dim",
    "highlight": "bold yellow",
})

console = Console(theme=custom_theme)

T = TypeVar("T")
_waiting_on: asyncio.Future | None = None


async def interruptible(work: Awaitable[T]) -> T:
    """Wait for something that Ctrl-C can cancel, without ending the session."""
    global _waiting_on
    _waiting_on = asyncio.ensure_future(work)
    try:
        return await _waiting_on
    except asyncio.CancelledError:
        raise KeyboardInterrupt from None
    finally:
        _waiting_on = None


def _on_sigint(signum, frame):
    """Cancel the current request, or interrupt the prompt if there isn't one.

    asyncio's own handler cancels the whole session on the first Ctrl-C.
    """
    if _waiting_on is None:
        raise KeyboardInterrupt
    _waiting_on.get_loop().call_soon_threadsafe(_waiting_on.cancel)


def print_welcome():
    """Print welcome message."""
    welcome = """
# DaThinker v0.2

**A multi-agent system that helps you think deeper, not outsource your thinking.**

This tool won't give you answers. Instead, it will:
- Ask probing questions (Socrates)
- Challenge your assumptions (Advocate)
- Clarify vague concepts (Clarifier)
- Find patterns in your thinking (Synthesizer)
- Offer new perspectives (Expander)

**Core Commands:**
- `/agents` - List available thinking agents
- `/mode <mode>` - Change thinking mode (single, parallel, adaptive)
- `/agent <name>` - Talk to a specific agent
- `/synthesize [style]` - Get session synthesis (styles: default, memo, outline, debate, todo)
- `/nextstep` - Get the smallest next step to reduce uncertainty
- `/summary` - Get session statistics
- `/reset` - Start a new session
- `/help` - Show this help
- `/quit` - Exit

**Think First:**
- `/commit [view]` - State your view and confidence, face one question, then revise
- `/positions` - Show how your positions have moved this session
- `/history [text]` - Look back at saved positions, optionally only those mentioning some text

**Session Control (v0.2):**
- `/pin <statement>` - Mark as working assumption
- `/assumptions` - Show all pinned assumptions
- `/assume <id> <status>` - Update assumption (open, confirmed, contested, resolved)
- `/goal <statement>` - Set what we're optimizing for
- `/constraint <content>` - Add a constraint (use --category=ethics|time|money|scope|technical)
- `/constraints` - Show all constraints
- `/router [type]` - Show or set router (heuristic, llm, hybrid)
- `/trace` - Show last routing decision details
- `/traces` - Turn the routing line on or off

**Tip:** Just type your thoughts and let the agents help you explore them.
"""
    console.print(Panel(Markdown(welcome), title="Welcome", border_style="blue"))


def print_agent_response(response: AgentResponse):
    """Pretty print an agent response."""
    color = AGENT_COLORS.get(response.agent_name.lower(), "white")

    console.print()
    console.print(
        Panel(
            Markdown(response.content),
            title=f"[bold {color}]{response.agent_name}[/]",
            subtitle=f"[dim]{response.role.value}[/]",
            border_style=color,
        )
    )


def print_agents_table(agents: list[str]):
    """Print table of available agents."""
    table = Table(title="Available Thinking Agents")
    table.add_column("Name", style="cyan")
    table.add_column("Role", style="green")
    table.add_column("Description")

    agent_info = {
        "socratic": ("Socratic Questioner", "Asks probing questions to deepen your understanding"),
        "advocate": ("Devil's Advocate", "Challenges your assumptions and presents counterarguments"),
        "clarifier": ("Clarifier", "Identifies ambiguity and helps define terms precisely"),
        "synthesizer": ("Synthesizer", "Finds patterns and organizes your ideas"),
        "expander": ("Perspective Expander", "Offers alternative viewpoints and frames"),
    }

    for name in agents:
        role, desc = agent_info.get(name, (name, ""))
        table.add_row(name, role, desc)

    console.print(table)


def print_routing_trace(trace: RoutingTrace, verbose: bool = False):
    """Print routing trace information."""
    if verbose:
        console.print(Panel(
            escape(trace.format_detailed()),
            title="Routing Trace",
            border_style="dim",
        ))
    else:
        console.print(f"[dim]{escape(trace.format_summary())}[/dim]")


def print_synthesis(synthesis: MultiLevelSynthesis):
    """Print multi-level synthesis."""
    def bullets(items: list[str]) -> str:
        return "\n".join(f"- {item}" for item in items)

    if synthesis.tldr:
        console.print(Panel(Markdown(bullets(synthesis.tldr)), title="TL;DR", border_style="blue"))

    sections = [
        ("What You Claimed", synthesis.key_claims),
        ("What You Based It On", synthesis.evidence),
        ("What You May Be Assuming", synthesis.assumptions),
        ("Open Questions", synthesis.open_questions),
        ("Conflicts", synthesis.conflicts),
    ]
    if any(items for _, items in sections):
        console.print(Panel(
            Markdown("\n\n".join(f"**{name}:**\n\n{bullets(items)}" for name, items in sections if items)),
            title="Thinking Map",
            border_style="green"
        ))

    if synthesis.next_moves:
        moves_text = []
        for move in synthesis.next_moves:
            if isinstance(move, dict):
                priority = str(move.get("priority", "medium")).lower()
                color = {"high": "red", "medium": "yellow", "low": "dim"}.get(priority, "white")
                label = escape(f"[{priority.upper()}]")
                kind = escape(str(move.get("type", "action")))
                moves_text.append(f"[{color}]{label}[/{color}] ({kind}) {escape(str(move.get('action', move)))}")
            else:
                moves_text.append(f"- {escape(move)}")

        console.print(Panel("\n".join(moves_text), title="Next Moves", border_style="magenta"))


def print_assumptions_table(assumptions: list):
    """Print table of assumptions."""
    if not assumptions:
        console.print("[dim]No assumptions pinned yet. Use /pin <statement> to add one.[/dim]")
        return

    table = Table(title="Working Assumptions")
    table.add_column("ID", style="cyan", width=4)
    table.add_column("Status", style="yellow", width=10)
    table.add_column("Content")
    table.add_column("Turn", style="dim", width=5)

    status_colors = {
        "open": "yellow",
        "confirmed": "green",
        "contested": "red",
        "resolved": "dim",
    }

    for a in assumptions:
        color = status_colors.get(a.status, "white")
        table.add_row(
            str(a.id),
            f"[{color}]{a.status}[/{color}]",
            escape(a.content[:60] + "..." if len(a.content) > 60 else a.content),
            str(a.turn_added),
        )

    console.print(table)


def print_constraints_table(constraints: list):
    """Print table of constraints."""
    if not constraints:
        console.print("[dim]No constraints set. Use /constraint <content> to add one.[/dim]")
        return

    table = Table(title="Constraints")
    table.add_column("ID", style="cyan", width=4)
    table.add_column("Category", style="yellow", width=10)
    table.add_column("Content")

    for c in constraints:
        table.add_row(str(c.id), c.category if c.hard else f"{c.category} (soft)", escape(c.content))

    console.print(table)


def print_position_check(check: PositionCheck):
    """Show a position before and after, without judging whether it moved."""
    def compare(label: str, before: str, after: str, changed: bool) -> str:
        if not changed:
            return f"[bold]{label}:[/bold] {escape(after or '(none given)')} [dim](unchanged)[/dim]"
        return (
            f"[bold]{label} before:[/bold] {escape(before or '(none given)')}\n"
            f"[bold]{label} now:[/bold] {escape(after or '(none given)')}"
        )

    before, after = check.before, check.after
    change = f"{check.confidence_change:+d} points" if check.confidence_change else "unchanged"
    console.print(Panel(
        "\n".join([
            compare("View", before.view, after.view, check.view_changed),
            compare("Reason", before.reason, after.reason, check.reason_changed),
            f"[bold]Confidence:[/bold] {before.confidence}% → {after.confidence}% [dim]({change})[/dim]",
            "",
            f"[bold]Question:[/bold] {escape(check.question)}",
            f"[bold]Your answer:[/bold] {escape(check.answer)}",
        ]),
        title="What changed",
        border_style="blue",
    ))


def print_history(saved: list[SavedCheck], text: str | None = None) -> None:
    """List saved checks, oldest first, with how often and how far they moved."""
    if text:
        needle = text.casefold()
        saved = [
            s for s in saved
            if needle in f"{s.topic}\n{s.check.before.view}\n{s.check.after.view}".casefold()
        ]
    if not saved:
        console.print("[dim]No saved positions" + (" mention that" if text else " yet. Use /commit to state one") + ".[/dim]")
        return

    table = Table(title="Your Positions Over Time")
    for name in ("Date", "Topic", "View", "Confidence"):
        table.add_column(name, no_wrap=name in ("Date", "Confidence"))
    for s in saved:
        before, after = s.check.before, s.check.after
        view = f"{before.view}\n→ {after.view}" if s.check.view_changed else after.view
        table.add_row(
            s.when.astimezone().strftime("%Y-%m-%d"),
            escape(s.topic),
            escape(view),
            f"{before.confidence}% → {after.confidence}%",
        )
    console.print(table)

    changed = sum(s.check.view_changed for s in saved)
    up = sum(s.check.confidence_change > 0 for s in saved)
    down = sum(s.check.confidence_change < 0 for s in saved)
    console.print(
        f"[dim]{len(saved)} position{'s' if len(saved) != 1 else ''}: you changed the view in {changed}, "
        f"grew more confident in {up} and less confident in {down}. "
        "Moving isn't better than holding; what matters is why.[/dim]"
    )


def ask_text(label: str, keep: str | None = None) -> str:
    """Prompt until something is typed. With keep, Enter returns that instead."""
    while True:
        text = Prompt.ask(f"[user]{label}[/]", console=console, default="", show_default=False).strip()
        if text:
            return text
        if keep is not None:
            return keep


def ask_confidence(label: str) -> int:
    """Prompt until the answer is a whole number from 0 to 100."""
    while True:
        confidence = parse_confidence(ask_text(label))
        if confidence is not None:
            return confidence
        console.print("[dim]Enter a whole number from 0 to 100.[/dim]")


async def run_position_check(
    orchestrator: ThinkingOrchestrator, view: str | None = None, save: bool = True
) -> None:
    """Commit to a position, answer one question about it, then revise."""
    before = Position(
        view=view or ask_text("Your view, in a sentence"),
        reason=ask_text("Your main reason (Enter to skip)", keep=""),
        confidence=ask_confidence("How confident are you? (0-100)"),
    )

    console.print("\n[dim]Finding one question...[/dim]")
    question, tailored = await interruptible(orchestrator.ask_about_position(before))
    console.print(Panel(escape(question), title="One question", border_style="cyan"))
    if not tailored:
        console.print("[dim](A standard question: the model did not give a usable one.)[/dim]")

    answer = ask_text("Your answer")
    console.print("\n[info]Now restate your position. Keeping it is as valid as changing it.[/info]")
    after = Position(
        view=ask_text("Your view now (Enter to keep it)", keep=before.view),
        reason=ask_text("Your main reason now (Enter to keep it)", keep=before.reason),
        # Asked fresh, with no default, so the number is a new judgement.
        confidence=ask_confidence("How confident are you now? (0-100)"),
    )

    check = PositionCheck(before, question, answer, after)
    orchestrator.record_position_check(check)
    print_position_check(check)
    if save:
        try:
            path = save_check(orchestrator.active_session.topic, check)
            console.print(f"[dim]Saved to {escape(str(path))}. See /history.[/dim]")
        except OSError as e:
            console.print(f"[yellow]Could not save this position: {escape(str(e))}[/yellow]")


async def run_interactive_session():
    """Run an interactive thinking session."""
    print_welcome()

    try:
        client = OpenRouterClient()
    except ValueError as e:
        console.print(f"[red]Error: {escape(str(e))}[/red]")
        console.print("[dim]Please set OPENROUTER_API_KEY environment variable[/dim]")
        return

    config = load_config()
    try:
        router_type = RouterType(config.default_router)
    except ValueError:
        router_type = RouterType.HEURISTIC
        console.print(f"[yellow]Unknown router {escape(repr(config.default_router))} in your settings; using heuristic.[/yellow]")
    orchestrator = ThinkingOrchestrator(client, model=config.default_model, router_type=router_type)

    # Get initial topic
    console.print("\n[bold]What would you like to think about?[/bold]")
    try:
        topic = Prompt.ask("[user]Topic[/]")
    except (EOFError, KeyboardInterrupt):
        console.print()
        return

    if not topic.strip():
        console.print("[dim]No topic provided. Exiting.[/dim]")
        return

    session = orchestrator.start_session(topic, ThinkingMode.ADAPTIVE)
    console.print(f"\n[info]Started thinking session on: {escape(topic)}[/info]")
    console.print("[info]Mode: adaptive (agents chosen based on your input)[/info]")
    console.print(f"[info]Router: {orchestrator.router_type.value}[/info]")

    current_mode = ThinkingMode.ADAPTIVE
    current_agent: str | None = None
    last_routing_trace: RoutingTrace | None = None
    show_routing_traces = config.show_routing_traces

    # Callbacks for adaptive mode
    async def on_agent_response(response: AgentResponse):
        print_agent_response(response)

    async def on_routing_trace(trace: RoutingTrace):
        nonlocal last_routing_trace
        last_routing_trace = trace
        if show_routing_traces:
            print_routing_trace(trace, verbose=False)

    while True:
        try:
            console.print()
            user_input = Prompt.ask("[user]You[/]")

            if not user_input.strip():
                continue

            # Handle commands
            if user_input.startswith("/"):
                cmd_parts = user_input[1:].split(maxsplit=1) or ["help"]
                cmd = cmd_parts[0].lower()
                arg = cmd_parts[1] if len(cmd_parts) > 1 else None

                if cmd == "quit" or cmd == "exit":
                    console.print("\n[info]Thanks for thinking with us![/info]")
                    break

                elif cmd == "help":
                    print_welcome()

                elif cmd == "agents":
                    print_agents_table(orchestrator.list_agents())

                elif cmd == "mode":
                    if arg in ["single", "parallel", "adaptive"]:
                        current_mode = session.mode = ThinkingMode(arg)
                        if current_mode == ThinkingMode.SINGLE:
                            current_agent = current_agent or "socratic"
                            console.print(f"[info]Switched to single mode, talking to {current_agent}. Use /agent to change.[/info]")
                        else:
                            console.print(f"[info]Switched to {arg} mode[/info]")
                    else:
                        console.print("[dim]Available modes: single, parallel, adaptive[/dim]")

                elif cmd == "agent":
                    if arg in orchestrator.list_agents():
                        current_agent = arg
                        current_mode = session.mode = ThinkingMode.SINGLE
                        console.print(f"[info]Now talking to {arg}. Use /mode to change.[/info]")
                    else:
                        console.print(f"[dim]Unknown agent. Available: {', '.join(orchestrator.list_agents())}[/dim]")

                elif cmd == "synthesize":
                    style = arg or "default"
                    if style not in ["default", "memo", "outline", "debate", "todo"]:
                        console.print("[dim]Available styles: default, memo, outline, debate, todo[/dim]")
                        continue
                    console.print(f"\n[info]Synthesizing your thinking session (style: {style})...[/info]")
                    synthesis = await interruptible(orchestrator.synthesize_session(style=style))
                    print_synthesis(synthesis)

                elif cmd == "nextstep":
                    step = await interruptible(orchestrator.get_smallest_uncertainty_reducer())
                    console.print(Panel(escape(step), title="Smallest next step", border_style="magenta"))

                elif cmd == "summary":
                    summary = orchestrator.get_session_summary()
                    assumptions = summary.get("assumptions", {})
                    console.print(Panel(
                        f"[bold]Session:[/bold] {summary.get('id')}\n"
                        f"[bold]Topic:[/bold] {escape(summary.get('topic'))}\n"
                        f"[bold]Mode:[/bold] {summary.get('mode')}\n"
                        f"[bold]Router:[/bold] {summary.get('router')}\n"
                        f"[bold]Goal:[/bold] {escape(summary.get('goal'))}\n"
                        f"[bold]Turns:[/bold] {summary.get('turns')}\n"
                        f"[bold]Insights:[/bold] {summary.get('unique_insights')}\n"
                        f"[bold]Open Questions:[/bold] {summary.get('open_questions')}\n"
                        f"[bold]Assumptions:[/bold] {assumptions.get('total', 0)} total "
                        f"({assumptions.get('open', 0)} open, {assumptions.get('confirmed', 0)} confirmed, {assumptions.get('contested', 0)} contested)\n"
                        f"[bold]Constraints:[/bold] {summary.get('constraints')}\n"
                        f"[bold]Routing Decisions:[/bold] {summary.get('routing_decisions')}",
                        title="Session Summary",
                        border_style="green"
                    ))

                elif cmd == "reset":
                    console.print("\n[bold]What would you like to think about?[/bold]")
                    topic = Prompt.ask("[user]Topic[/]")
                    if topic.strip():
                        session = orchestrator.start_session(topic, current_mode)
                        last_routing_trace = None
                        console.print(f"[info]Started new session on: {escape(topic)}[/info]")

                elif cmd == "commit":
                    await run_position_check(orchestrator, arg, save=config.save_positions)

                elif cmd == "positions":
                    if not session.position_checks:
                        console.print("[dim]No positions yet. Use /commit to state one.[/dim]")
                    for check in session.position_checks:
                        print_position_check(check)

                elif cmd == "history":
                    saved, unreadable = load_checks()
                    print_history(saved, arg)
                    if unreadable:
                        console.print(f"[yellow]Skipped {unreadable} saved line(s) that could not be read.[/yellow]")

                # v0.2 Session Control Commands
                elif cmd == "pin":
                    if arg:
                        try:
                            assumption = orchestrator.pin_assumption(arg)
                            console.print(f"[green]Pinned assumption #{assumption.id}: {escape(arg)}[/green]")
                        except ValueError as e:
                            console.print(f"[red]Error: {escape(str(e))}[/red]")
                    else:
                        console.print("[dim]Usage: /pin <statement to mark as working assumption>[/dim]")

                elif cmd == "assumptions":
                    assumptions = orchestrator.get_assumptions()
                    print_assumptions_table(assumptions)

                elif cmd == "assume":
                    if arg:
                        parts = arg.split(maxsplit=1)
                        if len(parts) >= 2:
                            try:
                                assumption_id = int(parts[0])
                                status = parts[1].lower()
                                if status in ["open", "confirmed", "contested", "resolved"]:
                                    result = orchestrator.update_assumption(assumption_id, status=status)
                                    if result:
                                        console.print(f"[info]Updated assumption #{assumption_id} to {status}[/info]")
                                    else:
                                        console.print(f"[dim]Assumption #{assumption_id} not found[/dim]")
                                else:
                                    console.print("[dim]Valid statuses: open, confirmed, contested, resolved[/dim]")
                            except ValueError:
                                console.print("[dim]Usage: /assume <id> <status>[/dim]")
                        else:
                            console.print("[dim]Usage: /assume <id> <status>[/dim]")
                    else:
                        console.print("[dim]Usage: /assume <id> <status> (e.g., /assume 1 confirmed)[/dim]")

                elif cmd == "goal":
                    if arg:
                        try:
                            orchestrator.set_goal(arg)
                            console.print(f"[green]Goal set: {escape(arg)}[/green]")
                        except ValueError as e:
                            console.print(f"[red]Error: {escape(str(e))}[/red]")
                    else:
                        goal = orchestrator.get_goal()
                        if goal:
                            console.print(f"[info]Current goal: {escape(goal)}[/info]")
                        else:
                            console.print("[dim]No goal set. Usage: /goal <what we're optimizing for>[/dim]")

                elif cmd == "constraint":
                    if arg:
                        # Parse optional --category flag
                        category = "general"
                        content = arg
                        if "--category=" in arg:
                            parts = arg.split("--category=")
                            content = parts[0].strip()
                            category_part = parts[1].split()[0] if parts[1] else "general"
                            if category_part in ["time", "money", "ethics", "scope", "technical"]:
                                category = category_part
                            # Get remaining content after category
                            remaining = parts[1].split(maxsplit=1)
                            if len(remaining) > 1:
                                content = content + " " + remaining[1] if content else remaining[1]
                        try:
                            constraint = orchestrator.add_constraint(content.strip(), category)
                            console.print(f"[green]Added constraint #{constraint.id} ({category}): {escape(content.strip())}[/green]")
                        except ValueError as e:
                            console.print(f"[red]Error: {escape(str(e))}[/red]")
                    else:
                        console.print("[dim]Usage: /constraint <content> [--category=time|money|ethics|scope|technical][/dim]")

                elif cmd == "constraints":
                    constraints = orchestrator.get_constraints()
                    print_constraints_table(constraints)

                elif cmd == "router":
                    if arg:
                        try:
                            router_type = RouterType(arg.lower())
                            orchestrator.set_router(router_type)
                            console.print(f"[info]Switched to {router_type.value} router[/info]")
                        except ValueError:
                            console.print("[dim]Available routers: heuristic, llm, hybrid[/dim]")
                    else:
                        router_info = orchestrator.get_router_info()
                        console.print(f"[info]Current router: {router_info['type']} - {router_info['description']}[/info]")

                elif cmd == "trace":
                    if last_routing_trace:
                        print_routing_trace(last_routing_trace, verbose=True)
                    else:
                        console.print("[dim]No routing trace available yet. Send a message in adaptive mode first.[/dim]")

                elif cmd == "traces":
                    # Toggle routing trace display
                    show_routing_traces = not show_routing_traces
                    status = "on" if show_routing_traces else "off"
                    console.print(f"[info]Routing trace display: {status}[/info]")

                else:
                    console.print(f"[dim]Unknown command: {escape(cmd)}. Type /help for help.[/dim]")

                continue

            # Process thinking input based on mode
            console.print("\n[dim]Thinking...[/dim]")

            if current_mode == ThinkingMode.SINGLE and current_agent:
                response = await interruptible(orchestrator.think_with_agent(
                    user_input,
                    current_agent,
                ))
                print_agent_response(response)

            elif current_mode == ThinkingMode.PARALLEL:
                responses = await interruptible(orchestrator.think_parallel(user_input))
                for response in responses:
                    print_agent_response(response)

            else:  # ADAPTIVE
                responses, trace = await interruptible(orchestrator.think_adaptive(
                    user_input,
                    on_agent_response=on_agent_response,
                    on_routing_trace=on_routing_trace,
                ))

        except KeyboardInterrupt:
            console.print("\n\n[info]Interrupted. Type /quit to exit.[/info]")

        except EOFError:  # Input closed: every later prompt would fail too.
            break

        except Exception as e:
            console.print(f"[red]Error: {escape(str(e))}[/red]")


def main():
    """Main entry point."""
    signal.signal(signal.SIGINT, _on_sigint)
    asyncio.run(run_interactive_session())


if __name__ == "__main__":
    main()
