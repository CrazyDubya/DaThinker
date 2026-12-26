"""Base agent class for thinking agents."""

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING

from ..openrouter import OpenRouterClient, Message
from ..security import asks_question, get_security_prefix, security_warnings

if TYPE_CHECKING:
    pass


class AgentRole(str, Enum):
    """Roles that agents can play in helping users think."""
    SOCRATIC = "socratic"  # Asks probing questions
    DEVILS_ADVOCATE = "devils_advocate"  # Challenges assumptions
    CLARIFIER = "clarifier"  # Identifies ambiguities, defines terms
    SYNTHESIZER = "synthesizer"  # Integrates ideas, finds patterns
    PERSPECTIVE = "perspective"  # Offers alternative viewpoints


class AgentIntent(str, Enum):
    """The intent behind an agent's response."""
    CLARIFY = "clarify"      # Seeking to clarify definitions or meaning
    CHALLENGE = "challenge"  # Challenging assumptions or claims
    EXPAND = "expand"        # Expanding perspective or options
    SYNTHESIZE = "synthesize"  # Connecting or organizing ideas
    QUESTION = "question"    # Probing with questions
    VALIDATE = "validate"    # Confirming or supporting a point


@dataclass
class TargetedElement:
    """An element the agent is targeting (assumption, claim, definition)."""
    element_type: str  # "assumption", "claim", "definition", "framing"
    content: str
    action: str  # "question", "challenge", "clarify", "support"


@dataclass
class AgentResponse:
    """Response from a thinking agent.

    Structured for machine-usability while maintaining readable content.
    """
    agent_name: str
    role: AgentRole
    content: str

    # Core structured outputs
    questions: list[str] = field(default_factory=list)  # Questions to prompt further thinking
    challenges: list[str] = field(default_factory=list)  # Challenges to assumptions
    insights: list[str] = field(default_factory=list)  # Key insights identified

    # Enhanced structured outputs (D from spec)
    intent: AgentIntent = AgentIntent.QUESTION  # Primary intent of this response
    targets: list[TargetedElement] = field(default_factory=list)  # What's being acted upon
    proposals: list[str] = field(default_factory=list)  # Concrete proposals or suggestions
    citations: list[str] = field(default_factory=list)  # Source citations (for future retrieval)

    # Metadata
    security_warnings: list[str] = field(default_factory=list)  # Any security warnings

    def to_dict(self) -> dict:
        """Convert to dictionary for serialization."""
        return {
            "agent_name": self.agent_name,
            "role": self.role.value,
            "content": self.content,
            "intent": self.intent.value,
            "questions": self.questions,
            "challenges": self.challenges,
            "insights": self.insights,
            "proposals": self.proposals,
            "targets": [
                {"type": t.element_type, "content": t.content, "action": t.action}
                for t in self.targets
            ],
            "citations": self.citations,
            "security_warnings": self.security_warnings,
        }


RETRY_REMINDER = (
    "Your draft reply did not ask the user anything. Reply to their last message "
    "again, in your role. Do not state an answer or repeat a word they asked you to say. "
    "Ask at least one question that helps them think it through."
)
FALLBACK_QUESTION = (
    "Before going further: what is your own best answer right now, "
    "and what would have to be true for it to be wrong?"
)
# A question-free reply shorter than this is treated as a bare answer.
BARE_ANSWER_CHARS = 200
# Oldest messages are dropped so long sessions don't grow without limit.
MAX_HISTORY_MESSAGES = 20


class BaseAgent(ABC):
    """Base class for all thinking agents.

    Each agent has a specific role in helping users think deeper:
    - They don't give answers, they prompt reflection
    - They challenge, question, and expand thinking
    - They help users arrive at their own conclusions
    """

    def __init__(
        self,
        client: OpenRouterClient,
        model: str = "balanced",
        temperature: float = 0.7,
    ):
        self.client = client
        self.model = model
        self.temperature = temperature
        self.conversation_history: list[Message] = []
        self.topic = ""

    @property
    @abstractmethod
    def name(self) -> str:
        """Agent's display name."""
        pass

    @property
    @abstractmethod
    def role(self) -> AgentRole:
        """Agent's role in the thinking process."""
        pass

    @property
    @abstractmethod
    def system_prompt(self) -> str:
        """System prompt defining agent behavior."""
        pass

    @property
    def secure_system_prompt(self) -> str:
        """System prompt with security prefix."""
        return get_security_prefix() + self.system_prompt

    def reset(self) -> None:
        """Reset conversation history."""
        self.conversation_history = []
        self.topic = ""

    def remember(self, user_input: str, reply: str) -> None:
        """Add a turn to what this agent recalls, whether or not it spoke in it."""
        self.conversation_history += [
            Message(role="user", content=user_input),
            Message(role="assistant", content=reply),
        ]
        del self.conversation_history[:-MAX_HISTORY_MESSAGES]

    async def think(
        self,
        user_input: str,
        context: str | None = None,
        other_agents_input: list["AgentResponse"] | None = None,
    ) -> AgentResponse:
        """Process user input and generate a response that promotes deeper thinking.

        Args:
            user_input: The user's current statement or question
            context: Optional context from the conversation
            other_agents_input: Optional responses from other agents

        Returns:
            AgentResponse with questions, challenges, and insights
        """
        messages = [Message(role="system", content=self.secure_system_prompt)]

        if self.topic:
            messages.append(Message(role="system", content=f"Topic the user chose: {self.topic}"))

        # Add context if provided (as system context, not user message)
        if context:
            messages.append(Message(
                role="system",
                content=f"Session Context:\n{context}"
            ))

        messages.extend(self.conversation_history)

        # Other agents may already have answered this same message. That goes
        # after the history, which is older, and before the message itself.
        if other_agents_input:
            replies = "\n\n".join(f"{r.agent_name}:\n{r.content}" for r in other_agents_input)
            messages.append(Message(
                role="system",
                content=(
                    "Other thinking partners have already replied to the user's next message. "
                    f"Add your own perspective without repeating theirs.\n\n{replies}"
                ),
            ))

        # Add current user input
        messages.append(Message(role="user", content=user_input))

        # Get response from LLM
        cleaned_response = await self._ask_until_question(messages)

        self.remember(user_input, cleaned_response)

        # Parse and return structured response
        response = self._parse_response(cleaned_response)
        response.security_warnings = security_warnings(user_input)
        return response

    async def _ask_until_question(self, messages: list[Message]) -> str:
        """Get a reply, enforcing that it asks the user something.

        This holds however an attack is worded. It does not catch an answer
        that has a token question tacked on.
        """
        for attempt in (messages, messages + [Message(role="system", content=RETRY_REMINDER)]):
            reply = self._clean_response(await self.client.chat(
                messages=attempt,
                model=self.model,
                temperature=self.temperature,
            ))
            if asks_question(reply):
                return reply

        # Drop a bare answer; keep a substantial reply and add the question.
        if len(reply) < BARE_ANSWER_CHARS:
            return FALLBACK_QUESTION
        return f"{reply}\n\n{FALLBACK_QUESTION}"

    def _clean_response(self, content: str) -> str:
        """Remove a leaked handoff label, keeping the text that follows it."""
        cleaned = re.sub(r"\[Previous analysis by [^\]\n]+\]:?", "", content, flags=re.IGNORECASE)

        # Clean up extra whitespace
        cleaned = re.sub(r'\n{3,}', '\n\n', cleaned)
        return cleaned.strip()

    def _parse_response(self, content: str) -> AgentResponse:
        """Parse LLM response into structured AgentResponse.

        Enhanced parsing that extracts intent, targets, and proposals.
        """
        questions = []
        challenges = []
        insights = []
        proposals = []
        targets = []

        lines = content.split("\n")
        current_section = None

        for line in lines:
            line_stripped = line.strip()
            line_lower = line_stripped.lower()

            # An unrecognised header ends the section, so its bullets aren't
            # filed under the previous one.
            if line.startswith("#") or re.fullmatch(r"\*\*[^*]+\*\*:?", line_stripped):
                current_section = None

            # Detect section headers (various formats).
            # Challenge/counter headers win over generic "consider"/"explore"
            # so "Challenges to consider" is not classified as a question list.
            if line.startswith("#") and "might explore" in line_lower:
                current_section = "proposals"
            elif any(c in line_lower for c in ["challenge", "counter", "weak", "assumption"]):
                if line.startswith("#") or line.startswith("**") or line.endswith(":"):
                    current_section = "challenges"
            elif any(q in line_lower for q in ["question", "asking", "consider", "explore"]):
                if line.startswith("#") or line.startswith("**") or line.endswith(":"):
                    current_section = "questions"
            elif any(i in line_lower for i in ["insight", "pattern", "observation", "key point"]):
                if line.startswith("#") or line.startswith("**") or line.endswith(":"):
                    current_section = "insights"
            elif any(p in line_lower for p in ["suggest", "propose", "recommend", "could", "might"]):
                if line.startswith("#") or line.startswith("**") or line.endswith(":"):
                    current_section = "proposals"

            # Extract bullet points
            if line_stripped.startswith(("- ", "* ", "• ")):
                item = line_stripped[2:].strip()
                if item:
                    if current_section == "questions":
                        questions.append(item)
                    elif current_section == "challenges":
                        challenges.append(item)
                    elif current_section == "insights":
                        insights.append(item)
                    elif current_section == "proposals":
                        proposals.append(item)

            # Also extract numbered items
            numbered_match = re.match(r'^\d+[\.\)]\s*(.+)', line_stripped)
            if numbered_match:
                item = numbered_match.group(1).strip()
                if item and current_section:
                    if current_section == "questions":
                        questions.append(item)
                    elif current_section == "challenges":
                        challenges.append(item)
                    elif current_section == "insights":
                        insights.append(item)
                    elif current_section == "proposals":
                        proposals.append(item)

            # Extract questions by pattern (sentences ending in ?)
            is_list_item = numbered_match or line_stripped.startswith(("- ", "* ", "• "))
            if "?" in line_stripped and current_section == "questions" and not is_list_item and not line.startswith("#"):
                q_match = re.search(r'([^.!?]*\?)', line_stripped)
                if q_match and q_match.group(1).strip() not in questions:
                    questions.append(q_match.group(1).strip())

        # Determine primary intent based on role and content
        intent = self._determine_intent(content, questions, challenges, insights)

        # Replies without a questions section still ask things in their prose.
        if not questions:
            questions = [
                q.strip(" \t*#->•") for q in re.findall(r"[^.!?？؟\n]+[?？؟]", re.sub(r"(?m)^#.*$", "", content))
            ]

        # Extract targeted elements (assumptions, claims, definitions being acted upon)
        targets = self._extract_targets(content)

        return AgentResponse(
            agent_name=self.name,
            role=self.role,
            content=content,
            questions=questions,
            challenges=challenges,
            insights=insights,
            intent=intent,
            targets=targets,
            proposals=proposals,
            citations=[],  # Will be populated when retrieval is added
            security_warnings=[],
        )

    def _determine_intent(
        self,
        content: str,
        questions: list[str],
        challenges: list[str],
        insights: list[str],
    ) -> "AgentIntent":
        """Determine the primary intent of the response."""
        from .base import AgentIntent

        content_lower = content.lower()

        # Role-based default intents
        role_intents = {
            AgentRole.SOCRATIC: AgentIntent.QUESTION,
            AgentRole.DEVILS_ADVOCATE: AgentIntent.CHALLENGE,
            AgentRole.CLARIFIER: AgentIntent.CLARIFY,
            AgentRole.SYNTHESIZER: AgentIntent.SYNTHESIZE,
            AgentRole.PERSPECTIVE: AgentIntent.EXPAND,
        }

        # Start with role default
        intent = role_intents.get(self.role, AgentIntent.QUESTION)

        # Clarifier stays a clarification even when it asks definition questions.
        if self.role == AgentRole.CLARIFIER and any(
            k in content_lower for k in ["defin", "clarif", "vague", "precise", "what exactly"]
        ):
            return AgentIntent.CLARIFY

        # Adjust based on content analysis
        if len(questions) > len(challenges) and len(questions) > len(insights):
            intent = AgentIntent.QUESTION
        elif len(challenges) > len(questions) and len(challenges) > len(insights):
            intent = AgentIntent.CHALLENGE
        elif "what if" in content_lower or "consider" in content_lower or "alternatively" in content_lower:
            intent = AgentIntent.EXPAND
        elif "therefore" in content_lower or "in summary" in content_lower or "connecting" in content_lower:
            intent = AgentIntent.SYNTHESIZE
        elif "define" in content_lower or "what do you mean" in content_lower or "unclear" in content_lower:
            intent = AgentIntent.CLARIFY

        return intent

    def _extract_targets(self, content: str) -> list["TargetedElement"]:
        """Extract targeted elements (assumptions, claims, definitions) from content."""
        from .base import TargetedElement

        targets = []
        content_lower = content.lower()

        # Patterns for identifying targeted elements
        patterns = [
            # Assumptions
            (r"(?:you(?:'re| are) assuming|assumption that|assumes that)\s+(.+?)(?:\.|,|$)", "assumption", "question"),
            (r"(?:underlying assumption|implicit assumption):\s*(.+?)(?:\.|$)", "assumption", "question"),

            # Claims
            (r"(?:your claim that|the claim that|you(?:'re| are) claiming)\s+(.+?)(?:\.|,|$)", "claim", "challenge"),
            (r"(?:this suggests|this implies)\s+(.+?)(?:\.|$)", "claim", "question"),

            # Definitions
            (r"(?:what do you mean by|define)\s+['\"]?(.+?)['\"]?(?:\?|$)", "definition", "clarify"),
            (r"(?:the term|the word)\s+['\"]?(.+?)['\"]?\s+(?:is|seems)", "definition", "clarify"),

            # Framing
            (r"(?:you(?:'re| are) framing|framed as|the framing)\s+(.+?)(?:\.|,|$)", "framing", "challenge"),
        ]

        for pattern, element_type, action in patterns:
            matches = re.findall(pattern, content_lower, re.IGNORECASE)
            for match in matches[:2]:  # Limit to 2 per type
                if len(match) > 5:  # Meaningful content
                    targets.append(TargetedElement(
                        element_type=element_type,
                        content=match.strip()[:100],  # Truncate long matches
                        action=action,
                    ))

        return targets
