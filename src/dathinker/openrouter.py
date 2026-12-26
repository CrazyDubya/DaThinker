"""OpenRouter API client for LLM interactions.

Security notes:
- API keys are never logged or printed
- HTTP headers are never logged (contain Authorization)
- Use ~/.config/dathinker/config.toml for secure key storage
"""

import asyncio
import json
import os
import httpx
import logging
from typing import AsyncIterator
from pydantic import BaseModel

from .security import clean_text


# Configure logging - NEVER log headers or API keys
logger = logging.getLogger(__name__)


class Message(BaseModel):
    """A chat message."""
    role: str  # "system", "user", or "assistant"
    content: str


def extract_json(reply: str) -> dict:
    """Read the JSON object in a model's reply, ignoring any text around it."""
    start = reply.find("{")
    if start < 0:
        raise ValueError("no JSON object in reply")
    return json.JSONDecoder().raw_decode(reply, start)[0]


def _error_message(status: int, data) -> str:
    error = data.get("error") if isinstance(data, dict) else None
    detail = error.get("message") if isinstance(error, dict) else error
    return f"HTTP {status}" + (f", {detail}" if detail else "")


class OpenRouterClient:
    """Async client for OpenRouter API.

    Security: This client handles sensitive API keys.
    - Never log self.headers (contains Authorization)
    - Never print self.api_key
    - Use get_api_key_preview() for debugging
    """

    BASE_URL = "https://openrouter.ai/api/v1"

    # Cost-effective models - cheap but good quality (paid tier)
    MODELS = {
        # Fast: For quick meta-decisions, agent selection
        "fast": "meta-llama/llama-3.1-8b-instruct",
        # Balanced: Good quality for agent responses (~$0.07/M input, $0.07/M output)
        "balanced": "meta-llama/llama-3.1-8b-instruct",
        # Reasoning: Better model for complex thinking (~$0.15/M input, $0.60/M output)
        "reasoning": "openai/gpt-4o-mini",
    }

    MAX_RETRIES = 4
    RETRY_DELAYS = [2, 4, 8]  # Seconds between attempts
    RETRY_STATUSES = {408, 429, 500, 502, 503, 504}

    def __init__(self, api_key: str | None = None):
        # Try to load from config first, then environment
        if api_key is None:
            try:
                from .config import get_api_key
                api_key = get_api_key()
            except ImportError:
                pass

        self.api_key = api_key or os.environ.get("OPENROUTER_API_KEY")
        if not self.api_key:
            raise ValueError(
                "OPENROUTER_API_KEY not found. Set it via:\n"
                "  1. ~/.config/dathinker/config.toml (recommended)\n"
                "  2. OPENROUTER_API_KEY environment variable"
            )

        # SECURITY: Never log these headers - they contain the API key
        self.headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/dathinker",
            "X-Title": "DaThinker",
        }

    def get_api_key_preview(self) -> str:
        """Get a safe preview of the API key for debugging (never log the full key)."""
        if not self.api_key:
            return "(not set)"
        if len(self.api_key) > 8:
            return f"{self.api_key[:4]}...{self.api_key[-4:]}"
        return "****"

    def _create_client(self) -> httpx.AsyncClient:
        """Create an httpx client.

        TLS verification must stay on: every request carries the API key.
        Behind a proxy with a private CA, set SSL_CERT_FILE instead.
        """
        return httpx.AsyncClient(timeout=90.0)

    @staticmethod
    def _prepare(messages: list[Message]) -> list[dict]:
        """Clean every outgoing message.

        Done here, not per caller, so history, session goals, router prompts
        and other agents' replies cannot bypass it.
        """
        return [{"role": m.role, "content": clean_text(m.content)} for m in messages]

    async def chat(
        self,
        messages: list[Message],
        model: str = "balanced",
        temperature: float = 0.7,
        max_tokens: int = 1024,
    ) -> str:
        """Send a chat completion request with retry logic."""

        model_id = self.MODELS.get(model, model)

        payload = {
            "model": model_id,
            "messages": self._prepare(messages),
            "temperature": temperature,
            "max_tokens": max_tokens,
        }

        error = ""
        for attempt in range(self.MAX_RETRIES):
            if attempt:
                await asyncio.sleep(self.RETRY_DELAYS[attempt - 1])
            try:
                async with self._create_client() as client:
                    response = await client.post(
                        f"{self.BASE_URL}/chat/completions",
                        headers=self.headers,
                        json=payload,
                    )
            except httpx.TransportError as e:  # timeouts, dropped connections, proxies
                error = f"{type(e).__name__}: {e}"
                continue

            try:
                data = response.json()
            except ValueError:
                data = None
            if response.is_success and isinstance(data, dict) and data.get("choices"):
                # Some providers send null content for an empty reply.
                return clean_text(data["choices"][0]["message"]["content"] or "")

            # OpenRouter also reports provider failures as HTTP 200 with an error body.
            error = _error_message(response.status_code, data)
            if not response.is_success and response.status_code not in self.RETRY_STATUSES:
                raise RuntimeError(f"OpenRouter request failed: {error}")

        raise RuntimeError(f"OpenRouter failed after {self.MAX_RETRIES} attempts: {error}")

    async def chat_stream(
        self,
        messages: list[Message],
        model: str = "balanced",
        temperature: float = 0.7,
        max_tokens: int = 1024,
    ) -> AsyncIterator[str]:
        """Stream a chat completion response."""

        model_id = self.MODELS.get(model, model)

        payload = {
            "model": model_id,
            "messages": self._prepare(messages),
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }

        async with self._create_client() as client:
            async with client.stream(
                "POST",
                f"{self.BASE_URL}/chat/completions",
                headers=self.headers,
                json=payload,
            ) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if line.startswith("data: "):
                        data = line[6:]
                        if data == "[DONE]":
                            break
                        try:
                            chunk = json.loads(data)
                            if delta := chunk["choices"][0].get("delta", {}).get("content"):
                                yield delta
                        except (json.JSONDecodeError, KeyError):
                            continue
