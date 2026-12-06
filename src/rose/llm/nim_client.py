"""
NVIDIA NIM Client for ROSE
HTTP client for chatting with NVIDIA NIM-hosted models.
Supports OpenAI-compatible function calling.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, AsyncIterator

import httpx


@dataclass
class NIMConfig:
    """NIM connection configuration."""
    endpoint: str = "https://integrate.api.nvidia.com/v1"
    model: str = "nvidia/nemotron-3-ultra"
    api_key: str | None = None
    temperature: float = 0.7
    max_tokens: int = 1024
    top_p: float = 0.9
    timeout: float = 60.0

    @classmethod
    def from_env(cls) -> "NIMConfig":
        """Load config from environment variables."""
        return cls(
            endpoint=os.getenv("NIM_ENDPOINT", "https://integrate.api.nvidia.com/v1"),
            model=os.getenv("NIM_MODEL", "nvidia/nemotron-3-ultra"),
            api_key=os.getenv("NIM_API_KEY"),
            temperature=float(os.getenv("NIM_TEMPERATURE", "0.7")),
            max_tokens=int(os.getenv("NIM_MAX_TOKENS", "1024")),
            top_p=float(os.getenv("NIM_TOP_P", "0.9")),
        )


@dataclass
class ToolCall:
    """A tool call from the model."""
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class ChatResponse:
    """Structured response from chat completion."""
    content: str | None
    tool_calls: list[ToolCall] | None
    finish_reason: str
    reasoning: str | None = None


class NIMClient:
    """Client for NVIDIA NIM chat completions API."""

    def __init__(self, config: NIMConfig | None = None):
        self.config = config or NIMConfig.from_env()
        self._client: httpx.AsyncClient | None = None

    @property
    def client(self) -> httpx.AsyncClient:
        if self._client is None:
            headers = {"Content-Type": "application/json"}
            if self.config.api_key:
                headers["Authorization"] = f"Bearer {self.config.api_key}"
            self._client = httpx.AsyncClient(
                base_url=self.config.endpoint,
                headers=headers,
                timeout=self.config.timeout,
            )
        return self._client

    async def close(self) -> None:
        if self._client:
            await self._client.aclose()
            self._client = None

    async def chat(
        self,
        messages: list[dict[str, Any]],
        system_prompt: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        stream: bool = False,
    ) -> ChatResponse | AsyncIterator[str]:
        """
        Send a chat completion request with optional function calling.

        Args:
            messages: List of {"role": "user|assistant|tool", "content": "...", "tool_calls": [...], "tool_call_id": "..."}
            system_prompt: Optional system prompt (prepended as system message)
            temperature: Override default temperature
            max_tokens: Override default max_tokens
            tools: List of tool definitions in OpenAI format
            tool_choice: "auto", "none", or {"type": "function", "function": {"name": "..."}}
            stream: If True, return async iterator of text chunks (no tool calls)

        Returns:
            ChatResponse with content and/or tool_calls (if stream=False)
            AsyncIterator of text chunks (if stream=True)
        """
        # Build messages with system prompt
        full_messages = []
        if system_prompt:
            full_messages.append({"role": "system", "content": system_prompt})
        full_messages.extend(messages)

        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": full_messages,
            "temperature": temperature if temperature is not None else self.config.temperature,
            "max_tokens": max_tokens if max_tokens is not None else self.config.max_tokens,
            "top_p": self.config.top_p,
            "stream": stream,
        }

        if tools:
            payload["tools"] = tools
        if tool_choice:
            payload["tool_choice"] = tool_choice

        if stream:
            return self._stream_chat(payload)
        else:
            return await self._single_chat(payload)

    async def _single_chat(self, payload: dict[str, Any]) -> ChatResponse:
        """Non-streaming chat completion with tool call support."""
        response = await self.client.post("/chat/completions", json=payload)
        response.raise_for_status()
        data = response.json()
        choice = data["choices"][0]
        message = choice["message"]

        tool_calls = None
        if message.get("tool_calls"):
            tool_calls = [
                ToolCall(
                    id=tc["id"],
                    name=tc["function"]["name"],
                    arguments=json.loads(tc["function"]["arguments"]),
                )
                for tc in message["tool_calls"]
            ]

        return ChatResponse(
            content=message.get("content"),
            tool_calls=tool_calls,
            finish_reason=choice["finish_reason"],
            reasoning=message.get("reasoning_content"),
        )

    async def _stream_chat(self, payload: dict[str, Any]) -> AsyncIterator[str]:
        """Streaming chat completion - yields text chunks (no tool calls in stream)."""
        async with self.client.stream("POST", "/chat/completions", json=payload) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if line.startswith("data: "):
                    data_str = line[6:]
                    if data_str.strip() == "[DONE]":
                        break
                    try:
                        data = json.loads(data_str)
                        delta = data["choices"][0]["delta"]
                        if "content" in delta and delta["content"]:
                            yield delta["content"]
                    except json.JSONDecodeError:
                        continue

    # ──────────────────────────────────────────────────────────────
    # Convenience methods for ROSE
    # ──────────────────────────────────────────────────────────────

    async def simple_chat(self, user_message: str, system_prompt: str) -> str:
        """One-shot chat with system prompt (returns text only)."""
        resp = await self.chat(
            messages=[{"role": "user", "content": user_message}],
            system_prompt=system_prompt,
        )
        return resp.content or ""

    async def chat_with_history(
        self,
        user_message: str,
        system_prompt: str,
        history: list[dict[str, Any]],
    ) -> ChatResponse:
        """Chat with conversation history, returns structured response."""
        messages = history + [{"role": "user", "content": user_message}]
        return await self.chat(messages=messages, system_prompt=system_prompt)


# ──────────────────────────────────────────────────────────────────
# Type hint for streaming
# ──────────────────────────────────────────────────────────────────

from typing import AsyncIterator