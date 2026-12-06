"""
ROSE Tool Executor
Bridges NIMClient tool calls with ToolRegistry for execution.
"""

from __future__ import annotations

from typing import Any

from rose.llm import NIMClient, ChatResponse, ToolCall
from rose.tools.registry import ToolRegistry, ToolResult


class ToolExecutor:
    """Executes tool calls from NIMClient using ToolRegistry."""

    def __init__(self, registry: ToolRegistry):
        self.registry = registry

    def execute_tool_call(self, tool_call: ToolCall, confirmed: bool = False) -> ToolResult:
        """Execute a single tool call."""
        return self.registry.execute(tool_call.name, tool_call.arguments, confirmed=confirmed)

    def execute_tool_calls(self, tool_calls: list[ToolCall], confirmed: bool = False) -> list[ToolResult]:
        """Execute multiple tool calls."""
        return [self.execute_tool_call(tc, confirmed) for tc in tool_calls]

    def format_tool_results(self, tool_calls: list[ToolCall], results: list[ToolResult]) -> list[dict[str, Any]]:
        """Format tool results for NIM message history."""
        messages = []
        for tool_call, result in zip(tool_calls, results):
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "name": tool_call.name,
                "content": json_result(result),
            })
        return messages


def json_result(result: ToolResult) -> str:
    """Convert ToolResult to JSON string for tool response."""
    import json
    if result.success:
        return json.dumps(result.result)
    else:
        return json.dumps({"error": result.error})


class Agent:
    """
    Simple agent loop: user message -> NIM -> tools -> NIM -> response.

    Usage:
        agent = Agent(nim_client, tool_registry)
        response = await agent.run(user_message, system_prompt, history)
    """

    def __init__(self, nim: NIMClient, registry: ToolRegistry, max_tool_rounds: int = 3):
        self.nim = nim
        self.executor = ToolExecutor(registry)
        self.max_tool_rounds = max_tool_rounds

    async def run(
        self,
        user_message: str,
        system_prompt: str,
        history: list[dict[str, Any]],
    ) -> str:
        """
        Run the agent loop and return final text response.

        Args:
            user_message: The user's input
            system_prompt: System prompt for this conversation
            history: Conversation history (list of message dicts)

        Returns:
            Final assistant response text
        """
        # Get available tools in OpenAI format
        tools = self.executor.registry.to_openai_format()

        # Build messages: history + user message
        messages = history + [{"role": "user", "content": user_message}]

        for round_num in range(self.max_tool_rounds):
            # Call NIM with tools
            response = await self.nim.chat(
                messages=messages,
                system_prompt=system_prompt,
                tools=tools if tools else None,
                tool_choice="auto" if tools else None,
            )

            # Add assistant message to history
            assistant_msg: dict[str, Any] = {"role": "assistant"}
            if response.content:
                assistant_msg["content"] = response.content
            if response.tool_calls:
                assistant_msg["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": json.dumps(tc.arguments),
                        },
                    }
                    for tc in response.tool_calls
                ]
            messages.append(assistant_msg)

            # If no tool calls, we're done
            if not response.tool_calls:
                return response.content or ""

            # Execute tool calls
            results = self.executor.execute_tool_calls(response.tool_calls)

            # Add tool results to messages
            tool_messages = self.executor.format_tool_results(response.tool_calls, results)
            messages.extend(tool_messages)

            # Check if any tool failed critically
            if any(not r.success for r in results):
                # Continue anyway - model will see the error
                pass

        # Max rounds reached - get final response without tools
        final_response = await self.nim.chat(
            messages=messages,
            system_prompt=system_prompt,
        )
        return final_response.content or ""


import json