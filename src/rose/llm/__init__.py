"""
ROSE LLM Package
NVIDIA NIM client for chat completions with function calling support.
"""

from .nim_client import NIMClient, NIMConfig, ChatResponse, ToolCall

__all__ = ["NIMClient", "NIMConfig", "ChatResponse", "ToolCall"]