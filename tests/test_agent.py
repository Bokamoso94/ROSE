"""
Integration tests for ROSE Agent with tool calling.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from utils.config import get_config
from rose.llm import NIMClient, NIMConfig
from rose.tools import create_default_registry, Agent


@pytest.fixture
def nim_client():
    """Create NIM client with API key from config."""
    cfg = get_config()
    api_key = cfg.nim_api_key
    if not api_key:
        pytest.skip("NIM_API_KEY not set in config")
    config = NIMConfig(
        endpoint=cfg.nim_endpoint,
        model=cfg.nim_model,
        api_key=api_key,
        temperature=cfg.nim_temperature,
        max_tokens=cfg.nim_max_tokens,
        top_p=cfg.nim_top_p,
    )
    return NIMClient(config)


@pytest.fixture
def agent(nim_client):
    """Create Agent with default tool registry."""
    registry = create_default_registry()
    return Agent(nim_client, registry)


class TestAgentIntegration:
    """Integration tests for the Agent with real NIM endpoint."""

    @pytest.mark.asyncio
    async def test_agent_simple_chat(self, agent):
        """Test agent responds to simple chat without tools."""
        response = await agent.run(
            user_message="Hello, how are you?",
            system_prompt="You are Rose, a helpful assistant.",
            history=[],
        )
        assert isinstance(response, str)
        assert len(response) > 0
        print(f"Response: {response}")

    @pytest.mark.asyncio
    async def test_agent_read_file(self, agent):
        """Test agent can read a file using read_file tool."""
        response = await agent.run(
            user_message="Please read the file src/main.py and tell me what it does.",
            system_prompt="You are Rose. Use the read_file tool when asked to read files.",
            history=[],
        )
        assert isinstance(response, str)
        assert len(response) > 0
        # Should mention main.py content
        assert "main" in response.lower() or "rose" in response.lower() or "class" in response.lower()
        print(f"Response: {response}")

    @pytest.mark.asyncio
    async def test_agent_list_directory(self, agent):
        """Test agent can list a directory."""
        response = await agent.run(
            user_message="List the files in the src directory.",
            system_prompt="You are Rose. Use the list_directory tool when asked to list directories.",
            history=[],
        )
        assert isinstance(response, str)
        assert len(response) > 0
        print(f"Response: {response}")

    @pytest.mark.asyncio
    async def test_agent_search_files(self, agent):
        """Test agent can search for files."""
        response = await agent.run(
            user_message="Search for Python files containing 'NIMClient' in the src directory.",
            system_prompt="You are Rose. Use the search_files tool when asked to search.",
            history=[],
        )
        assert isinstance(response, str)
        assert len(response) > 0
        print(f"Response: {response}")

    @pytest.mark.asyncio
    async def test_agent_multi_tool(self, agent):
        """Test agent can use multiple tools in sequence."""
        response = await agent.run(
            user_message="First list the src/rose directory, then read the personality.py file.",
            system_prompt="You are Rose. Use tools as needed.",
            history=[],
        )
        assert isinstance(response, str)
        assert len(response) > 0
        print(f"Response: {response}")


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])