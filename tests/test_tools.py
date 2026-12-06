"""
Tests for ROSE Tool Registry and Read-Only File Tools
"""

from __future__ import annotations

import json
import tempfile
import os
import shutil
from pathlib import Path

import pytest

import sys
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from rose.tools.registry import (
    Tool,
    ToolResult,
    ToolRegistry,
    create_default_registry,
    READ_FILE_TOOL,
    LIST_DIRECTORY_TOOL,
    SEARCH_FILES_TOOL,
    resolve_safe_path,
    MAX_FILE_SIZE,
    MAX_SEARCH_RESULTS,
)


# Create a test directory within the project for temp files
TEST_DIR = Path(__file__).parent / "test_temp"
TEST_DIR.mkdir(exist_ok=True)


def cleanup_test_dir():
    """Clean up test temp directory."""
    if TEST_DIR.exists():
        shutil.rmtree(TEST_DIR)
    TEST_DIR.mkdir(exist_ok=True)


class TestPathSafety:
    """Tests for path safety validation."""

    def test_resolve_safe_path_within_allowed(self):
        """Test resolving a path within allowed directories."""
        # Use current directory which should be allowed
        result = resolve_safe_path(".")
        assert result.exists()
        assert result.is_dir()

    def test_resolve_safe_path_subdirectory(self):
        """Test resolving a subdirectory path."""
        result = resolve_safe_path("src")
        assert result.exists()
        assert result.is_dir()

    def test_resolve_safe_path_traversal_blocked(self):
        """Test that directory traversal is blocked."""
        with pytest.raises(ValueError, match="Directory traversal not allowed"):
            resolve_safe_path("../outside")

    def test_resolve_safe_path_outside_allowed(self):
        """Test that paths outside allowed dirs are blocked."""
        # Try to access system root - should fail
        with pytest.raises(ValueError, match="not within allowed directories"):
            resolve_safe_path("/")


class TestToolRegistry:
    """Tests for ToolRegistry."""

    def test_register_and_get(self):
        """Test registering and retrieving a tool."""
        registry = ToolRegistry()
        tool = Tool(
            name="test_tool",
            description="Test tool",
            parameters={"type": "object", "properties": {}},
            handler=lambda args: "ok",
        )
        registry.register(tool)

        retrieved = registry.get("test_tool")
        assert retrieved is tool

    def test_register_duplicate_raises(self):
        """Test that registering duplicate tool name raises."""
        registry = ToolRegistry()
        tool = Tool(
            name="test",
            description="Test",
            parameters={"type": "object", "properties": {}},
            handler=lambda args: "ok",
        )
        registry.register(tool)

        with pytest.raises(ValueError, match="already registered"):
            registry.register(tool)

    def test_get_nonexistent(self):
        """Test getting non-existent tool returns None."""
        registry = ToolRegistry()
        assert registry.get("nonexistent") is None

    def test_list_tools(self):
        """Test listing tools."""
        registry = ToolRegistry()
        tool1 = Tool(name="a", description="", parameters={}, handler=lambda a: None)
        tool2 = Tool(name="b", description="", parameters={}, handler=lambda a: None)
        registry.register(tool1)
        registry.register(tool2)

        tools = registry.list_tools()
        assert len(tools) == 2
        assert {t.name for t in tools} == {"a", "b"}

    def test_execute_success(self):
        """Test successful tool execution."""
        registry = ToolRegistry()
        tool = Tool(
            name="add",
            description="Add two numbers",
            parameters={
                "type": "object",
                "properties": {"a": {"type": "number"}, "b": {"type": "number"}},
                "required": ["a", "b"],
            },
            handler=lambda args: args["a"] + args["b"],
        )
        registry.register(tool)

        result = registry.execute("add", {"a": 2, "b": 3})
        assert result.success
        assert result.result == 5
        assert result.tool_name == "add"
        assert result.args == {"a": 2, "b": 3}

    def test_execute_not_found(self):
        """Test executing non-existent tool."""
        registry = ToolRegistry()
        result = registry.execute("nonexistent", {})
        assert not result.success
        assert "not found" in result.error

    def test_execute_disabled(self):
        """Test executing disabled tool."""
        registry = ToolRegistry()
        tool = Tool(
            name="disabled",
            description="",
            parameters={},
            handler=lambda a: None,
            enabled=False,
        )
        registry.register(tool)

        result = registry.execute("disabled", {})
        assert not result.success
        assert "disabled" in result.error

    def test_execute_validation_error(self):
        """Test execution with invalid arguments."""
        registry = ToolRegistry()
        tool = Tool(
            name="add",
            description="",
            parameters={
                "type": "object",
                "properties": {"a": {"type": "number"}},
                "required": ["a"],
            },
            handler=lambda args: args["a"],
        )
        registry.register(tool)

        # Missing required field
        result = registry.execute("add", {})
        assert not result.success
        assert "Invalid arguments" in result.error

    def test_execute_requires_confirmation(self):
        """Test tool requiring confirmation."""
        registry = ToolRegistry()
        tool = Tool(
            name="needs_confirm",
            description="",
            parameters={},
            handler=lambda args: "ok",
            requires_confirmation=True,
        )
        registry.register(tool)

        # Without confirmation
        result = registry.execute("needs_confirm", {})
        assert not result.success
        assert "confirmation" in result.error

        # With confirmation
        result = registry.execute("needs_confirm", {}, confirmed=True)
        assert result.success
        assert result.result == "ok"

    def test_audit_log(self):
        """Test audit logging."""
        import uuid
        # Use unique tool name to avoid cross-test pollution
        tool_name = f"test_audit_{uuid.uuid4().hex[:8]}"
        registry = ToolRegistry()
        tool = Tool(name=tool_name, description="", parameters={}, handler=lambda a: "ok")
        registry.register(tool)

        registry.execute(tool_name, {"x": 1})
        registry.execute(tool_name, {"x": 2})

        log = registry.get_audit_log()
        # Filter for our test tool only
        test_logs = [e for e in log if e["tool"] == tool_name]
        assert len(test_logs) == 2
        assert test_logs[0]["tool"] == tool_name
        assert test_logs[0]["args"] == {"x": 1}
        assert test_logs[0]["success"] is True


class TestReadFileTool:
    """Tests for read_file tool."""

    @pytest.fixture
    def registry(self):
        return create_default_registry()

    @pytest.fixture(autouse=True)
    def cleanup(self):
        cleanup_test_dir()
        yield
        cleanup_test_dir()

    @pytest.fixture
    def temp_file(self):
        """Create a temp file in the test directory."""
        file_path = TEST_DIR / "test_file.txt"
        file_path.write_text("Hello, world!\nThis is a test file.")
        yield str(file_path)
        if file_path.exists():
            file_path.unlink()

    def test_read_file_success(self, registry, temp_file):
        """Test reading a file successfully."""
        result = registry.execute("read_file", {"path": temp_file})
        assert result.success
        assert "Hello, world!" in result.result["content"]
        assert result.result["size"] > 0

    def test_read_file_not_found(self, registry):
        """Test reading non-existent file."""
        result = registry.execute("read_file", {"path": str(TEST_DIR / "nonexistent.txt")})
        assert not result.success
        assert "not found" in result.error.lower() or "not a file" in result.error.lower()

    def test_read_file_traversal_blocked(self, registry):
        """Test that path traversal is blocked."""
        result = registry.execute("read_file", {"path": "../../../etc/passwd"})
        assert not result.success

    def test_read_file_outside_allowed(self, registry):
        """Test reading file outside allowed directories."""
        result = registry.execute("read_file", {"path": "/etc/passwd"})
        assert not result.success

    def test_read_file_size_limit(self, registry):
        """Test file size limit enforcement."""
        # Create a large file in test dir
        large_path = TEST_DIR / "large_file.txt"
        large_path.write_text("x" * (MAX_FILE_SIZE + 100))
        try:
            result = registry.execute("read_file", {"path": str(large_path)})
            assert not result.success
            assert "too large" in result.error.lower()
        finally:
            if large_path.exists():
                large_path.unlink()


class TestListDirectoryTool:
    """Tests for list_directory tool."""

    def test_list_directory_success(self):
        """Test listing a directory."""
        registry = create_default_registry()
        result = registry.execute("list_directory", {"path": "src"})
        assert result.success
        assert result.result["directory"] is not None
        assert result.result["count"] >= 0
        assert isinstance(result.result["entries"], list)

    def test_list_directory_with_pattern(self):
        """Test listing with glob pattern."""
        registry = create_default_registry()
        result = registry.execute("list_directory", {"path": "src", "pattern": "*.py"})
        assert result.success
        for entry in result.result["entries"]:
            assert entry["name"].endswith(".py")

    def test_list_directory_recursive(self):
        """Test recursive listing."""
        registry = create_default_registry()
        result = registry.execute("list_directory", {"path": "src", "recursive": True})
        assert result.success
        # Should find files in subdirectories
        assert result.result["count"] >= 0

    def test_list_directory_not_found(self):
        """Test listing non-existent directory."""
        registry = create_default_registry()
        result = registry.execute("list_directory", {"path": "/nonexistent/dir"})
        assert not result.success

    def test_list_directory_not_a_dir(self):
        """Test listing a file path."""
        registry = create_default_registry()
        result = registry.execute("list_directory", {"path": "README.md"})
        assert not result.success

    def test_list_directory_traversal_blocked(self):
        """Test that path traversal is blocked."""
        registry = create_default_registry()
        result = registry.execute("list_directory", {"path": "../../"})
        assert not result.success

    def test_list_max_entries(self):
        """Test max_entries limit."""
        registry = create_default_registry()
        result = registry.execute("list_directory", {"path": "src", "max_entries": 5})
        assert result.success
        assert result.result["count"] <= 5


class TestSearchFilesTool:
    """Tests for search_files tool."""

    def test_search_files_by_name(self):
        """Test searching files by name pattern."""
        registry = create_default_registry()
        result = registry.execute("search_files", {"path": "src", "pattern": "*.py"})
        assert result.success
        assert result.result["count"] >= 0
        for entry in result.result["results"]:
            assert entry["path"].endswith(".py")

    def test_search_files_by_content(self):
        """Test searching files by content."""
        registry = create_default_registry()
        result = registry.execute(
            "search_files",
            {"path": "src", "pattern": "*.py", "content_query": "def "},
        )
        assert result.success
        assert result.result["content_query"] == "def "
        for entry in result.result["results"]:
            assert "snippet" in entry

    def test_search_files_case_insensitive(self):
        """Test case-insensitive content search."""
        registry = create_default_registry()
        result = registry.execute(
            "search_files",
            {"path": "src", "pattern": "*.py", "content_query": "ROSE", "case_sensitive": False},
        )
        assert result.success
        # Should find "ROSE" in files

    def test_search_files_case_sensitive(self):
        """Test case-sensitive content search."""
        registry = create_default_registry()
        result = registry.execute(
            "search_files",
            {"path": "src", "pattern": "*.py", "content_query": "rose", "case_sensitive": True},
        )
        assert result.success

    def test_search_files_max_results(self):
        """Test max_results limit."""
        registry = create_default_registry()
        result = registry.execute(
            "search_files",
            {"path": "src", "pattern": "*.py", "max_results": 3},
        )
        assert result.success
        assert result.result["count"] <= 3

    def test_search_files_not_found(self):
        """Test search with no matches."""
        registry = create_default_registry()
        result = registry.execute(
            "search_files",
            {"path": "src", "pattern": "*.nonexistent"},
        )
        assert result.success
        assert result.result["count"] == 0
        assert result.result["results"] == []

    def test_search_files_traversal_blocked(self):
        """Test that path traversal is blocked."""
        registry = create_default_registry()
        result = registry.execute("search_files", {"path": "../../"})
        assert not result.success


class TestToolOpenAIFormat:
    """Test OpenAI function calling format conversion."""

    def test_tool_to_openai_format(self):
        """Test Tool.to_openai_format()."""
        tool = Tool(
            name="test_tool",
            description="A test tool",
            parameters={
                "type": "object",
                "properties": {"arg": {"type": "string"}},
                "required": ["arg"],
            },
            handler=lambda a: None,
        )
        fmt = tool.to_openai_format()
        assert fmt["type"] == "function"
        assert fmt["function"]["name"] == "test_tool"
        assert fmt["function"]["description"] == "A test tool"
        assert "arg" in fmt["function"]["parameters"]["properties"]

    def test_registry_to_openai_format(self):
        """Test ToolRegistry.to_openai_format()."""
        registry = create_default_registry()
        formats = registry.to_openai_format()
        assert len(formats) == 3
        names = {f["function"]["name"] for f in formats}
        assert names == {"read_file", "list_directory", "search_files"}


if __name__ == "__main__":
    pytest.main([__file__, "-v"])