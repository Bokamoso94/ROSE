"""
ROSE Tool Registry
Provides a framework for registering, validating, and executing tools with safety controls.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional

import jsonschema


# ──────────────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────────────

# Allowed base directories for file operations (relative to project root or absolute)
ALLOWED_BASE_DIRS = [
    Path.cwd(),  # Project directory
    Path.home() / "Documents",
    Path.home() / "Desktop",
]

# Maximum file size to read (1 MB)
MAX_FILE_SIZE = 1024 * 1024

# Maximum search results
MAX_SEARCH_RESULTS = 50

# Audit log path
AUDIT_LOG_PATH = Path("memory/tool_audit.log")


# ──────────────────────────────────────────────────────────────────────
# Data Classes
# ──────────────────────────────────────────────────────────────────────

@dataclass
class Tool:
    """A callable tool with schema validation and safety metadata."""
    name: str
    description: str
    parameters: dict[str, Any]  # JSON Schema
    handler: Callable[[dict[str, Any]], Any]
    requires_confirmation: bool = False
    enabled: bool = True

    def validate_args(self, args: dict[str, Any]) -> tuple[bool, str]:
        """Validate arguments against the tool's JSON schema."""
        try:
            jsonschema.validate(instance=args, schema=self.parameters)
            return True, ""
        except jsonschema.ValidationError as e:
            return False, f"Invalid arguments: {e.message}"

    def to_openai_format(self) -> dict[str, Any]:
        """Convert to OpenAI function calling format."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


@dataclass
class ToolResult:
    """Result of a tool execution."""
    success: bool
    result: Any = None
    error: str | None = None
    tool_name: str = ""
    args: dict[str, Any] = field(default_factory=dict)
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())


# ──────────────────────────────────────────────────────────────────────
# Tool Registry
# ──────────────────────────────────────────────────────────────────────

class ToolRegistry:
    """Registry for managing and executing tools."""

    def __init__(self):
        self._tools: dict[str, Tool] = {}
        self._audit_log_path = AUDIT_LOG_PATH
        self._audit_log_path.parent.mkdir(parents=True, exist_ok=True)

    def register(self, tool: Tool) -> None:
        """Register a tool."""
        if tool.name in self._tools:
            raise ValueError(f"Tool '{tool.name}' already registered")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        """Get a tool by name."""
        return self._tools.get(name)

    def list_tools(self) -> list[Tool]:
        """List all registered tools."""
        return list(self._tools.values())

    def get_enabled_tools(self) -> list[Tool]:
        """List only enabled tools."""
        return [t for t in self._tools.values() if t.enabled]

    def to_openai_format(self) -> list[dict[str, Any]]:
        """Convert all enabled tools to OpenAI function calling format."""
        return [t.to_openai_format() for t in self.get_enabled_tools()]

    def execute(self, name: str, args: dict[str, Any], confirmed: bool = False) -> ToolResult:
        """Execute a tool with validation and audit logging."""
        tool = self._tools.get(name)
        if not tool:
            return ToolResult(
                success=False,
                error=f"Tool '{name}' not found",
                tool_name=name,
                args=args,
            )

        if not tool.enabled:
            return ToolResult(
                success=False,
                error=f"Tool '{name}' is disabled",
                tool_name=name,
                args=args,
            )

        # Validate arguments
        valid, error = tool.validate_args(args)
        if not valid:
            return ToolResult(
                success=False,
                error=error,
                tool_name=name,
                args=args,
            )

        # Check confirmation requirement
        if tool.requires_confirmation and not confirmed:
            return ToolResult(
                success=False,
                error=f"Tool '{name}' requires user confirmation",
                tool_name=name,
                args=args,
            )

        # Execute the tool
        try:
            result = tool.handler(args)
            tool_result = ToolResult(
                success=True,
                result=result,
                tool_name=name,
                args=args,
            )
        except Exception as e:
            tool_result = ToolResult(
                success=False,
                error=f"Tool execution failed: {type(e).__name__}: {e}",
                tool_name=name,
                args=args,
            )

        # Log to audit
        self._audit(tool_result)
        return tool_result

    def _audit(self, result: ToolResult) -> None:
        """Log tool execution to audit log."""
        log_entry = {
            "timestamp": result.timestamp,
            "tool": result.tool_name,
            "args": result.args,
            "success": result.success,
            "error": result.error,
        }
        try:
            with open(self._audit_log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(log_entry) + "\n")
        except Exception:
            pass  # Don't let audit failures break tool execution

    def get_audit_log(self, limit: int = 100) -> list[dict[str, Any]]:
        """Read recent audit log entries."""
        if not self._audit_log_path.exists():
            return []
        entries = []
        try:
            with open(self._audit_log_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        entries.append(json.loads(line))
        except Exception:
            return []
        return entries[-limit:]


# ──────────────────────────────────────────────────────────────────────
# Path Safety Helpers
# ──────────────────────────────────────────────────────────────────────

def resolve_safe_path(path: str | Path, base_dirs: list[Path] | None = None) -> Path:
    """
    Resolve a path and verify it's within allowed base directories.
    Raises ValueError if path is outside allowed directories or traversal is attempted.
    """
    if base_dirs is None:
        base_dirs = ALLOWED_BASE_DIRS

    # Resolve the requested path
    requested = Path(path).expanduser().resolve()

    # Check for directory traversal attempts
    if ".." in str(path):
        raise ValueError("Directory traversal not allowed")

    # Verify it's within an allowed base directory
    for base in base_dirs:
        base_resolved = base.resolve()
        try:
            requested.relative_to(base_resolved)
            return requested
        except ValueError:
            continue

    raise ValueError(
        f"Path '{path}' is not within allowed directories: "
        f"{[str(b) for b in base_dirs]}"
    )


# ──────────────────────────────────────────────────────────────────────
# Read-Only File Tools
# ──────────────────────────────────────────────────────────────────────

def _read_file_handler(args: dict[str, Any]) -> dict[str, Any]:
    """Read a file's contents."""
    path = resolve_safe_path(args["path"])

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    if not path.is_file():
        raise ValueError(f"Not a file: {path}")

    # Check file size
    size = path.stat().st_size
    if size > MAX_FILE_SIZE:
        raise ValueError(f"File too large: {size} bytes (max {MAX_FILE_SIZE})")

    # Read file
    try:
        content = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        # Try binary read for non-text files
        content = f"[Binary file, {size} bytes]"

    return {
        "path": str(path),
        "size": size,
        "content": content,
    }


def _list_directory_handler(args: dict[str, Any]) -> dict[str, Any]:
    """List contents of a directory."""
    path = resolve_safe_path(args.get("path", "."))

    if not path.exists():
        raise FileNotFoundError(f"Directory not found: {path}")
    if not path.is_dir():
        raise ValueError(f"Not a directory: {path}")

    # Parse options
    recursive = args.get("recursive", False)
    pattern = args.get("pattern", "*")
    max_entries = args.get("max_entries", 200)

    entries = []
    if recursive:
        for entry in path.rglob(pattern):
            if len(entries) >= max_entries:
                break
            rel = entry.relative_to(path)
            entries.append({
                "name": entry.name,
                "path": str(rel),
                "is_dir": entry.is_dir(),
                "size": entry.stat().st_size if entry.is_file() else None,
            })
    else:
        for entry in path.glob(pattern):
            if len(entries) >= max_entries:
                break
            entries.append({
                "name": entry.name,
                "path": entry.name,
                "is_dir": entry.is_dir(),
                "size": entry.stat().st_size if entry.is_file() else None,
            })

    return {
        "directory": str(path),
        "count": len(entries),
        "entries": entries,
    }


def _search_files_handler(args: dict[str, Any]) -> dict[str, Any]:
    """Search for files by name pattern and/or content."""
    path = resolve_safe_path(args.get("path", "."))
    pattern = args.get("pattern", "*")
    content_query = args.get("content_query")
    max_results = args.get("max_results", MAX_SEARCH_RESULTS)
    case_sensitive = args.get("case_sensitive", False)

    if not path.exists():
        raise FileNotFoundError(f"Path not found: {path}")

    results = []
    for entry in path.rglob(pattern):
        if len(results) >= max_results:
            break

        if not entry.is_file():
            continue

        # Check file size limit
        try:
            size = entry.stat().st_size
        except OSError:
            continue
        if size > MAX_FILE_SIZE:
            continue

        result = {
            "path": str(entry.relative_to(path)),
            "size": size,
        }

        # Content search if requested
        if content_query:
            try:
                text = entry.read_text(encoding="utf-8")
                if not case_sensitive:
                    text = text.lower()
                    content_query_lower = content_query.lower()
                else:
                    content_query_lower = content_query

                if content_query_lower in text:
                    # Include a snippet
                    idx = text.find(content_query_lower)
                    start = max(0, idx - 50)
                    end = min(len(text), idx + len(content_query_lower) + 50)
                    result["snippet"] = text[start:end]
                    results.append(result)
            except (UnicodeDecodeError, OSError):
                continue
        else:
            results.append(result)

    return {
        "search_path": str(path),
        "pattern": pattern,
        "content_query": content_query,
        "count": len(results),
        "results": results,
    }


# ──────────────────────────────────────────────────────────────────────
# Tool Definitions
# ──────────────────────────────────────────────────────────────────────

READ_FILE_TOOL = Tool(
    name="read_file",
    description="Read the contents of a file. Only works within allowed directories.",
    parameters={
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "Path to the file to read (relative to project or absolute within allowed dirs)",
            },
        },
        "required": ["path"],
        "additionalProperties": False,
    },
    handler=_read_file_handler,
    requires_confirmation=False,
)

LIST_DIRECTORY_TOOL = Tool(
    name="list_directory",
    description="List contents of a directory. Only works within allowed directories.",
    parameters={
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "Directory path (default: current directory)",
                "default": ".",
            },
            "recursive": {
                "type": "boolean",
                "description": "Recursively list subdirectories",
                "default": False,
            },
            "pattern": {
                "type": "string",
                "description": "Glob pattern to filter entries",
                "default": "*",
            },
            "max_entries": {
                "type": "integer",
                "description": "Maximum number of entries to return",
                "default": 200,
                "minimum": 1,
                "maximum": 1000,
            },
        },
        "additionalProperties": False,
    },
    handler=_list_directory_handler,
    requires_confirmation=False,
)

SEARCH_FILES_TOOL = Tool(
    name="search_files",
    description="Search for files by name pattern and/or content. Only works within allowed directories.",
    parameters={
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "Directory to search in (default: current directory)",
                "default": ".",
            },
            "pattern": {
                "type": "string",
                "description": "Glob pattern for filenames",
                "default": "*",
            },
            "content_query": {
                "type": "string",
                "description": "Optional text to search within file contents",
            },
            "max_results": {
                "type": "integer",
                "description": "Maximum results to return",
                "default": 50,
                "minimum": 1,
                "maximum": 200,
            },
            "case_sensitive": {
                "type": "boolean",
                "description": "Case-sensitive content search",
                "default": False,
            },
        },
        "additionalProperties": False,
    },
    handler=_search_files_handler,
    requires_confirmation=False,
)


# ──────────────────────────────────────────────────────────────────────
# Registry Factory
# ──────────────────────────────────────────────────────────────────────

def create_default_registry() -> ToolRegistry:
    """Create a tool registry with default read-only file tools."""
    registry = ToolRegistry()
    registry.register(READ_FILE_TOOL)
    registry.register(LIST_DIRECTORY_TOOL)
    registry.register(SEARCH_FILES_TOOL)
    return registry


# ──────────────────────────────────────────────────────────────────────
# Module Exports
# ──────────────────────────────────────────────────────────────────────

__all__ = [
    "Tool",
    "ToolResult",
    "ToolRegistry",
    "create_default_registry",
    "READ_FILE_TOOL",
    "LIST_DIRECTORY_TOOL",
    "SEARCH_FILES_TOOL",
    "resolve_safe_path",
]