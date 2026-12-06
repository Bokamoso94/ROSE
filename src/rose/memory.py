"""
ROSE Memory System
JSON-based memory with user control commands:
- rose remember {fact}
- rose forget {topic}
- rose memory show
- rose memory clear {category}
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Any


@dataclass
class MemoryEntry:
    """A single memory entry."""
    category: str
    key: str
    value: str
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    updated_at: str = field(default_factory=lambda: datetime.now().isoformat())


class MemoryStore:
    """Manages ROSE's memory with user control."""

    CATEGORIES = [
        "user_preferences",
        "user_facts",
        "conversation_context",
        "tasks_and_reminders",
        "corrections",
    ]

    def __init__(self, file_path: str | Path = "memory/memory.json"):
        self.file_path = Path(file_path)
        self.file_path.parent.mkdir(parents=True, exist_ok=True)
        self._entries: dict[str, MemoryEntry] = {}
        self.load()

    def load(self) -> None:
        """Load memory from JSON file."""
        if self.file_path.exists():
            try:
                with open(self.file_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                self._entries = {
                    k: MemoryEntry(**v) for k, v in data.items()
                }
            except (json.JSONDecodeError, KeyError):
                self._entries = {}
        else:
            self._entries = {}
            self.save()  # create empty file

    def save(self) -> None:
        """Save memory to JSON file."""
        data = {k: asdict(v) for k, v in self._entries.items()}
        with open(self.file_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    def _make_key(self, category: str, key: str) -> str:
        return f"{category}:{key}"

    # ──────────────────────────────────────────────────────────────
    # Core operations
    # ──────────────────────────────────────────────────────────────

    def remember(self, category: str, key: str, value: str) -> str:
        """Store or update a memory entry."""
        if category not in self.CATEGORIES:
            return f"Unknown category: {category}. Valid: {', '.join(self.CATEGORIES)}"

        full_key = self._make_key(category, key)
        now = datetime.now().isoformat()

        if full_key in self._entries:
            entry = self._entries[full_key]
            entry.value = value
            entry.updated_at = now
        else:
            entry = MemoryEntry(category=category, key=key, value=value, created_at=now, updated_at=now)
            self._entries[full_key] = entry

        self.save()
        return f"Remembered: [{category}] {key} = {value}"

    def forget(self, category: str | None, key: str | None) -> str:
        """Forget a specific entry, all entries in a category, or everything."""
        if category is None and key is None:
            # Forget everything
            count = len(self._entries)
            self._entries.clear()
            self.save()
            return f"Cleared all memory ({count} entries)."

        if category and category not in self.CATEGORIES:
            return f"Unknown category: {category}"

        if category and key is None:
            # Forget entire category
            to_remove = [k for k in self._entries if k.startswith(f"{category}:")]
            for k in to_remove:
                del self._entries[k]
            self.save()
            return f"Cleared category '{category}' ({len(to_remove)} entries)."

        if category and key:
            full_key = self._make_key(category, key)
            if full_key in self._entries:
                del self._entries[full_key]
                self.save()
                return f"Forgot: [{category}] {key}"
            return f"Not found: [{category}] {key}"

        return "Specify a category, or use 'rose memory clear' to clear all."

    def get(self, category: str, key: str) -> str | None:
        """Get a specific memory value."""
        full_key = self._make_key(category, key)
        entry = self._entries.get(full_key)
        return entry.value if entry else None

    def get_category(self, category: str) -> dict[str, str]:
        """Get all entries in a category as {key: value}."""
        prefix = f"{category}:"
        return {
            k[len(prefix):]: v.value
            for k, v in self._entries.items()
            if k.startswith(prefix)
        }

    def get_all(self) -> dict[str, dict[str, str]]:
        """Get all memory organized by category."""
        result: dict[str, dict[str, str]] = {cat: {} for cat in self.CATEGORIES}
        for full_key, entry in self._entries.items():
            cat, key = full_key.split(":", 1)
            if cat in result:
                result[cat][key] = entry.value
        return result

    def search(self, query: str) -> list[MemoryEntry]:
        """Search memory values for a query string."""
        query_lower = query.lower()
        return [
            entry for entry in self._entries.values()
            if query_lower in entry.value.lower() or query_lower in entry.key.lower()
        ]

    # ──────────────────────────────────────────────────────────────
    # Context building for LLM
    # ──────────────────────────────────────────────────────────────

    def build_context(self, max_entries: int = 20) -> str:
        """Build a concise memory context string for the system prompt."""
        if not self._entries:
            return "(no memory yet)"

        # Prioritize user_facts and user_preferences
        priority_cats = ["user_facts", "user_preferences", "corrections"]
        lines = []

        for cat in priority_cats:
            cat_entries = self.get_category(cat)
            for key, value in cat_entries.items():
                lines.append(f"  • {key}: {value}")

        # Add other categories if space
        other_cats = [c for c in self.CATEGORIES if c not in priority_cats]
        for cat in other_cats:
            cat_entries = self.get_category(cat)
            for key, value in cat_entries.items():
                if len(lines) >= max_entries:
                    break
                lines.append(f"  • {key}: {value}")

        if not lines:
            return "(no relevant memory)"

        return "\n".join(lines[:max_entries])

    # ──────────────────────────────────────────────────────────────
    # Command parsing (user-facing)
    # ──────────────────────────────────────────────────────────────

    COMMAND_PATTERNS = [
        # rose remember {category} {key} {value}
        (r"^remember\s+(\w+)\s+(\w+)\s+(.+)$", "remember"),
        # rose forget {category} {key}
        (r"^forget\s+(\w+)\s+(\w+)$", "forget_key"),
        # rose forget {category}
        (r"^forget\s+(\w+)$", "forget_category"),
        # rose memory show
        (r"^memory\s+show$", "show"),
        # rose memory clear {category}
        (r"^memory\s+clear\s+(\w+)$", "clear_category"),
        # rose memory clear (all)
        (r"^memory\s+clear$", "clear_all"),
    ]

    def parse_command(self, text: str) -> tuple[str, list[str]] | None:
        """
        Parse a memory command from user input.
        Returns (action, args) or None if not a memory command.
        """
        text = text.strip().lower()
        if not text.startswith("rose "):
            return None

        # Remove "rose " prefix
        cmd_text = text[5:].strip()

        for pattern, action in self.COMMAND_PATTERNS:
            match = re.match(pattern, cmd_text)
            if match:
                return action, list(match.groups())

        return None

    def execute_command(self, text: str) -> str | None:
        """
        Execute a memory command if the text matches.
        Returns response string, or None if not a memory command.
        """
        parsed = self.parse_command(text)
        if not parsed:
            return None

        action, args = parsed

        if action == "remember":
            if len(args) >= 3:
                return self.remember(args[0], args[1], " ".join(args[2:]))
            return "Usage: rose remember <category> <key> <value>"

        elif action == "forget_key":
            return self.forget(args[0], args[1])

        elif action == "forget_category":
            return self.forget(args[0], None)

        elif action == "show":
            all_mem = self.get_all()
            if not any(all_mem.values()):
                return "Memory is empty."
            lines = ["**ROSE's Memory:**"]
            for cat, entries in all_mem.items():
                if entries:
                    lines.append(f"\n**{cat}:**")
                    for key, value in entries.items():
                        lines.append(f"  • {key}: {value}")
            return "\n".join(lines)

        elif action == "clear_category":
            return self.forget(args[0], None)

        elif action == "clear_all":
            return self.forget(None, None)

        return "Unknown memory command."


# ──────────────────────────────────────────────────────────────────
# Singleton accessor
# ──────────────────────────────────────────────────────────────────

_memory_store: MemoryStore | None = None


def get_memory(file_path: str | Path = "memory/memory.json") -> MemoryStore:
    """Get or create the singleton memory store."""
    global _memory_store
    if _memory_store is None:
        _memory_store = MemoryStore(file_path)
    return _memory_store