"""
ROSE Personality Engine
Loads personality.yaml and provides helpers for:
- Greeting selection (time-aware, non-repeating)
- Mode detection and switching
- System prompt construction
- Nickname rotation
- Voice settings per mode
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml


@dataclass
class PersonalityConfig:
    """Loaded personality configuration."""
    identity: dict[str, Any]
    greetings: dict[str, list[str]]
    greeting_history_limit: int
    personality_modes: dict[str, dict[str, Any]]
    mode_switching: dict[str, Any]
    conversation: dict[str, Any]
    voice: dict[str, Any]
    memory: dict[str, Any]
    system_prompt_template: str
    nim: dict[str, Any]

    # Runtime state
    _greeting_history: list[str] = field(default_factory=list, init=False)
    _nickname_index: int = field(default=0, init=False)
    _last_nickname: str | None = field(default=None, init=False)

    @classmethod
    def load(cls, path: str | Path = "config/personality.yaml") -> "PersonalityConfig":
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        return cls(**data)

    # ──────────────────────────────────────────────────────────────
    # Nickname rotation
    # ──────────────────────────────────────────────────────────────

    def next_nickname(self) -> str:
        """Get next nickname in rotation, avoiding immediate repeats."""
        nicknames = self.identity["user_nicknames"]
        if not nicknames:
            return self.identity["user_name"]

        # Filter out the last used nickname
        available = [n for n in nicknames if n != self._last_nickname]
        if not available:
            available = nicknames  # fallback if only one nickname

        choice = random.choice(available)
        self._last_nickname = choice
        return choice

    # ──────────────────────────────────────────────────────────────
    # Greetings
    # ──────────────────────────────────────────────────────────────

    def _time_category(self) -> str:
        hour = datetime.now().hour
        if 5 <= hour < 12:
            return "morning"
        elif 12 <= hour < 17:
            return "midday"
        elif 17 <= hour < 22:
            return "evening"
        else:
            return "night"

    def get_greeting(self, context: str = "auto") -> str:
        """
        Get a context-appropriate greeting, avoiding recent repeats.

        context: "auto" (time-based), "returning", "casual", or a specific category
        """
        if context == "auto":
            category = self._time_category()
        else:
            category = context

        options = self.greetings.get(category, self.greetings.get("casual", ["Hello!"]))

        # Filter out recently used greetings
        available = [g for g in options if g not in self._greeting_history]
        if not available:
            available = options  # fallback: allow repeats if exhausted

        greeting_template = random.choice(available)
        nickname = self.next_nickname()
        greeting = greeting_template.format(name=nickname)

        # Update history
        self._greeting_history.append(greeting)
        if len(self._greeting_history) > self.greeting_history_limit:
            self._greeting_history.pop(0)

        return greeting

    # ──────────────────────────────────────────────────────────────
    # Personality Modes
    # ──────────────────────────────────────────────────────────────

    def detect_mode(self, user_input: str) -> str:
        """
        Detect personality mode from user input.
        Returns mode key: friend, personal_assistant, professional_secretary, researcher, technical_expert
        """
        user_lower = user_input.lower()
        triggers = self.mode_switching.get("explicit_trigger_phrases", {})

        # Check explicit triggers first (user says "as my secretary...")
        for mode, phrases in triggers.items():
            for phrase in phrases:
                if phrase in user_lower:
                    return mode

        # Heuristic detection from keywords
        scores = {mode: 0 for mode in self.personality_modes}

        # Technical expert keywords
        tech_keywords = ["code", "debug", "build", "refactor", "api", "function",
                         "class", "error", "exception", "deploy", "git", "docker",
                         "database", "sql", "algorithm", "architecture", "framework"]
        for kw in tech_keywords:
            if kw in user_lower:
                scores["technical_expert"] += 2

        # Researcher keywords
        research_keywords = ["research", "look up", "find out", "compare", "investigate",
                             "what is", "how does", "why does", "best way", "review",
                             "study", "analyze", "search", "browse"]
        for kw in research_keywords:
            if kw in user_lower:
                scores["researcher"] += 2

        # Professional secretary keywords
        secretary_keywords = ["email", "meeting", "schedule", "calendar", "draft",
                              "formal", "correspondence", "minutes", "agenda", "client"]
        for kw in secretary_keywords:
            if kw in user_lower:
                scores["professional_secretary"] += 2

        # Personal assistant keywords
        pa_keywords = ["remind", "organise", "organize", "plan", "todo", "task",
                       "shopping", "appointment", "timer", "alarm", "note down"]
        for kw in pa_keywords:
            if kw in user_lower:
                scores["personal_assistant"] += 2

        # Friend mode: casual chat, personal topics
        friend_keywords = ["chat", "talk", "how are", "what do you think",
                           "feel", "opinion", "joke", "story", "tired", "stressed",
                           "happy", "excited", "bored", "lonely"]
        for kw in friend_keywords:
            if kw in user_lower:
                scores["friend"] += 1

        # Default to friend if no strong signals
        best_mode = max(scores, key=scores.get)
        if scores[best_mode] == 0:
            return "friend"
        return best_mode

    def get_mode_guidance(self, mode: str) -> str:
        """Get the mode guidance text for system prompt."""
        mode_info = self.personality_modes.get(mode, self.personality_modes["friend"])
        return mode_info.get("description", "")

    # ──────────────────────────────────────────────────────────────
    # System Prompt Construction
    # ──────────────────────────────────────────────────────────────

    def build_system_prompt(
        self,
        mode: str,
        memory_context: str = "",
        conversation_history: str = ""
    ) -> str:
        """Build the full system prompt for the LLM."""
        nicknames = ", ".join(self.identity["user_nicknames"])
        template = self.system_prompt_template

        return template.format(
            user_name=self.identity["user_name"],
            nicknames=nicknames,
            current_mode=mode.replace("_", " ").title(),
            mode_guidance=self.get_mode_guidance(mode),
            memory_context=memory_context or "(none)",
            conversation_history=conversation_history or "(start of conversation)"
        )

    # ──────────────────────────────────────────────────────────────
    # Voice Settings
    # ──────────────────────────────────────────────────────────────

    def get_voice_settings(self, mode: str = "friend") -> dict[str, str]:
        """Get TTS voice settings for a mode."""
        base = {
            "voice": self.voice["primary_voice"],
            "rate": self.voice["rate"],
            "volume": self.voice["volume"],
            "pitch": self.voice["pitch"],
        }
        adjustments = self.voice.get("mode_adjustments", {}).get(mode, {})
        return {**base, **adjustments}

    # ──────────────────────────────────────────────────────────────
    # Conversation Helpers
    # ──────────────────────────────────────────────────────────────

    def should_ask_follow_up(self) -> bool:
        """Randomly decide whether to ask a follow-up question."""
        if not self.conversation.get("ask_follow_ups", True):
            return False
        prob = self.conversation.get("follow_up_probability", 0.3)
        return random.random() < prob

    def get_supportive_response(self) -> str:
        """Get a random supportive response for emotional moments."""
        responses = self.conversation.get("emotional_awareness", {}).get("supportive_responses", [])
        return random.choice(responses) if responses else "I'm here for you."


# ──────────────────────────────────────────────────────────────────
# Singleton accessor
# ──────────────────────────────────────────────────────────────────

_config: PersonalityConfig | None = None


def get_personality(config_path: str | Path = "config/personality.yaml") -> PersonalityConfig:
    """Get or create the singleton personality config."""
    global _config
    if _config is None:
        _config = PersonalityConfig.load(config_path)
    return _config


def reload_personality(config_path: str | Path = "config/personality.yaml") -> PersonalityConfig:
    """Force reload personality config (useful after editing YAML)."""
    global _config
    _config = PersonalityConfig.load(config_path)
    return _config