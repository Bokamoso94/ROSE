#!/usr/bin/env python3
"""
ROSE - Main Entry Point
A warm, conversational, capable personal assistant.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from rose.personality import get_personality, reload_personality
from rose.memory import get_memory
from rose.llm import NIMClient, NIMConfig
from rose.voice import get_tts, get_stt, VoiceSettings, STTSettings
from rose.tools import create_default_registry, Agent
from utils.config import get_config
from typing import Any


class Rose:
    """Main ROSE assistant class."""

    def __init__(self):
        self.personality = get_personality()
        self.memory = get_memory()

        # Load all config (YAML + env vars)
        cfg = get_config()

        # NIM client uses config model (from settings.yaml) with env var overrides
        nim_config = NIMConfig(
            endpoint=cfg.nim_endpoint,
            model=cfg.nim_model,
            api_key=cfg.nim_api_key,
            temperature=cfg.nim_temperature,
            max_tokens=cfg.nim_max_tokens,
            top_p=cfg.nim_top_p,
        )
        self.nim = NIMClient(nim_config)

        # Tool registry and agent
        self.tool_registry = create_default_registry()
        self.agent = Agent(self.nim, self.tool_registry)

        # TTS settings from config (settings.yaml)
        tts_settings = VoiceSettings(
            voice=cfg.voice_tts_voice,
            rate=cfg.voice_tts_rate,
            volume=cfg.voice_tts_volume,
            pitch=cfg.voice_tts_pitch,
        )
        self.tts = get_tts(tts_settings)

        # STT settings from config
        stt_settings = STTSettings(
            model_size=cfg.voice_stt_model_size,
            device=cfg.voice_stt_device,
            compute_type=cfg.voice_stt_compute_type,
            language=cfg.voice_stt_language,
            vad_filter=cfg.voice_stt_vad_filter,
            silence_threshold=cfg.voice_stt_silence_threshold,
        )
        self.stt = get_stt(stt_settings)

        # Conversation state
        self.history: list[dict[str, Any]] = []
        self.current_mode = "friend"
        self.running = False

    async def start(self) -> None:
        """Start ROSE - greet and enter main loop."""
        self.running = True

        # Initial greeting
        greeting = self.personality.get_greeting("auto")
        await self._respond(greeting)

        # Main interaction loop
        while self.running:
            try:
                # Get user input (voice or text)
                user_input = await self._get_user_input()

                if not user_input:
                    continue

                # Check for exit commands
                if self._is_exit_command(user_input):
                    await self._say_goodbye()
                    break

                # Check for memory commands
                memory_response = self.memory.execute_command(user_input)
                if memory_response:
                    await self._respond(memory_response)
                    continue

                # Process normally
                await self._process_input(user_input)

            except KeyboardInterrupt:
                await self._say_goodbye()
                break
            except Exception as e:
                await self._respond(f"Something went wrong: {e}. Let me try again.")

    async def _get_user_input(self) -> str:
        """Get input from user - voice first, falls back to text."""
        print("\n[Mic] Listening... (or press Enter to type)")

        # Try voice input - STT handles its own initial timeout internally
        try:
            loop = asyncio.get_event_loop()
            user_input = await loop.run_in_executor(None, self._listen_for_speech)
            if user_input:
                print(f"> You (voice): {user_input}")
                return user_input.strip()
            else:
                print("   (No speech detected - switching to text)")
        except Exception as e:
            print(f"   (Voice error: {e} - switching to text)")

        # Fallback to text input
        try:
            loop = asyncio.get_event_loop()
            user_input = await loop.run_in_executor(None, input, "> You (text): ")
            return user_input.strip()
        except EOFError:
            return ""

    def _listen_for_speech(self) -> str:
        """Listen for speech and return transcribed text (blocking, sync)."""
        print("   [Mic] Speak now... (waiting up to 10s for speech)")
        try:
            # Use synchronous methods: record then transcribe
            # record_until_silence now handles initial timeout internally
            # Uses settings.default silence_threshold (0.0005)
            audio_data = self.stt.record_until_silence(
                max_duration=30.0,
                silence_duration=1.5,
                initial_timeout=10.0,
            )
            if audio_data:
                text = self.stt.transcribe_audio_data(audio_data)
                if text and text.strip():
                    return text.strip()
        except Exception as e:
            print(f"   [Mic] Error: {e}")
        return ""

    def _is_exit_command(self, text: str) -> bool:
        """Check if user wants to exit."""
        exit_words = {"bye", "goodbye", "exit", "quit", "see you", "later rose"}
        text_lower = text.lower().strip()
        return any(word in text_lower for word in exit_words)

    async def _process_input(self, user_input: str) -> None:
        """Process user input through ROSE's pipeline with tool support."""
        # Detect personality mode
        self.current_mode = self.personality.detect_mode(user_input)

        # Build system prompt with memory and history
        memory_context = self.memory.build_context()
        history_text = self._format_history()

        system_prompt = self.personality.build_system_prompt(
            mode=self.current_mode,
            memory_context=memory_context,
            conversation_history=history_text,
        )

        # Get response from Agent (handles tool calls)
        response = await self.agent.run(
            user_message=user_input,
            system_prompt=system_prompt,
            history=self.history,
        )

        # Update history (Agent updates history internally with tool calls)
        # We need to reconstruct the final state - Agent returns only final text
        # For simplicity, add user and assistant messages
        self.history.append({"role": "user", "content": user_input})
        self.history.append({"role": "assistant", "content": response})

        # Keep history manageable
        if len(self.history) > 20:
            self.history = self.history[-20:]

        # Respond
        await self._respond(response)

        # Maybe learn something from the conversation
        self._maybe_learn(user_input, response)

    def _format_history(self) -> str:
        """Format recent history for system prompt (handles tool messages)."""
        if not self.history:
            return "(start of conversation)"

        lines = []
        for msg in self.history[-10:]:  # Last 10 messages
            role = msg.get("role", "unknown")
            if role == "user":
                lines.append(f"You: {msg.get('content', '')}")
            elif role == "assistant":
                content = msg.get("content", "")
                if content:
                    lines.append(f"Rose: {content}")
                # Tool calls are shown as [tool: name]
                tool_calls = msg.get("tool_calls", [])
                for tc in tool_calls:
                    name = tc.get("function", {}).get("name", "unknown")
                    args = tc.get("function", {}).get("arguments", "{}")
                    lines.append(f"[Rose called tool: {name}({args})]")
            elif role == "tool":
                name = msg.get("name", "unknown")
                content = msg.get("content", "")
                lines.append(f"[Tool {name} returned: {content[:200]}]")
        return "\n".join(lines)

    def _maybe_learn(self, user_input: str, response: str) -> None:
        """Extract and store useful facts from conversation."""
        # Simple heuristic: if user says "my name is..." or "I like..." etc.
        # This can be expanded later with LLM-based extraction
        pass

    async def _respond(self, text: str) -> None:
        """Speak and print ROSE's response."""
        print(f"[Rose] {text}")

        # Speak via TTS using engine's configured voice (from settings.yaml)
        # Personality mode adjustments (rate/pitch) are applied on top
        try:
            await self.tts.speak_and_play(text)
        except Exception as e:
            print(f"   (TTS error: {e})")

    async def _say_goodbye(self) -> None:
        """Say goodbye and cleanup."""
        goodbyes = [
            "Goodbye, {name}. Take care!",
            "See you later, {name}!",
            "Bye for now, {name}.",
            "Take care, {name}!",
        ]
        import random
        nickname = self.personality.next_nickname()
        goodbye = random.choice(goodbyes).format(name=nickname)

        await self._respond(goodbye)

        # Cleanup
        await self.nim.close()
        self.stt.cleanup()
        self.running = False


async def main():
    """Main entry point."""
    print("""
+==============================================================+
|                    ROSE - Personal Assistant                 |
|           Your Personal Assistant, Always Ready to Help      |
+==============================================================+
""")

    # Check for config reload flag
    if "--reload" in sys.argv:
        reload_personality()
        print("[OK] Personality config reloaded")

    rose = Rose()
    await rose.start()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n\n[Bye] Goodbye!")
    except Exception as e:
        print(f"\n[ERROR] Fatal error: {e}")
        sys.exit(1)