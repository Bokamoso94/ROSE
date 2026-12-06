"""
ROSE Text-to-Speech using edge-tts
Microsoft Edge's natural neural voices - free, high quality, feminine options.
"""

from __future__ import annotations

import asyncio
import re
import tempfile
import os
import array
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import edge_tts
import miniaudio
import pyaudio


# Emoji regex pattern - matches emoji characters, variation selectors,
# zero-width joiners, skin tone modifiers, and regional indicators
_EMOJI_PATTERN = re.compile(
    r"[\U0001F600-\U0001F64F"      # Emoticons
    r"\U0001F300-\U0001F5FF"        # Misc Symbols and Pictographs
    r"\U0001F680-\U0001F6FF"        # Transport and Map Symbols
    r"\U0001F700-\U0001F77F"        # Alchemical Symbols
    r"\U0001F780-\U0001F7FF"        # Geometric Shapes Extended
    r"\U0001F800-\U0001F8FF"        # Supplemental Arrows-C
    r"\U0001F900-\U0001F9FF"        # Supplemental Symbols and Pictographs
    r"\U0001FA00-\U0001FA6F"        # Chess Symbols, etc.
    r"\U0001FA70-\U0001FAFF"        # Symbols and Pictographs Extended-A
    r"\U00002600-\U000026FF"        # Miscellaneous Symbols
    r"\U00002700-\U000027BF"        # Dingbats
    r"\U0001F1E6-\U0001F1FF"        # Regional Indicators (flags)
    r"\U0000FE0F\U0000FE0E"         # Variation Selectors
    r"\U0000200D"                    # Zero Width Joiner
    r"\U0001F3FB-\U0001F3FF"        # Skin Tone Modifiers
    r"]+",
    flags=re.UNICODE
)


def _clean_text_for_tts(text: str) -> str:
    """
    Remove emoji characters and their variation selectors from text.
    Preserves normal punctuation, words, sentence structure, and spacing.
    """
    if not text:
        return ""
    # Remove emoji sequences
    cleaned = _EMOJI_PATTERN.sub("", text)
    # Remove spaces before punctuation that were left by emoji removal
    # e.g., "Hello ," -> "Hello," | "Test ... !" -> "Test...!"
    cleaned = re.sub(r"\s+([.,!?;:])", r"\1", cleaned)
    # Collapse any double spaces created by removal
    cleaned = re.sub(r" {2,}", " ", cleaned)
    # Trim leading/trailing whitespace
    return cleaned.strip()


@dataclass
class VoiceSettings:
    """TTS voice configuration."""
    voice: str = "en-US-AriaNeural"      # Default: warm US female
    rate: str = "+0%"                    # Speed: -50% to +100%
    volume: str = "+0%"                  # Volume: -100% to +100%
    pitch: str = "+0Hz"                  # Pitch: -50Hz to +50Hz


# Recommended feminine voices for ROSE
RECOMMENDED_VOICES = {
    "aria_us": "en-US-AriaNeural",       # Warm, conversational US female (DEFAULT)
    "sonia_uk": "en-GB-SoniaNeural",     # Warm UK female
    "jenny_us": "en-US-JennyNeural",     # Friendly US female
    "natasha_au": "en-AU-NatashaNeural", # Warm Australian female
    "libby_gb": "en-GB-LibbyNeural",     # Professional UK female
    "michelle_us": "en-US-MichelleNeural", # Calm US female
}


class TTSEngine:
    """Edge TTS wrapper for ROSE."""

    def __init__(self, settings: VoiceSettings | None = None):
        self.settings = settings or VoiceSettings()
        self._temp_dir = Path(tempfile.gettempdir()) / "rose_tts"
        self._temp_dir.mkdir(exist_ok=True)

    async def speak(self, text: str, settings: VoiceSettings | None = None) -> Path | None:
        """
        Convert text to speech and save to a temporary file.
        Returns the path to the generated audio file, or None if no speakable text.
        """
        # Clean emoji from text before sending to TTS
        cleaned_text = _clean_text_for_tts(text)
        if not cleaned_text:
            # No speakable text after cleaning - skip audio generation
            return None

        s = settings or self.settings
        communicate = edge_tts.Communicate(
            text=cleaned_text,
            voice=s.voice,
            rate=s.rate,
            volume=s.volume,
            pitch=s.pitch,
        )

        # Generate unique filename
        import uuid
        output_path = self._temp_dir / f"rose_{uuid.uuid4().hex}.mp3"

        await communicate.save(str(output_path))
        return output_path

    async def speak_and_play(self, text: str, settings: VoiceSettings | None = None) -> None:
        """Speak text and play it immediately (blocking)."""
        audio_path = await self.speak(text, settings)
        if audio_path is None:
            return  # No speakable text, skip playback
        try:
            await self._play_audio(audio_path)
        finally:
            # Clean up after playing (even if playback fails)
            try:
                audio_path.unlink()
            except OSError:
                pass

    async def _play_audio(self, audio_path: Path) -> None:
        """Play audio file (MP3) using miniaudio for decoding and pyaudio for blocking playback."""
        import platform
        system = platform.system()

        if system == "Windows":
            # Decode MP3 to PCM using miniaudio, then play with pyaudio (blocking)
            await self._play_audio_windows(audio_path)
        elif system == "Darwin":  # macOS
            await asyncio.create_subprocess_exec("afplay", str(audio_path))
        else:  # Linux
            await asyncio.create_subprocess_exec("mpv", "--no-video", str(audio_path))

    async def _play_audio_windows(self, audio_path: Path) -> None:
        """Play MP3 on Windows using miniaudio + pyaudio (blocking until complete)."""
        loop = asyncio.get_event_loop()

        def _play_blocking():
            """Synchronous playback - runs in thread pool."""
            try:
                # Decode entire MP3 to PCM samples
                stream = miniaudio.stream_file(
                    str(audio_path),
                    sample_rate=44100,
                    nchannels=2,
                    output_format=miniaudio.SampleFormat.SIGNED16,
                )
                all_data = array.array('h')
                for chunk in stream:
                    all_data.extend(chunk)

                if not all_data:
                    return  # No audio data

                # Play with pyaudio (blocking)
                p = pyaudio.PyAudio()
                try:
                    stream_out = p.open(
                        format=pyaudio.paInt16,
                        channels=2,
                        rate=44100,
                        output=True,
                    )
                    stream_out.write(all_data.tobytes())
                    stream_out.stop_stream()
                    stream_out.close()
                finally:
                    p.terminate()
            except Exception as e:
                # Log error but don't crash ROSE
                print(f"   (TTS playback error: {e})")

        await loop.run_in_executor(None, _play_blocking)

    def set_voice(self, voice_key: str) -> bool:
        """Set voice by key from RECOMMENDED_VOICES."""
        if voice_key in RECOMMENDED_VOICES:
            self.settings.voice = RECOMMENDED_VOICES[voice_key]
            return True
        # Allow direct voice ID
        self.settings.voice = voice_key
        return True

    def adjust_for_mode(self, mode: str) -> VoiceSettings:
        """Return adjusted settings for a personality mode."""
        adjustments = {
            "friend": {"rate": "+5%", "pitch": "+5Hz"},
            "personal_assistant": {"rate": "+0%", "pitch": "+0Hz"},
            "professional_secretary": {"rate": "-5%", "pitch": "-5Hz"},
            "researcher": {"rate": "+0%", "pitch": "+0Hz"},
            "technical_expert": {"rate": "+0%", "pitch": "+0Hz"},
        }
        adj = adjustments.get(mode, {})
        return VoiceSettings(
            voice=self.settings.voice,
            rate=adj.get("rate", self.settings.rate),
            volume=self.settings.volume,
            pitch=adj.get("pitch", self.settings.pitch),
        )

    @staticmethod
    def list_voices() -> list[dict]:
        """List all available edge-tts voices (async)."""
        # This is a helper - actual call is async
        pass

    async def list_available_voices(self) -> list[dict]:
        """Get all available voices from edge-tts."""
        voices = await edge_tts.list_voices()
        return [
            {
                "name": v["ShortName"],
                "locale": v["Locale"],
                "gender": v["Gender"],
                "friendly_name": f"{v['ShortName']} ({v['Locale']}, {v['Gender']})",
            }
            for v in voices
            if v["Gender"] == "Female"  # Filter for feminine voices
        ]


# ──────────────────────────────────────────────────────────────
# Singleton accessor
# ──────────────────────────────────────────────────────────────────

_tts_engine: TTSEngine | None = None


def get_tts(settings: VoiceSettings | None = None) -> TTSEngine:
    """Get or create the singleton TTS engine."""
    global _tts_engine
    if _tts_engine is None:
        _tts_engine = TTSEngine(settings)
    return _tts_engine