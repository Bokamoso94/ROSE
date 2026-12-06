"""
ROSE Voice I/O Package
Text-to-Speech (edge-tts) and Speech-to-Text (faster-whisper).
"""

from .tts import TTSEngine, VoiceSettings, RECOMMENDED_VOICES, get_tts
from .stt import STTEngine, STTSettings, get_stt

__all__ = [
    "TTSEngine",
    "VoiceSettings",
    "RECOMMENDED_VOICES",
    "get_tts",
    "STTEngine",
    "STTSettings",
    "get_stt",
]