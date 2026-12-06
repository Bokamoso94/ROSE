"""
ROSE Speech-to-Text using faster-whisper
Local, fast, accurate speech recognition - no cloud required.
"""

from __future__ import annotations

import asyncio
import tempfile
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pyaudio
from faster_whisper import WhisperModel


@dataclass
class STTSettings:
    """STT configuration."""
    model_size: str = "base"           # tiny, base, small, medium, large-v3
    device: str = "auto"               # auto, cpu, cuda
    compute_type: str = "auto"         # auto, int8, float16, float32
    language: str = "en"               # Language code
    beam_size: int = 5                 # Beam size for decoding
    vad_filter: bool = True            # Voice activity detection
    vad_parameters: dict = None        # VAD parameters
    silence_threshold: float = 0.0005  # RMS threshold for voice detection (0-1)

    def __post_init__(self):
        if self.vad_parameters is None:
            self.vad_parameters = {
                "threshold": 0.5,
                "min_speech_duration_ms": 250,
                "max_speech_duration_s": 30,
                "min_silence_duration_ms": 1000,
            }


# Audio recording settings
SAMPLE_RATE = 16000
CHANNELS = 1
CHUNK_SIZE = 1024
FORMAT = pyaudio.paInt16


class STTEngine:
    """Faster-Whisper wrapper for ROSE."""

    def __init__(self, settings: STTSettings | None = None):
        self.settings = settings or STTSettings()
        self._model: WhisperModel | None = None
        self._audio: pyaudio.PyAudio | None = None

    @property
    def model(self) -> WhisperModel:
        """Lazy-load the Whisper model."""
        if self._model is None:
            self._model = WhisperModel(
                self.settings.model_size,
                device=self.settings.device,
                compute_type=self.settings.compute_type,
            )
        return self._model

    @property
    def audio(self) -> pyaudio.PyAudio:
        """Get or create PyAudio instance."""
        if self._audio is None:
            self._audio = pyaudio.PyAudio()
        return self._audio

    def transcribe_file(self, audio_path: str | Path) -> str:
        """Transcribe an audio file."""
        segments, _ = self.model.transcribe(
            str(audio_path),
            language=self.settings.language,
            beam_size=self.settings.beam_size,
            vad_filter=self.settings.vad_filter,
            vad_parameters=self.settings.vad_parameters,
        )
        return " ".join(seg.text for seg in segments).strip()

    def transcribe_audio_data(self, audio_data: bytes, auto_gain: bool = True) -> str:
        """Transcribe raw audio bytes (16kHz, 16-bit mono) using numpy array."""
        # Convert bytes to numpy array (16-bit PCM -> float32)
        audio_array = np.frombuffer(audio_data, dtype=np.int16).astype(np.float32) / 32768.0

        # Auto-gain normalization for quiet microphones
        if auto_gain:
            max_amp = np.abs(audio_array).max()
            if max_amp > 0 and max_amp < 0.1:
                # Amplify to ~0.5 peak level
                target_peak = 0.5
                gain = target_peak / max_amp
                audio_array = audio_array * gain
                audio_array = np.clip(audio_array, -1.0, 1.0)

        # Transcribe directly from numpy array (bypasses av library)
        segments, _ = self.model.transcribe(
            audio_array,
            language=self.settings.language,
            beam_size=self.settings.beam_size,
            vad_filter=self.settings.vad_filter,
            vad_parameters=self.settings.vad_parameters,
        )
        return " ".join(seg.text for seg in segments).strip()

    def _save_wav(self, path: str, audio_data: bytes) -> None:
        """Save raw audio bytes as WAV file."""
        with wave.open(path, "wb") as wf:
            wf.setnchannels(CHANNELS)
            wf.setsampwidth(2)  # 16-bit
            wf.setframerate(SAMPLE_RATE)
            wf.writeframes(audio_data)

    # ──────────────────────────────────────────────────────────────
    # Live microphone recording
    # ──────────────────────────────────────────────────────────────

    def record_until_silence(
        self,
        max_duration: float = 30.0,
        silence_threshold: float = None,
        silence_duration: float = 1.5,
        initial_timeout: float = 10.0,
    ) -> bytes:
        """
        Record from microphone until silence detected.

        Two-phase recording:
        1. Wait up to `initial_timeout` seconds for first speech detection
        2. Once speech detected, continue until `silence_duration` of silence or `max_duration` total

        Returns raw audio bytes (empty if no speech detected within initial_timeout).
        """
        # Use settings default if not provided
        if silence_threshold is None:
            silence_threshold = self.settings.silence_threshold

        stream = self.audio.open(
            format=FORMAT,
            channels=CHANNELS,
            rate=SAMPLE_RATE,
            input=True,
            frames_per_buffer=CHUNK_SIZE,
        )

        frames = []
        silent_chunks = 0
        speech_detected = False

        silence_chunks_needed = int(silence_duration * SAMPLE_RATE / CHUNK_SIZE)
        max_chunks = int(max_duration * SAMPLE_RATE / CHUNK_SIZE)
        initial_chunks = int(initial_timeout * SAMPLE_RATE / CHUNK_SIZE)
        chunks_recorded = 0

        try:
            for _ in range(max_chunks):
                data = stream.read(CHUNK_SIZE, exception_on_overflow=False)
                frames.append(data)
                chunks_recorded += 1

                # Simple RMS-based voice activity detection
                audio_array = np.frombuffer(data, dtype=np.int16)
                rms = np.sqrt(np.mean(audio_array.astype(np.float32) ** 2))
                normalized_rms = rms / 32768.0  # Normalize to 0-1

                if normalized_rms >= silence_threshold:
                    speech_detected = True
                    silent_chunks = 0
                elif speech_detected:
                    # Only count silence AFTER speech has been detected
                    silent_chunks += 1
                    if silent_chunks >= silence_chunks_needed:
                        break
                else:
                    # Still waiting for initial speech - check initial timeout
                    if chunks_recorded >= initial_chunks:
                        # No speech detected within initial timeout
                        break

        finally:
            stream.stop_stream()
            stream.close()

        # Return empty bytes if no speech was ever detected
        if not speech_detected:
            return b""

        return b"".join(frames)

    async def listen_and_transcribe(
        self,
        max_duration: float = 30.0,
        silence_threshold: float = 0.01,
        silence_duration: float = 1.5,
    ) -> str:
        """Record from mic and transcribe (async wrapper)."""
        loop = asyncio.get_event_loop()
        audio_data = await loop.run_in_executor(
            None,
            self.record_until_silence,
            max_duration,
            silence_threshold,
            silence_duration,
        )
        return self.transcribe_audio_data(audio_data)

    def cleanup(self) -> None:
        """Clean up resources."""
        if self._audio:
            self._audio.terminate()
            self._audio = None


# ──────────────────────────────────────────────────────────────────
# Singleton accessor
# ──────────────────────────────────────────────────────────────────

_stt_engine: STTEngine | None = None


def get_stt(settings: STTSettings | None = None) -> STTEngine:
    """Get or create the singleton STT engine.

    If settings are provided and differ from current engine, a new engine is created.
    """
    global _stt_engine
    if _stt_engine is None:
        _stt_engine = STTEngine(settings)
    elif settings is not None:
        # Check if key settings differ
        curr = _stt_engine.settings
        if (curr.model_size != settings.model_size or
            curr.device != settings.device or
            curr.compute_type != settings.compute_type or
            curr.language != settings.language or
            curr.vad_filter != settings.vad_filter or
            curr.silence_threshold != settings.silence_threshold):
            # Settings changed - create new engine
            _stt_engine.cleanup()
            _stt_engine = STTEngine(settings)
    return _stt_engine