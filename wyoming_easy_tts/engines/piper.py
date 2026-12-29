"""Piper engine adapter using the OHF Piper Python API."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Iterable

from ..models import ModelRecord
from .base import EngineAudio, EngineError, MemoryUsage


class PiperAdapter:
    engine = "piper"

    def __init__(
        self,
        voice_factory: Callable[[str, bool], object] | None = None,
        use_cuda: bool = False,
    ) -> None:
        self._voice_factory = voice_factory
        self._use_cuda = use_cuda
        self._voice = None

    def load(self, model: ModelRecord) -> None:
        checkpoint = Path(model.root) / model.metadata["checkpoint"]
        if not checkpoint.is_file():
            raise EngineError(f"Piper checkpoint does not exist: {checkpoint}")
        if self._voice_factory is None:
            try:
                from piper_tts import PiperVoice
            except ImportError as exc:
                raise EngineError("Install piper-tts to use the Piper adapter") from exc
            self._voice = PiperVoice.load(str(checkpoint), use_cuda=self._use_cuda)
        else:
            self._voice = self._voice_factory(str(checkpoint), self._use_cuda)

    def unload(self) -> None:
        self._voice = None

    def synthesize(self, text: str) -> Iterable[EngineAudio]:
        if self._voice is None:
            raise EngineError("Piper voice is not loaded")
        for chunk in self._voice.synthesize(text):
            yield EngineAudio(
                pcm=chunk.audio_int16_bytes,
                sample_rate=chunk.sample_rate,
                sample_width=chunk.sample_width,
                channels=chunk.sample_channels,
            )

    def memory_usage(self) -> MemoryUsage:
        try:
            import psutil
        except ImportError:
            return MemoryUsage()
        return MemoryUsage(process_rss_bytes=psutil.Process().memory_info().rss)
