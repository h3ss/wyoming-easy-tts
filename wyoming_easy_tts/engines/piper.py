"""Piper engine adapter using the OHF Piper Python API."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Callable, Iterable

from ..models import ModelRecord
from .base import EngineAudio, EngineError, MemoryUsage


def _cuda_process_memory_bytes() -> int | None:
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    for line in result.stdout.splitlines():
        pid, _, memory = line.partition(",")
        if pid.strip() != str(os.getpid()):
            continue
        try:
            return int(memory.strip().split()[0]) * 1024 * 1024
        except (ValueError, IndexError):
            return None
    return None


class PiperAdapter:
    engine = "piper"

    def __init__(
        self,
        voice_factory: Callable[[str, bool], object] | None = None,
        use_cuda: bool = False,
        speed_multiplier: float = 1.0,
        syn_config_factory: Callable | None = None,
    ) -> None:
        if speed_multiplier <= 0:
            raise ValueError("Speed multiplier must be positive")
        self._voice_factory = voice_factory
        self._use_cuda = use_cuda
        self._speed_multiplier = speed_multiplier
        self._syn_config_factory = syn_config_factory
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
        if self._syn_config_factory is None:
            from piper_tts.config import SynthesisConfig

            self._syn_config_factory = SynthesisConfig
        syn_config = self._syn_config_factory(length_scale=1.0 / self._speed_multiplier)
        for chunk in self._voice.synthesize(text, syn_config=syn_config):
            yield EngineAudio(
                pcm=chunk.audio_int16_bytes,
                sample_rate=chunk.sample_rate,
                sample_width=chunk.sample_width,
                channels=chunk.sample_channels,
            )

    def memory_usage(self) -> MemoryUsage:
        process_rss = None
        try:
            import psutil

            process_rss = psutil.Process().memory_info().rss
        except ImportError:
            pass
        cuda_peak = _cuda_process_memory_bytes() if self._use_cuda else None
        return MemoryUsage(process_rss_bytes=process_rss, cuda_peak_bytes=cuda_peak)
