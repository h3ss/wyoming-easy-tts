"""Common interface for TTS engine adapters."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Protocol

from ..models import ModelRecord


class EngineError(RuntimeError):
    """Raised when an engine cannot load or synthesize."""


@dataclass(frozen=True)
class EngineAudio:
    pcm: bytes
    sample_rate: int
    sample_width: int = 2
    channels: int = 1

    @property
    def seconds(self) -> float:
        return len(self.pcm) / (self.sample_rate * self.sample_width * self.channels)


@dataclass(frozen=True)
class MemoryUsage:
    process_rss_bytes: int | None = None
    cuda_peak_bytes: int | None = None


class EngineAdapter(Protocol):
    engine: str

    def load(self, model: ModelRecord) -> None: ...
    def unload(self) -> None: ...
    def synthesize(self, text: str) -> Iterable[EngineAudio]: ...
    def memory_usage(self) -> MemoryUsage: ...
