"""Bootstrap the protected default StyleTTS 2 model."""

from __future__ import annotations

from typing import Callable

from .models import ModelRecord, ModelRegistry
from .packages import PackageImportResult

DEFAULT_MODEL_ID = "default-styletts2-ljspeech"


class DefaultModelBootstrap:
    """Ensure the protected default exists through an injected downloader."""

    def __init__(
        self,
        registry: ModelRegistry,
        downloader: Callable[[], PackageImportResult],
    ) -> None:
        self._registry = registry
        self._downloader = downloader

    def ensure(self) -> ModelRecord:
        existing = self._registry.get(DEFAULT_MODEL_ID)
        if existing is not None:
            return existing
        result = self._downloader()
        return self._registry.register(
            DEFAULT_MODEL_ID,
            result.metadata,
            result.root,
            protected=True,
        )
