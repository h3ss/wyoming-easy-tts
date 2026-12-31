"""Bootstrap the protected default StyleTTS 2 model."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import urllib.request
from pathlib import Path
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


def download_styletts2_default(destination: str | Path) -> PackageImportResult:
    """Clone the official inference bundle and fetch the LJSpeech checkpoint."""
    destination = Path(destination).expanduser()
    destination.mkdir(parents=True, exist_ok=True)
    root = destination / DEFAULT_MODEL_ID
    checkpoint = root / "Models" / "LJSpeech" / "epoch_2nd_00100.pth"
    metadata = {
        "name": "StyleTTS2 LJSpeech",
        "engine": "styletts2",
        "checkpoint": "Models/LJSpeech/epoch_2nd_00100.pth",
        "config": "Models/LJSpeech/config.yml",
        "languages": ["en-US"],
        "diffusion_steps": 5,
        "speed_multiplier": 1.0,
    }
    if (root / "ljinference.py").is_file() and checkpoint.is_file():
        return PackageImportResult(model_id=DEFAULT_MODEL_ID, metadata=metadata, root=root)

    temporary = Path(tempfile.mkdtemp(prefix=".default-styletts2-", dir=destination))
    try:
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/NeuralVox/StyleTTS2.git", str(temporary)],
            check=True,
        )
        model_dir = temporary / "Models" / "LJSpeech"
        model_dir.mkdir(parents=True, exist_ok=True)
        for filename in ("config.yml", "epoch_2nd_00100.pth"):
            urllib.request.urlretrieve(
                f"https://huggingface.co/yl4579/StyleTTS2-LJSpeech/resolve/main/Models/LJSpeech/{filename}",
                model_dir / filename,
            )
        if root.exists():
            shutil.rmtree(root)
        temporary.replace(root)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return PackageImportResult(model_id=DEFAULT_MODEL_ID, metadata=metadata, root=root)
