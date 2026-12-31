"""Shared inference components used by model adapters."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import Callable

from .engines.base import EngineError

_OMNIVOICE_AUDIO_TOKENIZER_FILES = (
    "audio_tokenizer/config.json",
    "audio_tokenizer/model.safetensors",
    "audio_tokenizer/preprocessor_config.json",
)


def _download_omnivoice_audio_tokenizer(target: Path) -> None:
    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id="k2-fsa/OmniVoice",
        local_dir=str(target),
        allow_patterns=["audio_tokenizer/*"],
    )


def ensure_omnivoice_audio_tokenizer(
    shared_dir: str | Path,
    downloader: Callable[[Path], None] | None = None,
) -> Path:
    """Ensure the common OmniVoice audio tokenizer exists in ``shared_dir``."""
    root = Path(shared_dir).expanduser()
    if all((root / name).is_file() for name in _OMNIVOICE_AUDIO_TOKENIZER_FILES):
        return root

    root.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=".omnivoice-components-", dir=root.parent))
    try:
        (downloader or _download_omnivoice_audio_tokenizer)(temporary)
        missing = [name for name in _OMNIVOICE_AUDIO_TOKENIZER_FILES if not (temporary / name).is_file()]
        if missing:
            raise EngineError(f"OmniVoice component download is missing: {', '.join(missing)}")
        root.mkdir(parents=True, exist_ok=True)
        target = root / "audio_tokenizer"
        if target.is_symlink() or target.is_file():
            target.unlink()
        elif target.exists():
            shutil.rmtree(target)
        (temporary / "audio_tokenizer").replace(target)
        return root
    finally:
        shutil.rmtree(temporary, ignore_errors=True)
