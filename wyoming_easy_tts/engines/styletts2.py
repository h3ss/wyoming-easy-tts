"""StyleTTS 2 adapter using the official inference implementation."""

from __future__ import annotations

import importlib
import os
import sys
import types
from pathlib import Path
from typing import Callable, Iterable

from ..models import ModelRecord
from .base import EngineAudio, EngineError, MemoryUsage


def _load_official_inference(source_root: Path, use_cuda: bool):
    """Import the fork's inference module with local model paths."""
    import torch

    source_root = Path(source_root)
    if not (source_root / "ljinference.py").is_file():
        raise EngineError(f"StyleTTS 2 inference source not found: {source_root}")

    cached_path_module = types.ModuleType("cached_path")

    def cached_path(path: str) -> str:
        marker = "StyleTTS2-LJSpeech/"
        if marker in path:
            return str(source_root / path.split(marker, 1)[1])
        return path

    cached_path_module.cached_path = cached_path
    previous_cached_path = sys.modules.get("cached_path")
    previous_cwd = Path.cwd()
    previous_path = list(sys.path)
    previous_cuda_check = torch.cuda.is_available
    previous_torch_load = torch.load
    sys.modules["cached_path"] = cached_path_module
    sys.path.insert(0, str(source_root))
    os.chdir(source_root)
    if not use_cuda:
        torch.cuda.is_available = lambda: False

    def trusted_load(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return previous_torch_load(*args, **kwargs)

    torch.load = trusted_load
    sys.modules.pop("ljinference", None)
    try:
        module = importlib.import_module("ljinference")
    finally:
        os.chdir(previous_cwd)
        sys.path[:] = previous_path
        torch.cuda.is_available = previous_cuda_check
        torch.load = previous_torch_load
        if previous_cached_path is None:
            sys.modules.pop("cached_path", None)
        else:
            sys.modules["cached_path"] = previous_cached_path
    device = "cuda" if use_cuda and torch.cuda.is_available() else "cpu"
    return module.inference, torch, device


class StyleTTS2Adapter:
    engine = "styletts2"

    def __init__(
        self,
        use_cuda: bool = False,
        diffusion_steps: int = 5,
        speed_multiplier: float = 1.0,
        inference_loader: Callable | None = None,
    ) -> None:
        if speed_multiplier <= 0:
            raise ValueError("Speed multiplier must be positive")
        self._use_cuda = use_cuda
        self._diffusion_steps = diffusion_steps
        self._speed_multiplier = speed_multiplier
        self._inference_loader = inference_loader
        self._inference = None
        self._torch = None
        self._device = None
        self._cuda_peak_bytes = 0

    def load(self, model: ModelRecord) -> None:
        checkpoint = Path(model.root) / model.metadata["checkpoint"]
        if not checkpoint.is_file():
            raise EngineError(f"StyleTTS 2 checkpoint does not exist: {checkpoint}")
        source_root = Path(model.metadata.get("source_root", model.root))
        if not source_root.is_absolute():
            source_root = Path(model.root) / source_root
        loader = self._inference_loader or _load_official_inference
        if self._use_cuda:
            import torch

            torch.cuda.reset_peak_memory_stats()
        self._inference, self._torch, self._device = loader(source_root, self._use_cuda)
        if self._use_cuda and self._device == "cuda":
            self._cuda_peak_bytes = self._torch.cuda.max_memory_allocated()

    def unload(self) -> None:
        if self._torch is not None and self._use_cuda:
            self._torch.cuda.empty_cache()
        self._inference = None
        self._torch = None
        self._device = None
        self._cuda_peak_bytes = 0

    def synthesize(self, text: str) -> Iterable[EngineAudio]:
        if self._inference is None or self._torch is None:
            raise EngineError("StyleTTS 2 model is not loaded")
        import numpy as np

        noise = self._torch.randn(1, 1, 256).to(self._device)
        wav = self._inference(
            text,
            noise,
            diffusion_steps=self._diffusion_steps,
            embedding_scale=1,
        )
        if self._speed_multiplier != 1.0 and len(wav) > 0:
            target_length = max(1, int(len(wav) / self._speed_multiplier))
            positions = np.linspace(0, len(wav) - 1, target_length)
            wav = np.interp(positions, np.arange(len(wav)), wav)
        if self._use_cuda and self._device == "cuda":
            self._cuda_peak_bytes = max(
                self._cuda_peak_bytes,
                self._torch.cuda.max_memory_allocated(),
            )
        pcm = (np.clip(wav, -1, 1) * 32767).astype(np.int16).tobytes()
        yield EngineAudio(pcm=pcm, sample_rate=24000, sample_width=2, channels=1)

    def memory_usage(self) -> MemoryUsage:
        process_rss = None
        try:
            import psutil

            process_rss = psutil.Process().memory_info().rss
        except ImportError:
            pass
        cuda_peak = self._cuda_peak_bytes or None if self._torch is not None and self._use_cuda else None
        return MemoryUsage(process_rss_bytes=process_rss, cuda_peak_bytes=cuda_peak)
