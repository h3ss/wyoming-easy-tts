"""OmniVoice engine adapter."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Iterable

from ..models import ModelRecord
from .base import EngineAudio, EngineError, MemoryUsage


def _default_model_loader(root: Path, use_cuda: bool):
    import torch
    from omnivoice import OmniVoice

    device = "cuda:0" if use_cuda and torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device.startswith("cuda") else torch.float32
    return OmniVoice.from_pretrained(
        str(root),
        device_map=device,
        dtype=dtype,
        local_files_only=True,
    )


class OmniVoiceAdapter:
    engine = "omnivoice"

    def __init__(
        self,
        use_cuda: bool = False,
        diffusion_steps: int = 32,
        speed_multiplier: float = 1.0,
        model_loader: Callable | None = None,
    ) -> None:
        if diffusion_steps < 1:
            raise ValueError("Diffusion steps must be positive")
        if speed_multiplier <= 0:
            raise ValueError("Speed multiplier must be positive")
        self._use_cuda = use_cuda
        self._diffusion_steps = diffusion_steps
        self._speed_multiplier = speed_multiplier
        self._model_loader = model_loader
        self._model = None
        self._torch = None
        self._cuda_peak_bytes = 0

    def load(self, model: ModelRecord) -> None:
        root = Path(model.root)
        checkpoint = root / model.metadata.get("checkpoint", "model.safetensors")
        config = root / "config.json"
        if not checkpoint.is_file() or not config.is_file():
            raise EngineError(f"OmniVoice model files are incomplete: {root}")
        if self._use_cuda:
            import torch

            self._torch = torch
            torch.cuda.reset_peak_memory_stats()
        loader = self._model_loader or _default_model_loader
        self._model = loader(root, self._use_cuda)
        if self._torch is not None:
            self._cuda_peak_bytes = self._torch.cuda.max_memory_allocated()

    def unload(self) -> None:
        if self._torch is not None:
            self._torch.cuda.empty_cache()
        self._model = None
        self._torch = None
        self._cuda_peak_bytes = 0

    def synthesize(self, text: str) -> Iterable[EngineAudio]:
        if self._model is None:
            raise EngineError("OmniVoice model is not loaded")
        import numpy as np

        audios = self._model.generate(
            text=text,
            num_step=self._diffusion_steps,
            speed=self._speed_multiplier,
        )
        if isinstance(audios, np.ndarray):
            audios = [audios]
        sample_rate = getattr(self._model, "sampling_rate", 24000)
        for audio in audios:
            pcm = (np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes()
            yield EngineAudio(pcm=pcm, sample_rate=sample_rate, sample_width=2, channels=1)
            if self._torch is not None:
                self._cuda_peak_bytes = max(
                    self._cuda_peak_bytes,
                    self._torch.cuda.max_memory_allocated(),
                )

    def memory_usage(self) -> MemoryUsage:
        process_rss = None
        try:
            import psutil

            process_rss = psutil.Process().memory_info().rss
        except ImportError:
            pass
        return MemoryUsage(
            process_rss_bytes=process_rss,
            cuda_peak_bytes=self._cuda_peak_bytes or None,
        )
