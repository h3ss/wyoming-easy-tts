from __future__ import annotations

import numpy as np
import pytest

from wyoming_easy_tts.engines.base import EngineError
from wyoming_easy_tts.engines.styletts2 import StyleTTS2Adapter
from wyoming_easy_tts.models import ModelRecord


def model(root):
    return ModelRecord(
        id="default-styletts2-ljspeech",
        name="StyleTTS2 LJSpeech",
        engine="styletts2",
        root=root,
        metadata={"checkpoint": "Models/LJSpeech/epoch_2nd_00100.pth"},
        protected=True,
    )


def test_styletts2_adapter_requires_checkpoint(tmp_path):
    adapter = StyleTTS2Adapter()
    with pytest.raises(EngineError):
        adapter.load(model(tmp_path))


def test_styletts2_adapter_converts_float_audio_to_pcm():
    adapter = StyleTTS2Adapter()
    adapter._inference = lambda *args, **kwargs: np.array([0.0, 0.5, -0.5, 1.0], dtype=np.float32)

    class FakeTensor:
        def to(self, device):
            return self

    class FakeTorch:
        def randn(self, *shape):
            return FakeTensor()

    adapter._torch = FakeTorch()
    adapter._device = "cpu"
    chunks = list(adapter.synthesize("Hello"))

    assert len(chunks) == 1
    assert chunks[0].sample_rate == 24000
    assert chunks[0].sample_width == 2
    assert chunks[0].channels == 1
    assert len(chunks[0].pcm) == 8


def test_styletts2_adapter_applies_speed_multiplier():
    adapter = StyleTTS2Adapter(speed_multiplier=2.0)
    adapter._inference = lambda *args, **kwargs: np.array([0.0, 0.5, -0.5, 1.0], dtype=np.float32)

    class FakeTensor:
        def to(self, device):
            return self

    class FakeTorch:
        def randn(self, *shape):
            return FakeTensor()

    adapter._torch = FakeTorch()
    adapter._device = "cpu"
    chunks = list(adapter.synthesize("Hello"))
    assert len(chunks[0].pcm) == 4
