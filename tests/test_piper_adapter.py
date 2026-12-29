from __future__ import annotations

from types import SimpleNamespace

import pytest

from wyoming_easy_tts.engines.base import EngineError
from wyoming_easy_tts.engines.piper import PiperAdapter
from wyoming_easy_tts.models import ModelRecord


def model():
    return ModelRecord(
        id="voice-1",
        name="Voice",
        engine="piper",
        root="/tmp/voice-1",
        metadata={"checkpoint": "voice.onnx"},
        protected=False,
    )


def test_piper_adapter_streams_audio_chunks(tmp_path):
    checkpoint = tmp_path / "voice.onnx"
    checkpoint.write_bytes(b"onnx")
    model_with_root = ModelRecord(
        id="voice-1",
        name="Voice",
        engine="piper",
        root=tmp_path,
        metadata={"checkpoint": "voice.onnx"},
        protected=False,
    )
    chunk = SimpleNamespace(
        audio_int16_bytes=b"pcm",
        sample_rate=22050,
        sample_width=2,
        sample_channels=1,
    )

    class FakeVoice:
        def synthesize(self, text):
            assert text == "Hello"
            yield chunk

    adapter = PiperAdapter(voice_factory=lambda path, use_cuda: FakeVoice())
    adapter.load(model_with_root)
    audio = list(adapter.synthesize("Hello"))

    assert len(audio) == 1
    assert audio[0].pcm == b"pcm"
    assert audio[0].sample_rate == 22050
    assert audio[0].sample_width == 2
    assert audio[0].channels == 1


def test_piper_adapter_requires_loaded_voice():
    adapter = PiperAdapter(voice_factory=lambda path, use_cuda: object())
    with pytest.raises(EngineError):
        list(adapter.synthesize("Hello"))
