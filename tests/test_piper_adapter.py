from __future__ import annotations

import os
import subprocess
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
        def synthesize(self, text, syn_config=None):
            assert text == "Hello"
            yield chunk

    adapter = PiperAdapter(
        voice_factory=lambda path, use_cuda: FakeVoice(),
        syn_config_factory=lambda length_scale: SimpleNamespace(length_scale=length_scale),
    )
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


def test_piper_adapter_reports_cuda_process_memory(monkeypatch):
    def fake_run(*args, **kwargs):
        return SimpleNamespace(stdout=f"{os.getpid()}, 12 MiB\n")

    monkeypatch.setattr(subprocess, "run", fake_run)
    usage = PiperAdapter(use_cuda=True).memory_usage()
    assert usage.cuda_peak_bytes == 12 * 1024 * 1024


def test_piper_adapter_applies_speed_multiplier():
    captured = {}

    class FakeVoice:
        def synthesize(self, text, syn_config=None):
            captured["length_scale"] = syn_config.length_scale
            return iter([])

    adapter = PiperAdapter(
        speed_multiplier=2.0,
        syn_config_factory=lambda length_scale: SimpleNamespace(length_scale=length_scale),
    )
    adapter._voice = FakeVoice()
    list(adapter.synthesize("Hello"))
    assert captured["length_scale"] == 0.5
