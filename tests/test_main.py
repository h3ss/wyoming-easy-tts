from __future__ import annotations

import pytest

from wyoming_easy_tts import __main__ as main_module
from wyoming_easy_tts.engines.base import EngineError
from wyoming_easy_tts.models import ModelRecord


def model(engine="piper"):
    return ModelRecord(
        id="voice-1",
        name="Voice",
        engine=engine,
        root="/tmp/voice-1",
        metadata={"checkpoint": "voice.onnx"},
        protected=False,
    )


def test_load_piper_adapter_uses_requested_device(monkeypatch):
    created = {}

    class FakeAdapter:
        def __init__(self, use_cuda):
            created["use_cuda"] = use_cuda

        def load(self, model):
            created["model"] = model

    monkeypatch.setattr(main_module, "PiperAdapter", FakeAdapter)
    adapter = main_module.load_adapter(model(), device="cuda")
    assert isinstance(adapter, FakeAdapter)
    assert created["use_cuda"] is True
    assert created["model"].id == "voice-1"


def test_unknown_engine_is_rejected():
    with pytest.raises(EngineError):
        main_module.load_adapter(model("unknown"), device="cpu")
