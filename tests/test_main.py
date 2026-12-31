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
        def __init__(self, use_cuda, speed_multiplier):
            created["use_cuda"] = use_cuda
            created["speed_multiplier"] = speed_multiplier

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


def test_load_styletts2_adapter_uses_device_and_diffusion_steps(monkeypatch, tmp_path):
    checkpoint = tmp_path / "Models" / "LJSpeech" / "epoch_2nd_00100.pth"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.touch()
    record = ModelRecord(
        id="default-styletts2-ljspeech",
        name="StyleTTS2 LJSpeech",
        engine="styletts2",
        root=tmp_path,
        metadata={"checkpoint": "Models/LJSpeech/epoch_2nd_00100.pth"},
        protected=True,
    )
    created = {}

    class FakeAdapter:
        def __init__(self, use_cuda, diffusion_steps, speed_multiplier):
            created["use_cuda"] = use_cuda
            created["diffusion_steps"] = diffusion_steps
            created["speed_multiplier"] = speed_multiplier

        def load(self, model):
            created["model"] = model

    monkeypatch.setattr(main_module, "StyleTTS2Adapter", FakeAdapter)
    adapter = main_module.load_adapter(record, device="cuda", diffusion_steps=7)
    assert isinstance(adapter, FakeAdapter)
    assert created["use_cuda"] is True
    assert created["diffusion_steps"] == 7
    assert created["model"].id == record.id


def test_load_omnivoice_adapter_uses_model_options(monkeypatch, tmp_path):
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "model.safetensors").write_bytes(b"model")
    record = ModelRecord(
        id="omni-1",
        name="Omni",
        engine="omnivoice",
        root=tmp_path,
        metadata={
            "checkpoint": "model.safetensors",
            "diffusion_steps": 16,
            "speed_multiplier": 1.5,
        },
        protected=False,
    )
    created = {}

    class FakeAdapter:
        def __init__(self, use_cuda, diffusion_steps, speed_multiplier, shared_dir):
            created.update(
                use_cuda=use_cuda,
                diffusion_steps=diffusion_steps,
                speed_multiplier=speed_multiplier,
                shared_dir=shared_dir,
            )

        def load(self, model):
            created["model"] = model

    monkeypatch.setattr(main_module, "OmniVoiceAdapter", FakeAdapter)
    adapter = main_module.load_adapter(record, device="cuda", shared_dir=tmp_path / "shared")
    assert isinstance(adapter, FakeAdapter)
    assert created["use_cuda"] is True
    assert created["diffusion_steps"] == 16
    assert created["speed_multiplier"] == 1.5
    assert created["shared_dir"] == tmp_path / "shared"
    assert created["model"].id == record.id
