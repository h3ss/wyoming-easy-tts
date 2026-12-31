from __future__ import annotations

import pytest

from wyoming_easy_tts.models import ModelError, ModelRegistry


def metadata(name="Voice"):
    return {
        "schema_version": 1,
        "name": name,
        "engine": "piper",
        "checkpoint": "voice.onnx",
        "config": "voice.onnx.json",
    }


def test_registers_and_lists_models(tmp_path):
    registry = ModelRegistry(tmp_path / "models.db")
    root = tmp_path / "voice-1"
    root.mkdir()
    registry.register("voice-1", metadata(), root)

    records = registry.list_models()
    assert len(records) == 1
    assert records[0].id == "voice-1"
    assert records[0].name == "Voice"
    assert records[0].root == root.resolve()


def test_rename_preserves_id_and_rejects_duplicate_names(tmp_path):
    registry = ModelRegistry(tmp_path / "models.db")
    root = tmp_path / "voice-1"
    root.mkdir()
    registry.register("voice-1", metadata(), root)
    registry.register("voice-2", metadata("Other"), tmp_path / "voice-2")

    renamed = registry.rename("voice-1", "Renamed")
    assert renamed.id == "voice-1"
    assert renamed.name == "Renamed"
    assert renamed.metadata["name"] == "Renamed"
    with pytest.raises(ModelError):
        registry.rename("voice-2", "Renamed")


def test_protected_model_cannot_be_deleted(tmp_path):
    registry = ModelRegistry(tmp_path / "models.db")
    root = tmp_path / "default"
    root.mkdir()
    registry.register("default", metadata("Default"), root, protected=True)

    with pytest.raises(ModelError, match="protected"):
        registry.delete("default")
    assert registry.get("default") is not None
    assert root.exists()


def test_delete_removes_regular_model_and_files(tmp_path):
    registry = ModelRegistry(tmp_path / "models.db")
    root = tmp_path / "voice-1"
    root.mkdir()
    (root / "voice.onnx").write_bytes(b"onnx")
    registry.register("voice-1", metadata(), root)

    registry.delete("voice-1")
    assert registry.get("voice-1") is None
    assert not root.exists()


def test_update_options_validates_and_persists_values(tmp_path):
    registry = ModelRegistry(tmp_path / "models.db")
    root = tmp_path / "voice-1"
    root.mkdir()
    registry.register("voice-1", metadata(), root)

    updated = registry.update_options("voice-1", diffusion_steps=8, speed_multiplier=1.25)
    assert updated.metadata["diffusion_steps"] == 8
    assert updated.metadata["speed_multiplier"] == 1.25
    with pytest.raises(ModelError):
        registry.update_options("voice-1", speed_multiplier=0)
