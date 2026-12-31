from __future__ import annotations

import io
import tarfile

import pytest
import yaml

import wyoming_easy_tts.packages as package_module
from wyoming_easy_tts.packages import PackageError, import_voice_package


def make_tar(path, metadata, files):
    with tarfile.open(path, "w") as archive:
        config_bytes = yaml.safe_dump(metadata).encode()
        info = tarfile.TarInfo("voice_config.yml")
        info.size = len(config_bytes)
        archive.addfile(info, io.BytesIO(config_bytes))
        for name, content in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(content)
            archive.addfile(info, io.BytesIO(content))


def test_imports_piper_package_and_applies_name_override(tmp_path):
    archive = tmp_path / "voice.tar"
    make_tar(
        archive,
        {
            "schema_version": 1,
            "name": "Original name",
            "engine": "piper",
            "checkpoint": "voice.onnx",
            "config": "voice.onnx.json",
        },
        {"voice.onnx": b"onnx", "voice.onnx.json": b"{}"},
    )

    result = import_voice_package(archive, tmp_path / "models", name_override="Renamed voice")

    assert result.metadata["name"] == "Renamed voice"
    assert result.metadata["engine"] == "piper"
    assert (result.root / "voice.onnx").read_bytes() == b"onnx"
    assert result.model_id.startswith("voice-")


def test_requires_voice_config(tmp_path):
    archive = tmp_path / "missing-config.tar"
    with tarfile.open(archive, "w") as tar:
        content = b"onnx"
        info = tarfile.TarInfo("voice.onnx")
        info.size = len(content)
        tar.addfile(info, io.BytesIO(content))

    with pytest.raises(PackageError, match="voice_config.yml"):
        import_voice_package(archive, tmp_path / "models")


def test_rejects_path_traversal(tmp_path):
    archive = tmp_path / "traversal.tar"
    metadata = {
        "schema_version": 1,
        "name": "Voice",
        "engine": "piper",
        "checkpoint": "voice.onnx",
        "config": "voice.onnx.json",
    }
    make_tar(archive, metadata, {"../voice.onnx": b"onnx", "voice.onnx.json": b"{}"})

    with pytest.raises(PackageError, match="path"):
        import_voice_package(archive, tmp_path / "models")


def test_requires_piper_companion_config(tmp_path):
    archive = tmp_path / "incomplete.tar"
    make_tar(
        archive,
        {"schema_version": 1, "name": "Voice", "engine": "piper", "checkpoint": "voice.onnx"},
        {"voice.onnx": b"onnx"},
    )

    with pytest.raises(PackageError, match="voice.onnx.json"):
        import_voice_package(archive, tmp_path / "models")


def test_imports_omnivoice_package(tmp_path):
    archive = tmp_path / "omni.tar"
    make_tar(
        archive,
        {
            "schema_version": 1,
            "name": "Omni voice",
            "engine": "omnivoice",
            "checkpoint": "model.safetensors",
            "config": "config.json",
            "diffusion_steps": 32,
            "speed_multiplier": 1.0,
        },
        {
            "config.json": b"{}",
            "model.safetensors": b"model",
            "tokenizer.json": b"{}",
        },
    )

    result = import_voice_package(archive, tmp_path / "models")
    assert result.metadata["engine"] == "omnivoice"
    assert not (result.root / "audio_tokenizer").exists()


def test_archive_limit_supports_large_omnivoice_finetunes():
    assert package_module._MAX_ARCHIVE_BYTES >= 8 * 1024**3
