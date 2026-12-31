from __future__ import annotations

import io
import tarfile

from wyoming_easy_tts.models import ModelRegistry
from wyoming_easy_tts.uploads import UploadedFile, parse_multipart, parse_multipart_stream, upload_model


def test_parse_multipart_fields_and_files():
    boundary = "boundary"
    body = (
        b"--boundary\r\nContent-Disposition: form-data; name=\"name\"\r\n\r\nMy voice\r\n"
        b"--boundary\r\nContent-Disposition: form-data; name=\"file\"; filename=\"voice.onnx\"\r\n"
        b"Content-Type: application/octet-stream\r\n\r\nonnx-data\r\n--boundary--\r\n"
    )
    fields, files = parse_multipart(f"multipart/form-data; boundary={boundary}", body)
    assert fields["name"] == "My voice"
    assert files[0].filename == "voice.onnx"
    assert files[0].content == b"onnx-data"


def test_parse_multipart_stream_spools_file_content(tmp_path):
    boundary = "boundary"
    file_content = b"large-file-content" * 100000
    body = (
        b"--boundary\r\n"
        b"Content-Disposition: form-data; name=\"name\"\r\n\r\n"
        b"Stream voice\r\n"
        b"--boundary\r\n"
        b"Content-Disposition: form-data; name=\"file\"; filename=\"large.tar\"\r\n"
        b"Content-Type: application/octet-stream\r\n\r\n"
        + file_content
        + b"\r\n--boundary--\r\n"
    )

    fields, files = parse_multipart_stream(
        "multipart/form-data; boundary=boundary",
        io.BytesIO(body),
        len(body),
        tmp_path,
    )

    assert fields["name"] == "Stream voice"
    assert files[0].filename == "large.tar"
    assert files[0].path.read_bytes() == file_content


def test_upload_piper_checkpoint_and_config(tmp_path):
    registry = ModelRegistry(tmp_path / "models.db")
    files = [
        UploadedFile("custom.onnx", b"onnx"),
        UploadedFile("custom.onnx.json", b"{}"),
    ]
    record = upload_model(registry, tmp_path / "models", files, {"name": "Custom Piper"})

    assert record.engine == "piper"
    assert record.name == "Custom Piper"
    assert (record.root / "custom.onnx").is_file()
    assert registry.get(record.id).name == "Custom Piper"


def test_upload_tar_voice_package(tmp_path):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        for name, content in {
            "voice_config.yml": b"schema_version: 1\nname: Package voice\nengine: piper\ncheckpoint: custom.onnx\nconfig: custom.onnx.json\n",
            "custom.onnx": b"onnx",
            "custom.onnx.json": b"{}",
        }.items():
            info = tarfile.TarInfo(name)
            info.size = len(content)
            archive.addfile(info, io.BytesIO(content))
    registry = ModelRegistry(tmp_path / "models.db")
    record = upload_model(
        registry,
        tmp_path / "models",
        [UploadedFile("voice.tar", buffer.getvalue())],
        {"name": "Imported voice"},
    )

    assert record.engine == "piper"
    assert record.name == "Imported voice"
    assert (record.root / "custom.onnx").is_file()


def test_upload_omnivoice_model_bundle(tmp_path):
    registry = ModelRegistry(tmp_path / "models.db")
    files = [
        UploadedFile("config.json", b"{}"),
        UploadedFile("model.safetensors", b"model"),
        UploadedFile("tokenizer.json", b"{}"),
    ]
    record = upload_model(registry, tmp_path / "models", files, {"name": "Omni Test"})

    assert record.engine == "omnivoice"
    assert record.metadata["checkpoint"] == "model.safetensors"
    assert not (record.root / "audio_tokenizer").exists()
