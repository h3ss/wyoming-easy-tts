"""Multipart uploads and validated custom voice model registration."""

from __future__ import annotations

import json
import shutil
import tempfile
import uuid
from dataclasses import dataclass
from email.parser import BytesParser
from email.policy import default
from pathlib import Path

from .default_models import DEFAULT_MODEL_ID
from .models import ModelRecord, ModelRegistry
from .packages import import_voice_package


@dataclass(frozen=True)
class UploadedFile:
    filename: str
    content: bytes


def parse_multipart(content_type: str, body: bytes) -> tuple[dict[str, str], list[UploadedFile]]:
    if not content_type.lower().startswith("multipart/form-data"):
        raise ValueError("Expected multipart/form-data")
    header = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode()
    message = BytesParser(policy=default).parsebytes(header + body)
    fields: dict[str, str] = {}
    files: list[UploadedFile] = []
    for part in message.iter_parts():
        if part.get_content_disposition() != "form-data":
            continue
        name = part.get_param("name", header="content-disposition")
        filename = part.get_filename()
        payload = part.get_payload(decode=True) or b""
        if filename is None:
            fields[name] = payload.decode("utf-8")
        else:
            files.append(UploadedFile(filename=filename, content=payload))
    return fields, files


def upload_model(
    registry: ModelRegistry,
    models_dir: str | Path,
    files: list[UploadedFile],
    fields: dict[str, str],
) -> ModelRecord:
    models_dir = Path(models_dir).expanduser()
    models_dir.mkdir(parents=True, exist_ok=True)
    if not files:
        raise ValueError("No model files were uploaded")
    if len(files) == 1 and files[0].filename.endswith(".tar"):
        archive = models_dir / f".upload-{uuid.uuid4().hex}.tar"
        try:
            archive.write_bytes(files[0].content)
            result = import_voice_package(archive, models_dir, fields.get("name"))
        finally:
            archive.unlink(missing_ok=True)
        return registry.register(result.model_id, result.metadata, result.root)

    filenames = {file.filename for file in files}
    if any(filename.endswith(".onnx") for filename in filenames):
        engine = "piper"
    elif any(filename.endswith(".pth") for filename in filenames):
        engine = "styletts2"
    else:
        raise ValueError("Unsupported model file type")
    checkpoint = next(file for file in files if file.filename.endswith((".onnx", ".pth")))
    model_id = f"voice-{uuid.uuid4().hex}"
    root = models_dir / model_id
    temporary = Path(tempfile.mkdtemp(prefix=".upload-", dir=models_dir))
    moved = False
    try:
        for file in files:
            if Path(file.filename).name != file.filename:
                raise ValueError(f"Unsafe upload filename: {file.filename}")
            (temporary / file.filename).write_bytes(file.content)
        metadata = {
            "name": fields.get("name") or checkpoint.filename.removesuffix(".onnx").removesuffix(".pth"),
            "engine": engine,
            "checkpoint": checkpoint.filename,
            "languages": [item.strip() for item in fields.get("languages", "en-US").split(",") if item.strip()],
        }
        if engine == "piper":
            configs = [file for file in files if file.filename.endswith(".onnx.json")]
            if len(configs) != 1:
                raise ValueError("Piper uploads require one .onnx.json config")
            try:
                json.loads((temporary / configs[0].filename).read_text())
            except (OSError, json.JSONDecodeError) as exc:
                raise ValueError(f"Invalid Piper config: {exc}") from exc
            metadata["config"] = configs[0].filename
        else:
            configs = [file for file in files if file.filename.endswith((".yml", ".yaml"))]
            if configs:
                metadata["config"] = configs[0].filename
            source_root = models_dir / DEFAULT_MODEL_ID
            if (source_root / "ljinference.py").is_file():
                metadata["source_root"] = str(source_root)
        temporary.replace(root)
        moved = True
        return registry.register(model_id, metadata, root)
    except Exception:
        if not moved:
            shutil.rmtree(temporary, ignore_errors=True)
        else:
            shutil.rmtree(root, ignore_errors=True)
        raise
