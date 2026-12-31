"""Multipart uploads and validated custom voice model registration."""

from __future__ import annotations

import json
import shutil
import tempfile
import uuid
from dataclasses import dataclass
from email.parser import BytesParser
from email.policy import default
from pathlib import Path, PurePosixPath

from .default_models import DEFAULT_MODEL_ID
from .models import ModelRecord, ModelRegistry
from .packages import import_voice_package


@dataclass(frozen=True)
class UploadedFile:
    filename: str
    content: bytes | None = None
    path: Path | None = None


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


class _StreamingMultipartCollector:
    def __init__(self, temp_dir: Path) -> None:
        self.temp_dir = temp_dir
        self.fields: dict[str, str] = {}
        self.files: list[UploadedFile] = []
        self._reset_part()

    def _reset_part(self) -> None:
        self.headers: dict[str, str] = {}
        self.header_field = bytearray()
        self.header_value = bytearray()
        self.part_name = None
        self.part_filename = None
        self.field_data = bytearray()
        self.file_handle = None

    def _part_begin(self) -> None:
        self._reset_part()

    def _header_begin(self) -> None:
        self.header_field.clear()
        self.header_value.clear()

    def _header_field(self, data, start: int, end: int) -> None:
        self.header_field.extend(data[start:end])

    def _header_value(self, data, start: int, end: int) -> None:
        self.header_value.extend(data[start:end])

    def _header_end(self) -> None:
        field = bytes(self.header_field).decode("latin-1").lower()
        value = bytes(self.header_value).decode("latin-1").strip()
        self.headers[field] = value

    def _headers_finished(self) -> None:
        disposition = self.headers.get("content-disposition", "")
        message = BytesParser(policy=default).parsebytes(
            f"Content-Disposition: {disposition}\r\n\r\n".encode("latin-1")
        )
        self.part_name = message.get_param("name", header="content-disposition")
        self.part_filename = message.get_param("filename", header="content-disposition")
        if self.part_filename is not None:
            self.file_handle = tempfile.NamedTemporaryFile(
                dir=self.temp_dir, prefix="part-", delete=False
            )

    def _part_data(self, data, start: int, end: int) -> None:
        chunk = data[start:end]
        if self.file_handle is not None:
            self.file_handle.write(chunk)
        else:
            self.field_data.extend(chunk)

    def _part_end(self) -> None:
        if self.file_handle is not None:
            handle = self.file_handle
            handle.close()
            self.files.append(
                UploadedFile(filename=self.part_filename or "", path=Path(handle.name))
            )
        elif self.part_name is not None:
            self.fields[self.part_name] = bytes(self.field_data).decode()
        self.file_handle = None

    def close(self) -> None:
        if self.file_handle is not None:
            self.file_handle.close()
            self.file_handle = None


def parse_multipart_stream(
    content_type: str,
    stream,
    content_length: int,
    temp_dir: str | Path,
) -> tuple[dict[str, str], list[UploadedFile]]:
    """Parse a multipart request while spooling file parts to disk."""
    from python_multipart import MultipartParser

    header = BytesParser(policy=default).parsebytes(
        f"Content-Type: {content_type}\r\n\r\n".encode("latin-1")
    )
    boundary = header.get_param("boundary", header="content-type")
    if not boundary:
        raise ValueError("Multipart request is missing a boundary")
    temp_dir = Path(temp_dir)
    temp_dir.mkdir(parents=True, exist_ok=True)
    collector = _StreamingMultipartCollector(temp_dir)
    parser = MultipartParser(
        boundary=boundary,
        callbacks={
            "on_part_begin": collector._part_begin,
            "on_header_begin": collector._header_begin,
            "on_header_field": collector._header_field,
            "on_header_value": collector._header_value,
            "on_header_end": collector._header_end,
            "on_headers_finished": collector._headers_finished,
            "on_part_data": collector._part_data,
            "on_part_end": collector._part_end,
        },
        max_size=content_length,
    )
    remaining = content_length
    try:
        while remaining:
            chunk = stream.read(min(1024 * 1024, remaining))
            if not chunk:
                raise ValueError("Multipart request ended early")
            parser.write(chunk)
            remaining -= len(chunk)
        parser.finalize()
    finally:
        collector.close()
    return collector.fields, collector.files


def _write_uploaded_file(file: UploadedFile, destination: Path) -> None:
    if file.path is not None:
        shutil.copyfile(file.path, destination)
    else:
        destination.write_bytes(file.content or b"")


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
            _write_uploaded_file(files[0], archive)
            result = import_voice_package(archive, models_dir, fields.get("name"))
        finally:
            archive.unlink(missing_ok=True)
        return registry.register(result.model_id, result.metadata, result.root)

    filenames = {file.filename for file in files}
    if any(filename.endswith(".onnx") for filename in filenames):
        engine = "piper"
    elif any(filename.endswith(".pth") for filename in filenames):
        engine = "styletts2"
    elif any(filename.endswith(".safetensors") for filename in filenames):
        engine = "omnivoice"
    else:
        raise ValueError("Unsupported model file type")
    checkpoint = next(
        file for file in files if file.filename.endswith((".onnx", ".pth", ".safetensors"))
    )
    model_id = f"voice-{uuid.uuid4().hex}"
    root = models_dir / model_id
    temporary = Path(tempfile.mkdtemp(prefix=".upload-", dir=models_dir))
    moved = False
    try:
        for file in files:
            relative = PurePosixPath(file.filename)
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError(f"Unsafe upload filename: {file.filename}")
            destination = temporary.joinpath(*relative.parts)
            destination.parent.mkdir(parents=True, exist_ok=True)
            _write_uploaded_file(file, destination)
        checkpoint_name = checkpoint.filename
        for suffix in (".onnx", ".pth", ".safetensors"):
            checkpoint_name = checkpoint_name.removesuffix(suffix)
        metadata = {
            "name": fields.get("name") or checkpoint_name,
            "engine": engine,
            "checkpoint": checkpoint.filename,
            "languages": [item.strip() for item in fields.get("languages", "en-US").split(",") if item.strip()],
            "speed_multiplier": 1.0,
        }
        if engine in {"styletts2", "omnivoice"}:
            metadata["diffusion_steps"] = 32 if engine == "omnivoice" else 5
        if engine == "piper":
            configs = [file for file in files if file.filename.endswith(".onnx.json")]
            if len(configs) != 1:
                raise ValueError("Piper uploads require one .onnx.json config")
            try:
                json.loads((temporary / configs[0].filename).read_text())
            except (OSError, json.JSONDecodeError) as exc:
                raise ValueError(f"Invalid Piper config: {exc}") from exc
            metadata["config"] = configs[0].filename
        elif engine == "styletts2":
            configs = [file for file in files if file.filename.endswith((".yml", ".yaml"))]
            if configs:
                metadata["config"] = configs[0].filename
            source_root = models_dir / DEFAULT_MODEL_ID
            if (source_root / "ljinference.py").is_file():
                metadata["source_root"] = str(source_root)
        else:
            required = {
                "config.json",
                "model.safetensors",
                "tokenizer.json",
            }
            missing = required.difference(filenames)
            if missing:
                raise ValueError(f"OmniVoice uploads are missing: {', '.join(sorted(missing))}")
            metadata["config"] = "config.json"
        temporary.replace(root)
        moved = True
        return registry.register(model_id, metadata, root)
    except Exception:
        if not moved:
            shutil.rmtree(temporary, ignore_errors=True)
        else:
            shutil.rmtree(root, ignore_errors=True)
        raise
