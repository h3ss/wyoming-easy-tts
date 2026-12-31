"""Validation and import of versioned `.tar` voice packages."""

from __future__ import annotations

import hashlib
import json
import shutil
import tarfile
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

import yaml

_MAX_ARCHIVE_BYTES = 2 * 1024 * 1024 * 1024
_MAX_MEMBERS = 10000


class PackageError(ValueError):
    """Raised when a voice package is invalid or cannot be imported."""


@dataclass(frozen=True)
class PackageImportResult:
    model_id: str
    metadata: dict[str, Any]
    root: Path


def _safe_path(value: str) -> PurePosixPath:
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise PackageError(f"Unsafe package path: {value!r}")
    return path


def _model_id(archive_path: Path) -> str:
    digest = hashlib.sha256()
    with archive_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return f"voice-{digest.hexdigest()[:16]}"


def _extract_archive(archive_path: Path, root: Path) -> None:
    try:
        archive = tarfile.open(archive_path, mode="r:")
    except (tarfile.TarError, OSError) as exc:
        raise PackageError(f"Could not read uncompressed .tar archive: {exc}") from exc
    with archive:
        members = archive.getmembers()
        if len(members) > _MAX_MEMBERS:
            raise PackageError("Archive contains too many entries")
        names: set[str] = set()
        total_size = 0
        for member in members:
            _safe_path(member.name)
            if member.name in names:
                raise PackageError(f"Duplicate archive entry: {member.name}")
            names.add(member.name)
            if not (member.isfile() or member.isdir()):
                raise PackageError(f"Links and special files are not allowed: {member.name}")
            if member.isfile():
                total_size += member.size
                if total_size > _MAX_ARCHIVE_BYTES:
                    raise PackageError("Archive is too large")
        if "voice_config.yml" not in names:
            raise PackageError("Archive is missing voice_config.yml")
        for member in members:
            if member.isdir():
                continue
            relative = _safe_path(member.name)
            destination = root.joinpath(*relative.parts)
            destination.parent.mkdir(parents=True, exist_ok=True)
            source = archive.extractfile(member)
            if source is None:
                raise PackageError(f"Could not read archive entry: {member.name}")
            with source, destination.open("wb") as output:
                shutil.copyfileobj(source, output)


def _read_metadata(root: Path, name_override: str | None) -> dict[str, Any]:
    config_path = root / "voice_config.yml"
    try:
        with config_path.open(encoding="utf-8") as handle:
            metadata = yaml.safe_load(handle)
    except (OSError, yaml.YAMLError) as exc:
        raise PackageError(f"Invalid voice_config.yml: {exc}") from exc
    if not isinstance(metadata, dict):
        raise PackageError("voice_config.yml must contain a mapping")
    required = {"schema_version", "name", "engine", "checkpoint"}
    missing = required.difference(metadata)
    if missing:
        raise PackageError(f"voice_config.yml is missing: {', '.join(sorted(missing))}")
    if metadata["schema_version"] != 1:
        raise PackageError("Unsupported voice package schema_version")
    if metadata["engine"] not in {"styletts2", "piper", "omnivoice"}:
        raise PackageError(f"Unsupported engine: {metadata['engine']!r}")
    if not isinstance(metadata["name"], str) or not metadata["name"].strip():
        raise PackageError("voice name must be a non-empty string")
    if not isinstance(metadata["checkpoint"], str):
        raise PackageError("checkpoint must be a string")
    if name_override is not None:
        if not str(name_override).strip():
            raise PackageError("Imported voice name cannot be empty")
        metadata["name"] = str(name_override).strip()
    return metadata


def _validate_files(root: Path, metadata: dict[str, Any]) -> None:
    engine = metadata["engine"]
    checkpoint = _safe_path(metadata["checkpoint"])
    checkpoint_path = root.joinpath(*checkpoint.parts)
    expected_suffix = {"styletts2": ".pth", "piper": ".onnx", "omnivoice": ".safetensors"}[engine]
    if checkpoint.suffix != expected_suffix:
        raise PackageError(f"{engine} checkpoint must use {expected_suffix}")
    if not checkpoint_path.is_file():
        raise PackageError(f"Missing checkpoint: {checkpoint}")

    config_name = metadata.get("config")
    if engine == "piper":
        config_name = config_name or f"{metadata['checkpoint']}.json"
        config_path = _safe_path(config_name)
        config_file = root.joinpath(*config_path.parts)
        if not config_file.is_file():
            raise PackageError(f"Missing Piper companion config: {config_path}")
        try:
            with config_file.open(encoding="utf-8") as handle:
                json.load(handle)
        except (OSError, json.JSONDecodeError) as exc:
            raise PackageError(f"Invalid Piper companion config: {exc}") from exc
    elif engine == "omnivoice":
        required = {
            "config.json",
            "model.safetensors",
            "tokenizer.json",
            "audio_tokenizer/config.json",
            "audio_tokenizer/model.safetensors",
        }
        relative_names = {str(path.relative_to(root)) for path in root.rglob("*") if path.is_file()}
        missing = required.difference(relative_names)
        if missing:
            raise PackageError(f"OmniVoice package is missing: {', '.join(sorted(missing))}")
        config_name = config_name or "config.json"
        metadata["config"] = config_name
        config_path = _safe_path(config_name)
        config_file = root.joinpath(*config_path.parts)
        try:
            with config_file.open(encoding="utf-8") as handle:
                json.load(handle)
        except (OSError, json.JSONDecodeError) as exc:
            raise PackageError(f"Invalid OmniVoice config: {exc}") from exc
    elif config_name is not None:
        config_path = _safe_path(config_name)
        config_file = root.joinpath(*config_path.parts)
        if not config_file.is_file():
            raise PackageError(f"Missing StyleTTS 2 config: {config_path}")
        try:
            with config_file.open(encoding="utf-8") as handle:
                yaml.safe_load(handle)
        except (OSError, yaml.YAMLError) as exc:
            raise PackageError(f"Invalid StyleTTS 2 config: {exc}") from exc


def import_voice_package(
    archive_path: str | Path,
    destination: str | Path,
    name_override: str | None = None,
) -> PackageImportResult:
    """Validate and atomically import a voice package."""
    archive_path = Path(archive_path).expanduser()
    destination = Path(destination).expanduser()
    if archive_path.suffix != ".tar":
        raise PackageError("Voice packages must use the .tar extension")
    if not archive_path.is_file():
        raise PackageError(f"Archive does not exist: {archive_path}")
    destination.mkdir(parents=True, exist_ok=True)
    model_id = _model_id(archive_path)
    target = destination / model_id
    if target.exists():
        raise PackageError(f"Voice package is already imported: {model_id}")
    temporary = Path(tempfile.mkdtemp(prefix=f".import-{uuid.uuid4().hex}-", dir=destination))
    moved = False
    try:
        _extract_archive(archive_path, temporary)
        metadata = _read_metadata(temporary, name_override)
        _validate_files(temporary, metadata)
        temporary.replace(target)
        moved = True
    except PackageError:
        raise
    except (OSError, tarfile.TarError, yaml.YAMLError) as exc:
        raise PackageError(f"Could not import voice package: {exc}") from exc
    finally:
        if not moved:
            shutil.rmtree(temporary, ignore_errors=True)
    return PackageImportResult(model_id=model_id, metadata=metadata, root=target)
