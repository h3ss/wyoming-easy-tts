"""SQLite-backed voice model registry."""

from __future__ import annotations

import json
import logging
import shutil
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

_LOGGER = logging.getLogger(__name__)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS models (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    engine TEXT NOT NULL,
    root TEXT NOT NULL,
    metadata_json TEXT NOT NULL,
    protected INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
"""


class ModelError(ValueError):
    """Raised for invalid registry operations."""


@dataclass(frozen=True)
class ModelRecord:
    id: str
    name: str
    engine: str
    root: Path
    metadata: dict[str, Any]
    protected: bool

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "engine": self.engine,
            "root": str(self.root),
            "metadata": self.metadata,
            "protected": self.protected,
        }


class ModelRegistry:
    """Persist model metadata while keeping model files on disk."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path).expanduser()
        self._lock = threading.RLock()

    def _open(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.db_path, timeout=5)
        try:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute("PRAGMA busy_timeout=5000")
            connection.executescript(_SCHEMA)
            return connection
        except Exception:
            connection.close()
            raise

    @staticmethod
    def _record(row: sqlite3.Row | tuple) -> ModelRecord:
        return ModelRecord(
            id=row[0],
            name=row[1],
            engine=row[2],
            root=Path(row[3]),
            metadata=json.loads(row[4]),
            protected=bool(row[5]),
        )

    def register(
        self,
        model_id: str,
        metadata: Mapping[str, Any],
        root: str | Path,
        protected: bool = False,
    ) -> ModelRecord:
        if not model_id or not isinstance(metadata.get("name"), str):
            raise ModelError("A model ID and metadata name are required")
        metadata = dict(metadata)
        try:
            metadata_json = json.dumps(metadata, sort_keys=True)
        except (TypeError, ValueError) as exc:
            raise ModelError(f"Model metadata is not JSON serializable: {exc}") from exc
        now = time.time()
        with self._lock:
            connection = self._open()
            try:
                connection.execute(
                    """
                    INSERT INTO models (id, name, engine, root, metadata_json, protected, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        model_id,
                        metadata["name"],
                        metadata.get("engine", ""),
                        str(Path(root).expanduser().resolve()),
                        metadata_json,
                        int(protected),
                        now,
                        now,
                    ),
                )
                connection.commit()
            except sqlite3.IntegrityError as exc:
                connection.rollback()
                raise ModelError(f"Model ID or name already exists: {exc}") from exc
            finally:
                connection.close()
        return self.get(model_id)  # type: ignore[return-value]

    def get(self, model_id: str) -> ModelRecord | None:
        with self._lock:
            connection = self._open()
            try:
                row = connection.execute(
                    "SELECT id, name, engine, root, metadata_json, protected FROM models WHERE id = ?",
                    (model_id,),
                ).fetchone()
                return self._record(row) if row else None
            finally:
                connection.close()

    def list_models(self) -> list[ModelRecord]:
        with self._lock:
            connection = self._open()
            try:
                rows = connection.execute(
                    "SELECT id, name, engine, root, metadata_json, protected FROM models ORDER BY created_at, id"
                ).fetchall()
                return [self._record(row) for row in rows]
            finally:
                connection.close()

    def rename(self, model_id: str, new_name: str) -> ModelRecord:
        if not new_name.strip():
            raise ModelError("Model name cannot be empty")
        record = self.get(model_id)
        if record is None:
            raise ModelError(f"Unknown model: {model_id}")
        metadata = dict(record.metadata)
        metadata["name"] = new_name
        with self._lock:
            connection = self._open()
            try:
                connection.execute(
                    "UPDATE models SET name = ?, metadata_json = ?, updated_at = ? WHERE id = ?",
                    (new_name, json.dumps(metadata, sort_keys=True), time.time(), model_id),
                )
                connection.commit()
            except sqlite3.IntegrityError as exc:
                connection.rollback()
                raise ModelError(f"Model name already exists: {exc}") from exc
            finally:
                connection.close()
        return self.get(model_id)  # type: ignore[return-value]

    def update_options(
        self,
        model_id: str,
        diffusion_steps: int | None = None,
        speed_multiplier: float | None = None,
    ) -> ModelRecord:
        record = self.get(model_id)
        if record is None:
            raise ModelError(f"Unknown model: {model_id}")
        metadata = dict(record.metadata)
        if diffusion_steps is not None:
            if not isinstance(diffusion_steps, int) or isinstance(diffusion_steps, bool) or diffusion_steps < 1:
                raise ModelError("Diffusion steps must be a positive integer")
            metadata["diffusion_steps"] = diffusion_steps
        if speed_multiplier is not None:
            try:
                speed_multiplier = float(speed_multiplier)
            except (TypeError, ValueError) as exc:
                raise ModelError("Speed multiplier must be a positive number") from exc
            if speed_multiplier <= 0:
                raise ModelError("Speed multiplier must be a positive number")
            metadata["speed_multiplier"] = speed_multiplier
        with self._lock:
            connection = self._open()
            try:
                connection.execute(
                    "UPDATE models SET metadata_json = ?, updated_at = ? WHERE id = ?",
                    (json.dumps(metadata, sort_keys=True), time.time(), model_id),
                )
                connection.commit()
            finally:
                connection.close()
        return self.get(model_id)  # type: ignore[return-value]

    def delete(self, model_id: str) -> None:
        record = self.get(model_id)
        if record is None:
            raise ModelError(f"Unknown model: {model_id}")
        if record.protected:
            raise ModelError(f"Model {model_id} is protected and cannot be deleted")
        with self._lock:
            connection = self._open()
            try:
                connection.execute("DELETE FROM models WHERE id = ?", (model_id,))
                connection.commit()
            finally:
                connection.close()
        try:
            shutil.rmtree(record.root)
        except FileNotFoundError:
            pass
        except OSError as exc:
            _LOGGER.warning("Could not remove model files %s: %s", record.root, exc)
