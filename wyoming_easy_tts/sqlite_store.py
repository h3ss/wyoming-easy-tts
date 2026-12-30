"""SQLite-backed synthesis history, metrics, and logs."""

from __future__ import annotations

import sqlite3
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, median
from typing import Callable

_SCHEMA = """
CREATE TABLE IF NOT EXISTS syntheses (
    id TEXT PRIMARY KEY,
    timestamp REAL NOT NULL,
    text TEXT NOT NULL,
    model_id TEXT NOT NULL,
    model_name TEXT NOT NULL,
    engine TEXT NOT NULL,
    audio_seconds REAL NOT NULL,
    generation_seconds REAL NOT NULL,
    response_latency_ms REAL NOT NULL,
    realtime_multiplier REAL,
    first_audio_latency_ms REAL,
    audio_filename TEXT,
    sample_rate INTEGER NOT NULL,
    sample_width INTEGER NOT NULL,
    channels INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp REAL NOT NULL,
    level TEXT NOT NULL,
    logger TEXT NOT NULL,
    message TEXT NOT NULL
);
"""


@dataclass(frozen=True)
class SynthesisRecord:
    id: str
    timestamp: float
    text: str
    model_id: str
    model_name: str
    engine: str
    audio_seconds: float
    generation_seconds: float
    response_latency_ms: float
    realtime_multiplier: float | None
    first_audio_latency_ms: float | None
    audio_filename: str | None
    sample_rate: int
    sample_width: int
    channels: int

    def as_dict(self) -> dict:
        return {
            "id": self.id,
            "timestamp": self.timestamp,
            "text": self.text,
            "model_id": self.model_id,
            "model_name": self.model_name,
            "engine": self.engine,
            "audio_seconds": self.audio_seconds,
            "generation_seconds": self.generation_seconds,
            "response_latency_ms": self.response_latency_ms,
            "realtime_multiplier": self.realtime_multiplier,
            "first_audio_latency_ms": self.first_audio_latency_ms,
            "audio_filename": self.audio_filename,
            "sample_rate": self.sample_rate,
            "sample_width": self.sample_width,
            "channels": self.channels,
        }


class SynthesisStore:
    def __init__(
        self,
        db_path: str | Path,
        history_limit: int = 20,
        log_limit: int = 1000,
        on_evict: Callable[[SynthesisRecord], None] | None = None,
    ) -> None:
        if history_limit < 1 or log_limit < 1:
            raise ValueError("History and log limits must be greater than zero")
        self.db_path = Path(db_path).expanduser()
        self.history_limit = history_limit
        self.log_limit = log_limit
        self._on_evict = on_evict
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
    def _record(row: tuple) -> SynthesisRecord:
        return SynthesisRecord(*row)

    def add_synthesis(
        self,
        *,
        text: str,
        model_id: str,
        model_name: str,
        engine: str,
        audio_seconds: float,
        generation_seconds: float,
        response_latency_ms: float,
        sample_rate: int,
        sample_width: int,
        channels: int,
        audio_filename: str | None = None,
        first_audio_latency_ms: float | None = None,
        record_id: str | None = None,
    ) -> SynthesisRecord:
        multiplier = audio_seconds / generation_seconds if generation_seconds > 0 else None
        record = SynthesisRecord(
            id=record_id or uuid.uuid4().hex,
            timestamp=time.time(),
            text=text,
            model_id=model_id,
            model_name=model_name,
            engine=engine,
            audio_seconds=audio_seconds,
            generation_seconds=generation_seconds,
            response_latency_ms=response_latency_ms,
            realtime_multiplier=multiplier,
            first_audio_latency_ms=first_audio_latency_ms,
            audio_filename=audio_filename,
            sample_rate=sample_rate,
            sample_width=sample_width,
            channels=channels,
        )
        evicted = []
        with self._lock:
            connection = self._open()
            try:
                connection.execute(
                    """
                    INSERT INTO syntheses (
                        id, timestamp, text, model_id, model_name, engine,
                        audio_seconds, generation_seconds, response_latency_ms,
                        realtime_multiplier, first_audio_latency_ms, audio_filename,
                        sample_rate, sample_width, channels
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        record.id, record.timestamp, record.text, record.model_id,
                        record.model_name, record.engine, record.audio_seconds,
                        record.generation_seconds, record.response_latency_ms,
                        record.realtime_multiplier, record.first_audio_latency_ms,
                        record.audio_filename, record.sample_rate, record.sample_width,
                        record.channels,
                    ),
                )
                rows = connection.execute(
                    "SELECT rowid, id, timestamp, text, model_id, model_name, engine, audio_seconds, generation_seconds, response_latency_ms, realtime_multiplier, first_audio_latency_ms, audio_filename, sample_rate, sample_width, channels FROM syntheses ORDER BY rowid ASC"
                ).fetchall()
                excess = rows[:-self.history_limit] if len(rows) > self.history_limit else []
                for row in excess:
                    connection.execute("DELETE FROM syntheses WHERE rowid = ?", (row[0],))
                    evicted.append(self._record(row[1:]))
                connection.commit()
            finally:
                connection.close()
        if self._on_evict is not None:
            for record in evicted:
                self._on_evict(record)
        return record

    def recent_syntheses(self) -> list[SynthesisRecord]:
        with self._lock:
            connection = self._open()
            try:
                rows = connection.execute(
                    "SELECT id, timestamp, text, model_id, model_name, engine, audio_seconds, generation_seconds, response_latency_ms, realtime_multiplier, first_audio_latency_ms, audio_filename, sample_rate, sample_width, channels FROM syntheses ORDER BY rowid DESC LIMIT ?",
                    (self.history_limit,),
                ).fetchall()
                return [self._record(row) for row in rows]
            finally:
                connection.close()

    def stats(self) -> dict:
        records = self.recent_syntheses()
        multipliers = [record.realtime_multiplier for record in records if record.realtime_multiplier is not None]
        return {
            "count": len(records),
            "mean_realtime_multiplier": mean(multipliers) if multipliers else None,
            "median_realtime_multiplier": median(multipliers) if multipliers else None,
            "mean_response_latency_ms": mean([record.response_latency_ms for record in records]) if records else None,
            "total_audio_seconds": sum(record.audio_seconds for record in records),
            "total_generation_seconds": sum(record.generation_seconds for record in records),
        }

    def stats_by_model(self) -> dict:
        groups = {}
        for record in self.recent_syntheses():
            group = groups.setdefault(
                record.model_id,
                {"model_name": record.model_name, "records": []},
            )
            group["records"].append(record)
        result = {}
        for model_id, group in groups.items():
            records = group["records"]
            multipliers = [record.realtime_multiplier for record in records if record.realtime_multiplier is not None]
            result[model_id] = {
                "model_id": model_id,
                "model_name": group["model_name"],
                "count": len(records),
                "mean_response_latency_ms": mean([record.response_latency_ms for record in records]),
                "mean_realtime_multiplier": mean(multipliers) if multipliers else None,
            }
        return result

    def add_log(self, *, level: str, logger: str, message: str) -> None:
        with self._lock:
            connection = self._open()
            try:
                connection.execute(
                    "INSERT INTO logs (timestamp, level, logger, message) VALUES (?, ?, ?, ?)",
                    (time.time(), level, logger, message),
                )
                rows = connection.execute("SELECT rowid FROM logs ORDER BY rowid ASC").fetchall()
                excess = rows[:-self.log_limit] if len(rows) > self.log_limit else []
                connection.executemany("DELETE FROM logs WHERE rowid = ?", [(row[0],) for row in excess])
                connection.commit()
            finally:
                connection.close()

    def recent_logs(self) -> list[dict]:
        with self._lock:
            connection = self._open()
            try:
                rows = connection.execute(
                    "SELECT id, timestamp, level, logger, message FROM logs ORDER BY id DESC LIMIT ?",
                    (self.log_limit,),
                ).fetchall()
                return [
                    {"id": row[0], "timestamp": row[1], "level": row[2], "logger": row[3], "message": row[4]}
                    for row in rows
                ]
            finally:
                connection.close()
