"""WAV storage for generated test-voice and Wyoming samples."""

from __future__ import annotations

import wave
from pathlib import Path


class WavAudioStore:
    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory).expanduser()
        self.directory.mkdir(parents=True, exist_ok=True)

    def _path(self, filename: str) -> Path:
        if not filename or Path(filename).name != filename or not filename.endswith(".wav"):
            raise ValueError("Audio filename must be a simple .wav filename")
        return self.directory / filename

    def save(
        self,
        pcm: bytes,
        record_id: str,
        *,
        rate: int = 22050,
        width: int = 2,
        channels: int = 1,
    ) -> str:
        if Path(record_id).name != record_id:
            raise ValueError("Record ID must be a simple filename component")
        filename = f"{record_id}.wav"
        path = self._path(filename)
        temporary = path.with_name(f"{path.name}.tmp")
        try:
            with wave.open(str(temporary), "wb") as output:
                output.setnchannels(channels)
                output.setsampwidth(width)
                output.setframerate(rate)
                output.writeframes(pcm)
            temporary.replace(path)
        finally:
            if temporary.exists():
                temporary.unlink()
        return filename

    def read(self, filename: str) -> bytes:
        return self._path(filename).read_bytes()

    def delete(self, filename: str | None) -> None:
        if not filename:
            return
        try:
            self._path(filename).unlink()
        except (FileNotFoundError, ValueError):
            pass
