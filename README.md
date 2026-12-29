# Wyoming Easy TTS

A modular, local Wyoming text-to-speech service with uploadable voice checkpoints and voice packages.

## Development status

Milestone 1 is under development: layered configuration, safe `.tar` voice-package imports, and a SQLite model registry. Engine adapters, Wyoming protocol handling, the web UI, and HAOS/Docker packaging are being added next.

## Voice packages

Voice packages are documented in [docs/VOICE_PACKAGE_FORMAT.md](docs/VOICE_PACKAGE_FORMAT.md). The format is intended to be shared with voice-trainer projects.

## Tests

```sh
uv run --with pytest --with pytest-asyncio python -m pytest
```
