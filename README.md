# Wyoming Easy TTS

A modular, local Wyoming text-to-speech service with uploadable voice checkpoints and voice packages.

## Features

- Wyoming non-streaming and streaming synthesis with dynamic model metadata.
- Piper and StyleTTS 2 engine adapters behind a common interface.
- SQLite model registry, bounded synthesis history, metrics, and logs.
- A web dashboard with **Monitor**, **Models**, and **Configuration** tabs.
- Per-model test-voice modals with WAV playback and configuration save feedback.
- Per-model memory and performance metrics, plus raw checkpoint and `.tar` voice-package uploads.

## Installation

Install the core package and the engine extras you need:

```sh
uv pip install '.[piper]'
# or
uv pip install '.[styletts2]'
```

StyleTTS 2 also requires Git, eSpeak NG, and its PyTorch/audio dependencies. The protected `StyleTTS2 LJSpeech` bundle is downloaded automatically on first startup. The importable NeuralVox inference fork is GPL-licensed; retain its license and attribution notices when redistributing the model bundle.

## Tests

```sh
uv run --python 3.11 --extra dev pytest
```

## Voice packages

Voice packages are documented in [docs/VOICE_PACKAGE_FORMAT.md](docs/VOICE_PACKAGE_FORMAT.md). The format is intended to be shared with voice-trainer projects.
