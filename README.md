# Wyoming Easy TTS

A modular, local Wyoming text-to-speech service with uploadable voice checkpoints and voice packages.

## Features

- Wyoming non-streaming and streaming synthesis with dynamic model metadata.
- Piper, StyleTTS 2, and OmniVoice engine adapters behind a common interface.
- Per-model diffusion-step and speed-multiplier controls.
- SQLite model registry, bounded synthesis history, metrics, and logs.
- Streaming multipart uploads with browser progress reporting.
- Home Assistant mDNS discovery with automatic TCP port fallback.
- A web dashboard with **Monitor**, **Models**, and **Configuration** tabs.
- Per-model test-voice modals with WAV playback and configuration save feedback.
- Per-model memory and performance metrics, plus raw checkpoint and `.tar` voice-package uploads.

## Installation

Install the core package and the engine extras you need:

```sh
uv pip install '.[piper]'
# or
uv pip install '.[styletts2]'
# or
uv pip install '.[omnivoice]'
```

StyleTTS 2 also requires Git, eSpeak NG, and its PyTorch/audio dependencies. The protected `StyleTTS2 LJSpeech` bundle is downloaded automatically on first startup. The importable NeuralVox inference fork is GPL-licensed; retain its license and attribution notices when redistributing the model bundle.

OmniVoice uses the Apache-2.0 `k2-fsa/OmniVoice` implementation. Upload a fine-tuned model bundle as a `.tar` voice package. The service fetches the shared `audio_tokenizer/` components once into a central cache beside the models directory, so each fine-tune does not need to duplicate them.

## Tests

```sh
uv run --python 3.11 --extra dev pytest
```

## Voice packages

Voice packages are documented in [docs/VOICE_PACKAGE_FORMAT.md](docs/VOICE_PACKAGE_FORMAT.md). The format is intended to be shared with voice-trainer projects.
