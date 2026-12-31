# Voice package format

`wyoming-easy-tts` imports voice packages as uncompressed `.tar` archives. The format is deliberately small so voice-trainer projects can produce packages without depending on the service implementation.

## Archive layout

A package must contain `voice_config.yml` at the archive root. All referenced files are relative to that root. The initial format accepts regular files and directories only; links, special files, absolute paths, `..` path components, duplicate entries, and archives larger than 8 GiB are rejected.

A minimal Piper package contains:

```text
voice_config.yml
voice.onnx
voice.onnx.json
```

A StyleTTS 2 package contains its `.pth` checkpoint and, when required by the checkpoint, a matching YAML config and the required ASR, JDC, and PLBERT auxiliary files.

An OmniVoice package contains `model.safetensors`, `config.json`, and `tokenizer.json`; `tokenizer_config.json` and `chat_template.jinja` are also recommended. The service fetches the shared `audio_tokenizer/` components once into a central cache instead of requiring them in every package.

## voice_config.yml

Required fields:

- `schema_version`: currently `1`.
- `name`: the initial display name. The importer allows the user to replace it without changing the stable model ID.
- `engine`: `styletts2`, `piper`, or `omnivoice`.
- `checkpoint`: a safe relative path to the `.pth`, `.onnx`, or `.safetensors` checkpoint.

Optional fields:

- `config`: companion config path. Piper defaults to `<checkpoint>.json` when omitted.
- `languages`: list of language tags advertised to Wyoming.
- `speakers`: list of speaker names for multi-speaker voices.
- `description`: human-readable description.
- `diffusion_steps`: positive integer diffusion steps for StyleTTS 2 or OmniVoice.
- `speed_multiplier`: positive speaking-speed factor; defaults to `1.0`.
- `attribution`: an object with `name` and `url`.
- `license`: license or license identifier for the voice files.

Example:

```yaml
schema_version: 1
name: "My custom voice"
engine: styletts2
checkpoint: "epoch_2nd_00100.pth"
config: "config.yml"
languages: ["en-US"]
attribution:
  name: "Voice author"
  url: "https://example.invalid/voice"
license: "CC-BY-4.0"
```

## Validation and import

The importer validates YAML/JSON syntax, checkpoint suffixes, companion files, and archive safety before atomically moving the package into the model directory. A package is identified by a stable ID derived from its archive content. The protected default model cannot be deleted.

## Trainer notes

Trainers should:

1. Set `schema_version` to `1` and use one of the supported engine identifiers.
2. Include every file required by the checkpoint, including companion configs and auxiliary models.
3. Provide attribution and license information when redistributing a voice.
4. Avoid absolute paths, links, and top-level wrapper directories.
5. Treat `name` as a suggested display name; importers may override it.

Future schema versions and compressed tar variants can be added without changing the importer interface.
