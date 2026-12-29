"""Build Wyoming service metadata from the current model registry."""

from __future__ import annotations

from typing import Iterable

from wyoming.info import Attribution, Info, TtsProgram, TtsVoice, TtsVoiceSpeaker

from . import __version__
from .models import ModelRecord

PROGRAM_NAME = "wyoming-easy-tts"
DEFAULT_ATTRIBUTION = Attribution(
    name="wyoming-easy-tts",
    url="https://github.com/h3ss/wyoming-easy-tts",
)


def _attribution(metadata: dict) -> Attribution:
    value = metadata.get("attribution")
    if isinstance(value, dict) and value.get("name") and value.get("url"):
        return Attribution(name=value["name"], url=value["url"])
    return DEFAULT_ATTRIBUTION


def build_info(models: Iterable[ModelRecord]) -> Info:
    voices = []
    for model in models:
        metadata = model.metadata
        speakers = metadata.get("speakers") or []
        voices.append(
            TtsVoice(
                name=model.name,
                attribution=_attribution(metadata),
                installed=True,
                description=metadata.get("description"),
                version=metadata.get("version"),
                languages=metadata.get("languages") or ["en-US"],
                speakers=[TtsVoiceSpeaker(name=speaker) for speaker in speakers] or None,
            )
        )
    program = TtsProgram(
        name=PROGRAM_NAME,
        attribution=DEFAULT_ATTRIBUTION,
        installed=True,
        description="Modular local Wyoming text-to-speech",
        version=__version__,
        voices=voices,
        supports_synthesize_streaming=True,
    )
    return Info(tts=[program])
