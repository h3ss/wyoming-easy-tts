from __future__ import annotations

from wyoming_easy_tts.info import build_info
from wyoming_easy_tts.models import ModelRecord


def model():
    return ModelRecord(
        id="voice-1",
        name="Test voice",
        engine="piper",
        root="/tmp/voice-1",
        metadata={
            "name": "Test voice",
            "engine": "piper",
            "languages": ["en-US"],
            "speakers": ["default"],
            "description": "A test voice",
        },
        protected=False,
    )


def test_build_info_advertises_installed_voices_and_streaming():
    info = build_info([model()])

    assert len(info.tts) == 1
    program = info.tts[0]
    assert program.supports_synthesize_streaming is True
    assert len(program.voices) == 1
    voice = program.voices[0]
    assert voice.name == "Test voice"
    assert voice.languages == ["en-US"]
    assert voice.installed is True
    assert voice.speakers[0].name == "default"
