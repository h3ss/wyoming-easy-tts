from __future__ import annotations

import json
from urllib.request import Request, urlopen

from wyoming_easy_tts.audio import WavAudioStore
from wyoming_easy_tts.engines.base import EngineAudio
from wyoming_easy_tts.models import ModelRegistry
from wyoming_easy_tts.sqlite_store import SynthesisStore
from wyoming_easy_tts.webui import WebUI


class FakeAdapter:
    def synthesize(self, text):
        yield EngineAudio(pcm=b"pcm", sample_rate=22050, sample_width=2, channels=1)


class FakeCache:
    def loaded_ids(self):
        return ["voice-1"]

    def touch(self, model_id):
        return FakeAdapter()


def test_webui_generates_and_serves_test_voice(tmp_path):
    registry = ModelRegistry(tmp_path / "models.db")
    root = tmp_path / "voice"
    root.mkdir()
    registry.register(
        "voice-1",
        {"name": "Test voice", "engine": "piper", "languages": ["en-US"]},
        root,
    )
    store = SynthesisStore(tmp_path / "history.db")
    audio = WavAudioStore(tmp_path / "audio")
    ui = WebUI(registry, FakeCache(), store, audio, host="127.0.0.1", port=0)
    ui.start()
    try:
        with urlopen(ui.url + "/api/state") as response:
            state = json.load(response)
        assert state["models"][0]["loaded"] is True

        request = Request(
            ui.url + "/api/test-voice",
            data=json.dumps({"model_id": "voice-1", "text": "Hello"}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(request) as response:
            result = json.load(response)
        assert result["record"]["text"] == "Hello"
        with urlopen(ui.url + "/" + result["audio_url"]) as response:
            assert response.read().startswith(b"RIFF")
    finally:
        ui.stop()
