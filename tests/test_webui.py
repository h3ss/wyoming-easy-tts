from __future__ import annotations

import json
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from wyoming_easy_tts.audio import WavAudioStore
from wyoming_easy_tts.config import load_config
from wyoming_easy_tts.engines.base import EngineAudio, MemoryUsage
from wyoming_easy_tts.models import ModelRegistry
from wyoming_easy_tts.sqlite_store import SynthesisStore
from wyoming_easy_tts.webui import WebUI


class FakeAdapter:
    def synthesize(self, text):
        yield EngineAudio(pcm=b"pcm", sample_rate=22050, sample_width=2, channels=1)


class FakeCache:
    def loaded_ids(self):
        return ["voice-1"]

    def reconcile(self, models):
        return None

    def reload(self, model_id):
        return None

    def touch(self, model_id):
        return FakeAdapter()

    def memory_usage(self):
        return {"voice-1": MemoryUsage(process_rss_bytes=123, cuda_peak_bytes=456)}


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


def test_webui_saves_configuration_values(tmp_path):
    config_path = tmp_path / "config.yaml"
    config_path.write_text("model_slots: 1\n")
    config = load_config(argv=[], environ={}, config_path=config_path)
    registry = ModelRegistry(tmp_path / "models.db")
    store = SynthesisStore(tmp_path / "history.db")
    ui = WebUI(
        registry,
        FakeCache(),
        store,
        WavAudioStore(tmp_path / "audio"),
        host="127.0.0.1",
        port=0,
        config=config,
    )
    ui.start()
    try:
        request = Request(
            ui.url + "/api/config",
            data=json.dumps({"key": "model_slots", "value": 3}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(request) as response:
            result = json.load(response)
        assert result["saved"] is True
        assert "model_slots: 3" in config_path.read_text()
        with urlopen(ui.url + "/api/state") as response:
            state = json.load(response)
        settings = {item["key"]: item for item in state["config"]}
        assert settings["model_slots"]["value"] == 3
        assert settings["model_slots"]["source"] == "file"
    finally:
        ui.stop()


def test_webui_rejects_overridden_configuration(tmp_path):
    config_path = tmp_path / "config.yaml"
    config_path.write_text("device: file-device\n")
    config = load_config(argv=[], environ={"WYOMING_TTS_DEVICE": "env-device"}, config_path=config_path)
    ui = WebUI(
        ModelRegistry(tmp_path / "models.db"),
        FakeCache(),
        SynthesisStore(tmp_path / "history.db"),
        WavAudioStore(tmp_path / "audio"),
        host="127.0.0.1",
        port=0,
        config=config,
    )
    ui.start()
    try:
        request = Request(
            ui.url + "/api/config",
            data=json.dumps({"key": "device", "value": "cpu"}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(HTTPError) as error:
            urlopen(request)
        assert error.value.code == 409
        assert config_path.read_text() == "device: file-device\n"
    finally:
        ui.stop()


def test_webui_renames_model(tmp_path):
    registry = ModelRegistry(tmp_path / "models.db")
    root = tmp_path / "voice"
    root.mkdir()
    registry.register("voice-1", {"name": "Original", "engine": "piper"}, root)
    ui = WebUI(
        registry,
        FakeCache(),
        SynthesisStore(tmp_path / "history.db"),
        WavAudioStore(tmp_path / "audio"),
        host="127.0.0.1",
        port=0,
    )
    ui.start()
    try:
        request = Request(
            ui.url + "/api/models/voice-1/rename",
            data=json.dumps({"name": "Renamed"}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(request) as response:
            result = json.load(response)
        assert result["name"] == "Renamed"
        assert registry.get("voice-1").name == "Renamed"
    finally:
        ui.stop()


def test_webui_deletes_model(tmp_path):
    registry = ModelRegistry(tmp_path / "models.db")
    root = tmp_path / "voice"
    root.mkdir()
    registry.register("voice-1", {"name": "Disposable", "engine": "piper"}, root)
    ui = WebUI(
        registry,
        FakeCache(),
        SynthesisStore(tmp_path / "history.db"),
        WavAudioStore(tmp_path / "audio"),
        host="127.0.0.1",
        port=0,
    )
    ui.start()
    try:
        request = Request(ui.url + "/api/models/voice-1/delete", data=b"{}", headers={"Content-Type": "application/json"}, method="POST")
        with urlopen(request) as response:
            result = json.load(response)
        assert result["deleted"] is True
        assert registry.get("voice-1") is None
        assert not root.exists()
    finally:
        ui.stop()


def test_webui_state_includes_model_metrics(tmp_path):
    registry = ModelRegistry(tmp_path / "models.db")
    root = tmp_path / "voice"
    root.mkdir()
    registry.register("voice-1", {"name": "Test voice", "engine": "piper"}, root)
    store = SynthesisStore(tmp_path / "history.db")
    store.add_synthesis(
        text="Hello",
        model_id="voice-1",
        model_name="Test voice",
        engine="piper",
        audio_seconds=2.0,
        generation_seconds=1.0,
        response_latency_ms=100.0,
        sample_rate=22050,
        sample_width=2,
        channels=1,
    )
    ui = WebUI(
        registry,
        FakeCache(),
        store,
        WavAudioStore(tmp_path / "audio"),
        host="127.0.0.1",
        port=0,
    )
    ui.start()
    try:
        with urlopen(ui.url + "/api/state") as response:
            state = json.load(response)
        model = state["models"][0]
        assert model["stats"]["count"] == 1
        assert model["stats"]["mean_realtime_multiplier"] == 2.0
        assert model["memory"]["process_rss_bytes"] == 123
        assert model["memory"]["cuda_peak_bytes"] == 456
        assert model["options"]["diffusion_steps"] == 5
        assert model["options"]["speed_multiplier"] == 1.0
    finally:
        ui.stop()


def test_webui_uploads_model(tmp_path):
    registry = ModelRegistry(tmp_path / "models.db")
    ui = WebUI(
        registry,
        FakeCache(),
        SynthesisStore(tmp_path / "history.db"),
        WavAudioStore(tmp_path / "audio"),
        host="127.0.0.1",
        port=0,
        models_dir=tmp_path / "models",
    )
    ui.start()
    try:
        body = (
            b"--boundary\r\nContent-Disposition: form-data; name=\"name\"\r\n\r\nUploaded voice\r\n"
            b"--boundary\r\nContent-Disposition: form-data; name=\"file\"; filename=\"custom.onnx\"\r\n\r\nonnx\r\n"
            b"--boundary\r\nContent-Disposition: form-data; name=\"file\"; filename=\"custom.onnx.json\"\r\n\r\n{}\r\n"
            b"--boundary--\r\n"
        )
        request = Request(
            ui.url + "/api/models/upload",
            data=body,
            headers={"Content-Type": "multipart/form-data; boundary=boundary"},
            method="POST",
        )
        with urlopen(request) as response:
            result = json.load(response)
        assert result["engine"] == "piper"
        assert result["name"] == "Uploaded voice"
        assert len(registry.list_models()) == 1
    finally:
        ui.stop()


def test_webui_updates_model_options(tmp_path):
    registry = ModelRegistry(tmp_path / "models.db")
    root = tmp_path / "voice"
    root.mkdir()
    registry.register("voice-1", {"name": "Test voice", "engine": "piper"}, root)
    ui = WebUI(
        registry,
        FakeCache(),
        SynthesisStore(tmp_path / "history.db"),
        WavAudioStore(tmp_path / "audio"),
        host="127.0.0.1",
        port=0,
    )
    ui.start()
    try:
        request = Request(
            ui.url + "/api/models/voice-1/options",
            data=json.dumps({"diffusion_steps": 8, "speed_multiplier": 1.5}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(request) as response:
            result = json.load(response)
        assert result["metadata"]["diffusion_steps"] == 8
        assert result["metadata"]["speed_multiplier"] == 1.5
    finally:
        ui.stop()
