from __future__ import annotations

from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.info import Describe
from wyoming.tts import Synthesize, SynthesizeChunk, SynthesizeStart, SynthesizeStop, SynthesizeStopped

from wyoming_easy_tts.engines.base import EngineAudio
from wyoming_easy_tts.handler import TtsEventHandler
from wyoming_easy_tts.models import ModelRecord


def model():
    return ModelRecord(
        id="voice-1",
        name="Test voice",
        engine="fake",
        root="/tmp/voice-1",
        metadata={"name": "Test voice", "engine": "fake", "languages": ["en-US"]},
        protected=False,
    )


class FakeRegistry:
    def list_models(self):
        return [model()]


class FakeCache:
    def __init__(self, adapter):
        self.adapter = adapter

    def reconcile(self, models):
        pass

    def touch(self, model_id):
        return self.adapter


class FakeAdapter:
    def synthesize(self, text):
        yield EngineAudio(pcm=b"pcm", sample_rate=22050, sample_width=2, channels=1)


def make_handler():
    handler = TtsEventHandler(FakeRegistry(), FakeCache(FakeAdapter()), reader=None, writer=None)
    events = []

    async def write_event(event):
        events.append(event)

    handler.write_event = write_event
    return handler, events


async def test_describe_returns_current_info():
    handler, events = make_handler()
    await handler.handle_event(Describe().event())

    assert events[0].type == "info"
    assert events[0].data["tts"][0]["supports_synthesize_streaming"] is True


async def test_non_streaming_synthesis_emits_pcm_events():
    handler, events = make_handler()
    await handler.handle_event(Synthesize(text="Hello").event())

    assert [event.type for event in events] == ["audio-start", "audio-chunk", "audio-stop"]
    chunk = AudioChunk.from_event(events[1])
    assert chunk.audio == b"pcm"
    assert chunk.rate == 22050


async def test_streaming_synthesis_emits_audio_and_stopped():
    handler, events = make_handler()
    await handler.handle_event(SynthesizeStart().event())
    await handler.handle_event(SynthesizeChunk(text="Hello").event())
    await handler.handle_event(SynthesizeStop().event())

    assert [event.type for event in events] == [
        "audio-start",
        "audio-chunk",
        "audio-stop",
        "synthesize-stopped",
    ]
