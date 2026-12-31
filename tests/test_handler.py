from __future__ import annotations

from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.info import Describe
from wyoming.tts import Synthesize, SynthesizeChunk, SynthesizeStart, SynthesizeStop, SynthesizeStopped, SynthesizeVoice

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


async def test_streaming_synthesis_uses_voice_from_start_event():
    models = [
        ModelRecord("first", "First", "piper", "/tmp/first", {}, False),
        ModelRecord("second", "Second", "piper", "/tmp/second", {}, False),
    ]

    class Registry:
        def list_models(self):
            return models

    class Cache:
        def __init__(self):
            self.touched = []

        def reconcile(self, models):
            pass

        def touch(self, model_id):
            self.touched.append(model_id)
            return FakeAdapter()

    cache = Cache()
    handler, _ = make_handler()
    handler._registry = Registry()
    handler._cache = cache

    await handler.handle_event(
        SynthesizeStart(voice=SynthesizeVoice(name="Second")).event()
    )
    await handler.handle_event(SynthesizeChunk(text="Hello").event())
    await handler.handle_event(SynthesizeStop().event())

    assert cache.touched == ["second"]


async def test_wyoming_synthesis_is_recorded():
    class Store:
        def __init__(self):
            self.records = []

        def add_synthesis(self, **kwargs):
            self.records.append(kwargs)

    class AudioStore:
        def save(self, pcm, record_id, **kwargs):
            return f"{record_id}.wav"

    store = Store()
    handler = TtsEventHandler(
        FakeRegistry(),
        FakeCache(FakeAdapter()),
        reader=None,
        writer=None,
        store=store,
        audio_store=AudioStore(),
    )

    async def write_event(event):
        pass

    handler.write_event = write_event
    await handler.handle_event(Synthesize(text="Hello").event())

    assert len(store.records) == 1
    assert store.records[0]["text"] == "Hello"


async def test_streaming_synthesis_records_one_combined_request():
    models = [
        ModelRecord("first", "First", "piper", "/tmp/first", {}, False),
        ModelRecord("second", "Second", "piper", "/tmp/second", {}, False),
    ]

    class Registry:
        def list_models(self):
            return models

    class RecordingAdapter(FakeAdapter):
        def __init__(self):
            self.texts = []

        def synthesize(self, text):
            self.texts.append(text)
            yield from super().synthesize(text)

    class Cache:
        def __init__(self):
            self.adapter = RecordingAdapter()

        def reconcile(self, models):
            pass

        def touch(self, model_id):
            return self.adapter

    class Store:
        def __init__(self):
            self.records = []

        def add_synthesis(self, **kwargs):
            self.records.append(kwargs)

    class AudioStore:
        def save(self, pcm, record_id, **kwargs):
            return f"{record_id}.wav"

    store = Store()
    cache = Cache()
    handler, _ = make_handler()
    handler._registry = Registry()
    handler._cache = cache
    handler._store = store
    handler._audio_store = AudioStore()

    await handler.handle_event(
        SynthesizeStart(voice=SynthesizeVoice(name="Second")).event()
    )
    await handler.handle_event(SynthesizeChunk(text="Hello").event())
    await handler.handle_event(SynthesizeChunk(text=" world").event())
    await handler.handle_event(SynthesizeStop().event())

    assert len(store.records) == 1
    assert store.records[0]["text"] == "Hello world"
    assert store.records[0]["model_id"] == "second"
    assert cache.adapter.texts == ["Hello world"]


async def test_streaming_synthesis_flushes_complete_paragraphs():
    handler, _ = make_handler()
    texts = []

    async def synthesize(text):
        texts.append(text)

    handler._synthesize_chunk = synthesize
    await handler.handle_event(SynthesizeStart().event())
    await handler.handle_event(SynthesizeChunk(text="First paragraph.\n").event())
    assert texts == []
    await handler.handle_event(SynthesizeChunk(text="\nSecond paragraph.").event())
    assert texts == ["First paragraph.\n\n"]
    await handler.handle_event(SynthesizeStop().event())
    assert texts == ["First paragraph.\n\n", "Second paragraph."]
