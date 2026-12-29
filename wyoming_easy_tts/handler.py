"""Wyoming text-to-speech event handling."""

from __future__ import annotations

import asyncio
from typing import Callable, Iterable

from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.info import Describe
from wyoming.server import AsyncEventHandler
from wyoming.tts import (
    Synthesize,
    SynthesizeChunk,
    SynthesizeStart,
    SynthesizeStop,
    SynthesizeStopped,
)

from .engines.base import EngineAudio
from .info import build_info
from .models import ModelRecord, ModelRegistry


class TtsEventHandler(AsyncEventHandler):
    def __init__(
        self,
        registry: ModelRegistry,
        cache,
        info_builder: Callable = build_info,
        *args,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._registry = registry
        self._cache = cache
        self._info_builder = info_builder
        self._streaming = False
        self._stream_audio_started = False

    async def handle_event(self, event) -> bool:
        if Describe.is_type(event.type):
            await self.write_event(self._info_builder(self._registry.list_models()).event())
            return True
        if Synthesize.is_type(event.type):
            if not self._streaming:
                await self._synthesize(Synthesize.from_event(event))
            return True
        if SynthesizeStart.is_type(event.type):
            self._streaming = True
            self._stream_audio_started = False
            return True
        if SynthesizeChunk.is_type(event.type):
            if self._streaming:
                await self._synthesize_chunk(SynthesizeChunk.from_event(event).text)
            return True
        if SynthesizeStop.is_type(event.type):
            if self._streaming:
                if self._stream_audio_started:
                    await self.write_event(AudioStop().event())
                await self.write_event(SynthesizeStopped().event())
                self._streaming = False
                self._stream_audio_started = False
            return True
        return True

    def _select_model(self, models: list[ModelRecord], voice):
        if voice is not None and voice.name:
            for model in models:
                if model.name == voice.name or model.id == voice.name:
                    return model
        return models[0] if models else None

    def _adapter(self, voice):
        models = self._registry.list_models()
        self._cache.reconcile(models)
        model = self._select_model(models, voice)
        if model is None:
            raise RuntimeError("No TTS models are installed")
        return self._cache.touch(model.id)

    async def _synthesize(self, request) -> None:
        adapter = self._adapter(request.voice)
        chunks = await asyncio.to_thread(lambda: list(adapter.synthesize(request.text)))
        await self._send_audio(chunks)

    async def _synthesize_chunk(self, text: str) -> None:
        adapter = self._adapter(None)
        chunks = await asyncio.to_thread(lambda: list(adapter.synthesize(text)))
        for chunk in chunks:
            if not self._stream_audio_started:
                await self.write_event(
                    AudioStart(
                        rate=chunk.sample_rate,
                        width=chunk.sample_width,
                        channels=chunk.channels,
                    ).event()
                )
                self._stream_audio_started = True
            await self.write_event(
                AudioChunk(
                    rate=chunk.sample_rate,
                    width=chunk.sample_width,
                    channels=chunk.channels,
                    audio=chunk.pcm,
                ).event()
            )

    async def _send_audio(self, chunks: Iterable[EngineAudio]) -> None:
        chunks = list(chunks)
        if not chunks:
            return
        first = chunks[0]
        await self.write_event(
            AudioStart(
                rate=first.sample_rate,
                width=first.sample_width,
                channels=first.channels,
            ).event()
        )
        for chunk in chunks:
            await self.write_event(
                AudioChunk(
                    rate=chunk.sample_rate,
                    width=chunk.sample_width,
                    channels=chunk.channels,
                    audio=chunk.pcm,
                ).event()
            )
        await self.write_event(AudioStop().event())
