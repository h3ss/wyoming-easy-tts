"""Wyoming text-to-speech event handling."""

from __future__ import annotations

import asyncio
import logging
import re
import time
import uuid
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

_LOGGER = logging.getLogger(__name__)


class TtsEventHandler(AsyncEventHandler):
    def __init__(
        self,
        registry: ModelRegistry,
        cache,
        *args,
        store=None,
        audio_store=None,
        info_builder: Callable = build_info,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._registry = registry
        self._cache = cache
        self._store = store
        self._audio_store = audio_store
        self._info_builder = info_builder
        self._streaming = False
        self._stream_audio_started = False
        self._stream_voice = None
        self._stream_text_parts = []
        self._stream_buffer = ""
        self._stream_chunks = []
        self._stream_model = None
        self._stream_generation_seconds = 0.0
        self._stream_request_started = 0.0
        self._stream_first_audio_latency_ms = None
        self._active_model = None

    async def handle_event(self, event) -> bool:
        if Describe.is_type(event.type):
            await self.write_event(self._info_builder(self._registry.list_models()).event())
            return True
        if Synthesize.is_type(event.type):
            if not self._streaming:
                await self._synthesize(Synthesize.from_event(event))
            return True
        if SynthesizeStart.is_type(event.type):
            start = SynthesizeStart.from_event(event)
            self._streaming = True
            self._stream_audio_started = False
            self._stream_voice = start.voice
            self._stream_text_parts = []
            self._stream_buffer = ""
            self._stream_chunks = []
            self._stream_model = None
            self._stream_generation_seconds = 0.0
            self._stream_request_started = time.perf_counter()
            self._stream_first_audio_latency_ms = None
            return True
        if SynthesizeChunk.is_type(event.type):
            if self._streaming:
                text = SynthesizeChunk.from_event(event).text
                self._stream_text_parts.append(text)
                self._stream_buffer += text
                await self._flush_paragraphs()
            return True
        if SynthesizeStop.is_type(event.type):
            if self._streaming:
                if self._stream_buffer.strip():
                    await self._synthesize_chunk(self._stream_buffer)
                if self._stream_audio_started:
                    await self.write_event(AudioStop().event())
                await self.write_event(SynthesizeStopped().event())
                if self._stream_chunks and self._stream_model is not None:
                    await self._record_streaming()
                self._streaming = False
                self._stream_audio_started = False
                self._stream_voice = None
                self._stream_text_parts = []
                self._stream_buffer = ""
                self._stream_chunks = []
                self._stream_model = None
                self._stream_generation_seconds = 0.0
                self._stream_request_started = 0.0
                self._stream_first_audio_latency_ms = None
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
        self._active_model = model
        return self._cache.touch(model.id)

    async def _synthesize(self, request) -> None:
        request_started = time.perf_counter()
        adapter = self._adapter(request.voice)
        model = self._active_model
        generation_started = time.perf_counter()
        chunks = await asyncio.to_thread(lambda: list(adapter.synthesize(request.text)))
        generation_seconds = time.perf_counter() - generation_started
        if chunks:
            response_latency_ms = (time.perf_counter() - request_started) * 1000
            await self._record_synthesis(
                request.text,
                model,
                chunks,
                generation_seconds,
                response_latency_ms,
                response_latency_ms,
            )
        await self._send_audio(chunks)

    async def _flush_paragraphs(self) -> None:
        # Flush only at blank-line boundaries; the final remainder is sent at stop.
        while True:
            match = re.search(r"\r?\n[ \t]*\r?\n", self._stream_buffer)
            if match is None:
                return
            paragraph = self._stream_buffer[: match.end()]
            self._stream_buffer = self._stream_buffer[match.end() :]
            if paragraph.strip():
                await self._synthesize_chunk(paragraph)

    async def _synthesize_chunk(self, text: str) -> None:
        adapter = self._adapter(self._stream_voice)
        model = self._active_model
        generation_started = time.perf_counter()
        chunks = await asyncio.to_thread(lambda: list(adapter.synthesize(text)))
        self._stream_generation_seconds += time.perf_counter() - generation_started
        if chunks:
            if self._stream_model is None:
                self._stream_model = model
                self._stream_first_audio_latency_ms = (
                    time.perf_counter() - self._stream_request_started
                ) * 1000
            self._stream_chunks.extend(chunks)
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

    async def _record_streaming(self) -> None:
        response_latency_ms = (time.perf_counter() - self._stream_request_started) * 1000
        await self._record_synthesis(
            "".join(self._stream_text_parts),
            self._stream_model,
            self._stream_chunks,
            self._stream_generation_seconds,
            response_latency_ms,
            self._stream_first_audio_latency_ms or response_latency_ms,
        )

    async def _record_synthesis(
        self,
        text: str,
        model: ModelRecord,
        chunks: list[EngineAudio],
        generation_seconds: float,
        response_latency_ms: float,
        first_audio_latency_ms: float,
    ) -> None:
        if self._store is None or self._audio_store is None or not chunks:
            return
        try:
            await asyncio.to_thread(
                self._save_synthesis,
                text,
                model,
                chunks,
                generation_seconds,
                response_latency_ms,
                first_audio_latency_ms,
            )
        except Exception as exc:
            _LOGGER.warning("Could not record synthesis: %s", exc)

    def _save_synthesis(
        self,
        text: str,
        model: ModelRecord,
        chunks: list[EngineAudio],
        generation_seconds: float,
        response_latency_ms: float,
        first_audio_latency_ms: float,
    ) -> None:
        first = chunks[0]
        pcm = b"".join(chunk.pcm for chunk in chunks)
        record_id = uuid.uuid4().hex
        filename = self._audio_store.save(
            pcm,
            record_id,
            rate=first.sample_rate,
            width=first.sample_width,
            channels=first.channels,
        )
        self._store.add_synthesis(
            text=text,
            model_id=model.id,
            model_name=model.name,
            engine=model.engine,
            audio_seconds=sum(chunk.seconds for chunk in chunks),
            generation_seconds=generation_seconds,
            response_latency_ms=response_latency_ms,
            first_audio_latency_ms=first_audio_latency_ms,
            audio_filename=filename,
            sample_rate=first.sample_rate,
            sample_width=first.sample_width,
            channels=first.channels,
            record_id=record_id,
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
