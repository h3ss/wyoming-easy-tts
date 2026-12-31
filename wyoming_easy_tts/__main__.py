"""Command-line entry point for Wyoming Easy TTS."""

from __future__ import annotations

import asyncio
import logging
from functools import partial
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

from wyoming.server import AsyncServer

from .audio import WavAudioStore
from .config import load_config
from .device import resolve_device_backend
from .default_models import DefaultModelBootstrap, download_styletts2_default
from .discovery import register_zeroconf
from .engines.base import EngineError
from .engines.piper import PiperAdapter
from .engines.omnivoice import OmniVoiceAdapter
from .engines.styletts2 import StyleTTS2Adapter
from .handler import TtsEventHandler
from .model_cache import ModelCache
from .models import ModelRegistry
from .ports import serve_tcp_server, start_tcp_server
from .sqlite_store import SynthesisStore
from .webui import WebUI

_LOGGER = logging.getLogger(__name__)


def load_adapter(
    model,
    device: str,
    diffusion_steps: int = 5,
    speed_multiplier: float = 1.0,
    shared_dir: str | Path | None = None,
):
    default_diffusion_steps = 32 if model.engine == "omnivoice" else diffusion_steps
    model_diffusion_steps = model.metadata.get("diffusion_steps", default_diffusion_steps)
    model_speed_multiplier = model.metadata.get("speed_multiplier", speed_multiplier)
    if model.engine == "piper":
        adapter = PiperAdapter(
            use_cuda=device in {"cuda", "rocm"},
            speed_multiplier=model_speed_multiplier,
        )
        adapter.load(model)
        return adapter
    if model.engine == "styletts2":
        adapter = StyleTTS2Adapter(
            use_cuda=device in {"cuda", "rocm"},
            diffusion_steps=model_diffusion_steps,
            speed_multiplier=model_speed_multiplier,
        )
        adapter.load(model)
        return adapter
    if model.engine == "omnivoice":
        adapter = OmniVoiceAdapter(
            use_cuda=device in {"cuda", "rocm"},
            diffusion_steps=model_diffusion_steps,
            speed_multiplier=model_speed_multiplier,
            shared_dir=shared_dir,
        )
        adapter.load(model)
        return adapter
    raise EngineError(f"No adapter is available for engine {model.engine!r}")


async def main(argv=None) -> None:
    config = load_config(argv)
    logging.basicConfig(level=logging.INFO)
    _, device_backend = resolve_device_backend(config.values["device"])
    audio_store = WavAudioStore(config.values["audio_dir"])
    registry = ModelRegistry(config.values["db_path"])
    store = SynthesisStore(
        config.values["db_path"],
        history_limit=config.values["history_limit"],
        log_limit=config.values["log_limit"],
        on_evict=lambda record: audio_store.delete(record.audio_filename),
    )
    bootstrap = DefaultModelBootstrap(
        registry,
        lambda: download_styletts2_default(config.values["models_dir"]),
    )
    bootstrap.ensure()
    shared_dir = Path(config.values["models_dir"]).expanduser().parent / "shared"
    cache = ModelCache(
        config.values["model_slots"],
        loader=lambda model: load_adapter(
            model,
            device_backend,
            config.values["diffusion_steps"],
            shared_dir=shared_dir,
        ),
        unloader=lambda adapter: adapter.unload(),
    )
    cache.reconcile(registry.list_models())
    web_ui = None
    if config.values["web_ui"]:
        web_ui = WebUI(
            registry,
            cache,
            store,
            audio_store,
            host=config.values["web_ui_host"],
            port=config.values["web_ui_port"],
            config=config,
            models_dir=config.values["models_dir"],
        )
        web_ui.start()
    server = AsyncServer.from_uri(config.values["uri"])
    handler = partial(
        TtsEventHandler, registry, cache, store=store, audio_store=audio_store
    )
    zeroconf = None
    try:
        if urlsplit(config.values["uri"]).scheme == "tcp" and hasattr(server, "start"):
            listener = await start_tcp_server(
                server, handler, config.values["auto_port"]
            )
            parsed = urlsplit(config.values["uri"])
            if server.port != parsed.port:
                _LOGGER.warning(
                    "Wyoming port %s is unavailable; using port %s",
                    parsed.port,
                    server.port,
                )
            host = server.host or "0.0.0.0"
            netloc_host = f"[{host}]" if ":" in host else host
            uri = urlunsplit(
                parsed._replace(netloc=f"{netloc_host}:{server.port}")
            )
            zeroconf = await register_zeroconf(
                config.values["zeroconf"],
                config.values["zeroconf_name"],
                server,
                listener,
            )
            _LOGGER.info("Ready on %s", uri)
            await serve_tcp_server(server, listener)
        else:
            zeroconf = await register_zeroconf(
                config.values["zeroconf"], config.values["zeroconf_name"], server
            )
            _LOGGER.info("Ready on %s", config.values["uri"])
            await server.run(handler)
    finally:
        try:
            if zeroconf is not None:
                await zeroconf.async_close()
        finally:
            if web_ui is not None:
                web_ui.stop()


def run() -> None:
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    run()
