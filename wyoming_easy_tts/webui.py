"""Small threaded web UI for model testing and synthesis monitoring."""

from __future__ import annotations

import json
import logging
import shutil
import tempfile
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from pathlib import Path
from urllib.parse import unquote, urlsplit

from .audio import WavAudioStore
from .config import ResolvedConfig, update_config_file
from .models import ModelRegistry
from .sqlite_store import SynthesisStore
from .uploads import parse_multipart_stream, upload_model

_LOGGER = logging.getLogger(__name__)


class WebUI:
    def __init__(
        self,
        registry: ModelRegistry,
        cache,
        store: SynthesisStore,
        audio_store: WavAudioStore,
        host: str = "0.0.0.0",
        port: int = 8080,
        config: ResolvedConfig | None = None,
        models_dir=None,
    ) -> None:
        self.registry = registry
        self.cache = cache
        self.store = store
        self.audio_store = audio_store
        self.config = config
        self.models_dir = models_dir
        self.host = host
        self.port = port
        self._server = None
        self._thread = None
        self._index_bytes = files("wyoming_easy_tts").joinpath("webui_index.html").read_bytes()

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def start(self) -> None:
        if self._server is not None:
            return
        handler = self._make_handler()
        try:
            self._server = ThreadingHTTPServer((self.host, self.port), handler)
        except OSError as exc:
            raise RuntimeError(f"Could not start web UI on {self.host}:{self.port}: {exc}") from exc
        self._server.daemon_threads = True
        self.port = self._server.server_address[1]
        self._thread = threading.Thread(target=self._server.serve_forever, name="wyoming-easy-tts-web", daemon=True)
        self._thread.start()
        _LOGGER.info("Web UI ready on %s", self.url)

    def stop(self) -> None:
        if self._server is None:
            return
        self._server.shutdown()
        self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=2)
        self._server = None
        self._thread = None

    def _state(self) -> dict:
        loaded = set(self.cache.loaded_ids())
        model_stats = self.store.stats_by_model()
        memory_usage = self.cache.memory_usage() if hasattr(self.cache, "memory_usage") else {}
        models = []
        for model in self.registry.list_models():
            value = model.as_dict()
            value["loaded"] = model.id in loaded
            value["stats"] = model_stats.get(model.id)
            usage = memory_usage.get(model.id)
            value["memory"] = (
                {
                    "process_rss_bytes": usage.process_rss_bytes,
                    "cuda_peak_bytes": usage.cuda_peak_bytes,
                }
                if usage is not None
                else {}
            )
            value["options"] = {
                "diffusion_steps": model.metadata.get(
                    "diffusion_steps", 32 if model.engine == "omnivoice" else 5
                ),
                "speed_multiplier": model.metadata.get("speed_multiplier", 1.0),
            }
            models.append(value)
        syntheses = []
        for record in self.store.recent_syntheses():
            value = record.as_dict()
            if record.audio_filename:
                value["audio_url"] = f"api/audio/{record.audio_filename}"
            syntheses.append(value)
        return {
            "models": models,
            "stats": self.store.stats(),
            "syntheses": syntheses,
            "logs": self.store.recent_logs(),
            "config": self.config.ui_settings() if self.config is not None else [],
            "config_path": self.config.path if self.config is not None else None,
        }

    def _save_config(self, payload: dict) -> dict:
        if self.config is None or not self.config.path:
            raise ValueError("No configuration file is available")
        settings = {item["key"]: item for item in self.config.ui_settings()}
        key = payload.get("key")
        if key not in settings:
            raise ValueError("Unknown configuration setting")
        setting = settings[key]
        if not setting["editable"]:
            raise PermissionError(f"{key} is overridden by {setting['overridden_by']}")
        saved = update_config_file(self.config.path, {key: payload.get("value")})
        self.config.values[key] = saved[key]
        self.config.sources[key] = "file"
        self.config.origins[key] = self.config.path
        return {"saved": True, "key": key, "value": saved[key]}

    def _make_handler(self):
        ui = self

        class DashboardHandler(BaseHTTPRequestHandler):
            server_version = "WyomingEasyTTS/1.0"

            def do_GET(self) -> None:
                path = self._normalized_path()
                if path in ("/", "/index.html"):
                    self._send_bytes(ui._index_bytes, "text/html; charset=utf-8")
                elif path == "/api/state":
                    self._send_json(ui._state())
                elif path == "/api/health":
                    self._send_json({"status": "ok"})
                elif path.startswith("/api/audio/"):
                    self._send_audio(unquote(path.rsplit("/", 1)[-1]))
                else:
                    self._send_bytes(b"Not found\n", "text/plain; charset=utf-8", 404)

            def do_POST(self) -> None:
                path = self._normalized_path()
                is_model_action = path.startswith("/api/models/") and path.endswith(("/rename", "/delete", "/options"))
                if path not in {"/api/test-voice", "/api/config", "/api/models/upload"} and not is_model_action:
                    self._send_bytes(b"Not found\n", "text/plain; charset=utf-8", 404)
                    return
                if path == "/api/models/upload":
                    temp_dir = None
                    try:
                        if ui.models_dir is None:
                            raise ValueError("Model directory is not configured")
                        length = int(self.headers.get("Content-Length", "0"))
                        models_dir = Path(ui.models_dir)
                        models_dir.mkdir(parents=True, exist_ok=True)
                        temp_dir = Path(
                            tempfile.mkdtemp(prefix=".upload-stream-", dir=models_dir)
                        )
                        fields, uploaded_files = parse_multipart_stream(
                            self.headers.get("Content-Type", ""),
                            self.rfile,
                            length,
                            temp_dir,
                        )
                        record = upload_model(ui.registry, ui.models_dir, uploaded_files, fields)
                        ui.cache.reconcile(ui.registry.list_models())
                        self._send_json(record.as_dict(), status=201)
                    except Exception as exc:
                        _LOGGER.warning("Model upload failed: %s", exc)
                        self._send_json({"error": str(exc)}, status=400)
                    finally:
                        if temp_dir is not None:
                            shutil.rmtree(temp_dir, ignore_errors=True)
                    return
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    payload = json.loads(self.rfile.read(length))
                    if path == "/api/config":
                        self._send_json(ui._save_config(payload))
                        return
                    if is_model_action:
                        model_id = path.split("/")[3]
                        if path.endswith("/options"):
                            record = ui.registry.update_options(
                                model_id,
                                diffusion_steps=payload.get("diffusion_steps"),
                                speed_multiplier=payload.get("speed_multiplier"),
                            )
                            ui.cache.reconcile(ui.registry.list_models())
                            ui.cache.reload(model_id)
                            self._send_json(record.as_dict())
                            return
                        if path.endswith("/delete"):
                            ui.registry.delete(model_id)
                            ui.cache.reconcile(ui.registry.list_models())
                            self._send_json({"deleted": True})
                            return
                        record = ui.registry.rename(model_id, payload["name"])
                        ui.cache.reconcile(ui.registry.list_models())
                        self._send_json(record.as_dict())
                        return
                    model_id = payload["model_id"]
                    text = payload["text"]
                    if not isinstance(text, str) or not text.strip():
                        raise ValueError("Text cannot be empty")
                    model = next((item for item in ui.registry.list_models() if item.id == model_id), None)
                    if model is None:
                        self._send_json({"error": "Unknown model"}, status=404)
                        return
                    request_started = time.perf_counter()
                    adapter = ui.cache.touch(model.id)
                    generation_started = time.perf_counter()
                    chunks = list(adapter.synthesize(text))
                    generation_seconds = time.perf_counter() - generation_started
                    if not chunks:
                        raise ValueError("Engine returned no audio")
                    first = chunks[0]
                    pcm = b"".join(chunk.pcm for chunk in chunks)
                    record_id = uuid.uuid4().hex
                    filename = ui.audio_store.save(
                        pcm,
                        record_id,
                        rate=first.sample_rate,
                        width=first.sample_width,
                        channels=first.channels,
                    )
                    response_latency = (time.perf_counter() - request_started) * 1000
                    record = ui.store.add_synthesis(
                        text=text,
                        model_id=model.id,
                        model_name=model.name,
                        engine=model.engine,
                        audio_seconds=len(pcm) / (first.sample_rate * first.sample_width * first.channels),
                        generation_seconds=generation_seconds,
                        response_latency_ms=response_latency,
                        first_audio_latency_ms=response_latency,
                        audio_filename=filename,
                        sample_rate=first.sample_rate,
                        sample_width=first.sample_width,
                        channels=first.channels,
                        record_id=record_id,
                    )
                    self._send_json(
                        {"record": record.as_dict(), "audio_url": f"api/audio/{filename}"},
                        status=201,
                    )
                except PermissionError as exc:
                    self._send_json({"error": str(exc)}, status=409)
                except Exception as exc:
                    _LOGGER.warning("Test voice request failed: %s", exc)
                    self._send_json({"error": str(exc)}, status=500)

            def _normalized_path(self) -> str:
                path = urlsplit(self.path).path
                prefix = self.headers.get("X-Forwarded-Prefix") or self.headers.get("X-Ingress-Path")
                if prefix:
                    prefix = "/" + prefix.strip("/")
                    if path == prefix or path.startswith(prefix + "/"):
                        path = path[len(prefix):] or "/"
                return path

            def _send_json(self, value: dict, status: int = 200) -> None:
                self._send_bytes(json.dumps(value).encode("utf-8"), "application/json; charset=utf-8", status)

            def _send_audio(self, filename: str) -> None:
                try:
                    content = ui.audio_store.read(filename)
                except (FileNotFoundError, ValueError):
                    self._send_bytes(b"Not found\n", "text/plain; charset=utf-8", 404)
                    return
                self._send_bytes(content, "audio/wav")

            def _send_bytes(self, content: bytes, content_type: str, status: int = 200) -> None:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(content)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(content)

            def log_message(self, format: str, *args) -> None:
                _LOGGER.debug("Web UI: " + format, *args)

        return DashboardHandler
