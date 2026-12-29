from __future__ import annotations

from wyoming_easy_tts.default_models import DEFAULT_MODEL_ID, DefaultModelBootstrap
from wyoming_easy_tts.models import ModelRegistry
from wyoming_easy_tts.packages import PackageImportResult


def test_bootstrap_downloads_and_protects_default_once(tmp_path):
    registry = ModelRegistry(tmp_path / "models.db")
    root = tmp_path / "default"
    root.mkdir()
    calls = []

    def download():
        calls.append(True)
        return PackageImportResult(
            model_id="content-id",
            metadata={"name": "StyleTTS2 LJSpeech", "engine": "styletts2", "checkpoint": "model.pth"},
            root=root,
        )

    bootstrap = DefaultModelBootstrap(registry, download)
    first = bootstrap.ensure()
    second = bootstrap.ensure()

    assert first.id == DEFAULT_MODEL_ID
    assert first.protected is True
    assert second.id == DEFAULT_MODEL_ID
    assert len(calls) == 1


def test_bootstrap_reuses_existing_default(tmp_path):
    registry = ModelRegistry(tmp_path / "models.db")
    root = tmp_path / "default"
    root.mkdir()
    registry.register(
        DEFAULT_MODEL_ID,
        {"name": "Default", "engine": "styletts2", "checkpoint": "model.pth"},
        root,
        protected=True,
    )

    def download():
        raise AssertionError("downloader should not be called")

    record = DefaultModelBootstrap(registry, download).ensure()
    assert record.id == DEFAULT_MODEL_ID
