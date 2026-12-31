from __future__ import annotations

import pytest

from wyoming_easy_tts.engines.base import MemoryUsage
from wyoming_easy_tts.model_cache import ModelCache, ModelCacheError
from wyoming_easy_tts.models import ModelRecord


def record(model_id):
    return ModelRecord(
        id=model_id,
        name=model_id,
        engine="fake",
        root=model_id,
        metadata={"name": model_id, "engine": "fake"},
        protected=False,
    )


def test_loads_all_models_when_installed_fit_slots():
    loaded = []
    cache = ModelCache(2, lambda model: loaded.append(model.id) or model.id, lambda value: None)
    cache.reconcile([record("a"), record("b")])

    assert cache.loaded_ids() == ["a", "b"]
    assert loaded == ["a", "b"]


def test_touch_evicts_least_recently_used_model():
    cache = ModelCache(1, lambda model: model.id, lambda value: None)
    cache.reconcile([record("a"), record("b")])
    assert cache.loaded_ids() == ["a"]

    assert cache.touch("b") == "b"
    assert cache.loaded_ids() == ["b"]
    assert cache.touch("a") == "a"
    assert cache.loaded_ids() == ["a"]


def test_reconcile_unloads_removed_models():
    unloaded = []
    cache = ModelCache(2, lambda model: model.id, unloaded.append)
    cache.reconcile([record("a"), record("b")])
    cache.reconcile([record("b")])

    assert cache.loaded_ids() == ["b"]
    assert unloaded == ["a"]


def test_touch_rejects_unknown_model():
    cache = ModelCache(1, lambda model: model.id, lambda value: None)
    with pytest.raises(ModelCacheError):
        cache.touch("missing")


def test_memory_usage_collects_loaded_adapters():
    class Adapter:
        def memory_usage(self):
            return MemoryUsage(process_rss_bytes=123, cuda_peak_bytes=456)

    cache = ModelCache(1, lambda model: Adapter(), lambda value: None)
    cache.reconcile([record("a")])

    usage = cache.memory_usage()
    assert usage["a"].process_rss_bytes == 123
    assert usage["a"].cuda_peak_bytes == 456


def test_reload_loads_updated_model_options():
    loaded = []
    unloaded = []

    def loader(model):
        value = model.metadata.get("speed_multiplier", 1.0)
        loaded.append(value)
        return value

    cache = ModelCache(1, loader, unloaded.append)
    cache.reconcile([record("a")])
    assert cache.touch("a") == 1.0
    updated = record("a")
    updated.metadata["speed_multiplier"] = 1.5
    cache.reconcile([updated])
    cache.reload("a")

    assert loaded == [1.0, 1.5]
    assert unloaded == [1.0]
