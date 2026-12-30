from __future__ import annotations

import pytest

from wyoming_easy_tts.sqlite_store import SynthesisStore


def add(store, text="Hello", **overrides):
    values = {
        "text": text,
        "model_id": "voice-1",
        "model_name": "Voice",
        "engine": "piper",
        "audio_seconds": 2.0,
        "generation_seconds": 1.0,
        "response_latency_ms": 100.0,
        "sample_rate": 22050,
        "sample_width": 2,
        "channels": 1,
    }
    values.update(overrides)
    return store.add_synthesis(**values)


def test_history_metrics_and_retention(tmp_path):
    evicted = []
    store = SynthesisStore(tmp_path / "history.db", history_limit=2, on_evict=evicted.append)
    add(store, text="one")
    add(store, text="two", audio_seconds=4.0, generation_seconds=2.0)
    add(store, text="three")

    records = store.recent_syntheses()
    assert [record.text for record in records] == ["three", "two"]
    assert len(evicted) == 1
    assert evicted[0].text == "one"
    stats = store.stats()
    assert stats["count"] == 2
    assert stats["mean_realtime_multiplier"] == pytest.approx(2.0)
    assert stats["mean_response_latency_ms"] == pytest.approx(100.0)


def test_logs_are_bounded(tmp_path):
    store = SynthesisStore(tmp_path / "history.db", log_limit=2)
    for message in ("one", "two", "three"):
        store.add_log(level="INFO", logger="test", message=message)

    logs = store.recent_logs()
    assert [log["message"] for log in logs] == ["three", "two"]


def test_zero_generation_has_no_realtime_multiplier(tmp_path):
    store = SynthesisStore(tmp_path / "history.db")
    record = add(store, generation_seconds=0.0)
    assert record.realtime_multiplier is None


def test_stats_by_model_groups_metrics(tmp_path):
    store = SynthesisStore(tmp_path / "history.db")
    add(store, model_id="voice-1", model_name="One", response_latency_ms=100.0)
    add(store, model_id="voice-1", model_name="One", response_latency_ms=300.0)
    add(store, model_id="voice-2", model_name="Two", response_latency_ms=50.0)

    stats = store.stats_by_model()
    assert stats["voice-1"]["count"] == 2
    assert stats["voice-1"]["mean_response_latency_ms"] == pytest.approx(200.0)
    assert stats["voice-1"]["mean_realtime_multiplier"] == pytest.approx(2.0)
    assert stats["voice-2"]["count"] == 1
