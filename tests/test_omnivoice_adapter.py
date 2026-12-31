from __future__ import annotations

import numpy as np
import pytest

from wyoming_easy_tts.engines.base import EngineError
from wyoming_easy_tts.engines.omnivoice import OmniVoiceAdapter
from wyoming_easy_tts.models import ModelRecord


def model(root):
    return ModelRecord(
        id="omnivoice-test",
        name="OmniVoice Test",
        engine="omnivoice",
        root=root,
        metadata={"checkpoint": "model.safetensors"},
        protected=False,
    )


def test_omnivoice_adapter_requires_model_files(tmp_path):
    adapter = OmniVoiceAdapter()
    with pytest.raises(EngineError):
        adapter.load(model(tmp_path))


def test_omnivoice_adapter_passes_generation_options(tmp_path):
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "model.safetensors").write_bytes(b"model")
    captured = {}

    class FakeModel:
        sampling_rate = 24000

        def generate(self, text, **kwargs):
            captured.update(kwargs)
            return [np.array([0.0, 0.5, -0.5, 1.0], dtype=np.float32)]

    adapter = OmniVoiceAdapter(
        diffusion_steps=16,
        speed_multiplier=1.25,
        model_loader=lambda root, use_cuda: FakeModel(),
    )
    adapter.load(model(tmp_path))
    chunks = list(adapter.synthesize("Hello"))

    assert captured["num_step"] == 16
    assert captured["speed"] == 1.25
    assert chunks[0].sample_rate == 24000
    assert len(chunks[0].pcm) == 8


def test_omnivoice_adapter_fetches_and_links_shared_audio_tokenizer(tmp_path):
    model_root = tmp_path / "model"
    model_root.mkdir()
    (model_root / "config.json").write_text("{}")
    (model_root / "model.safetensors").write_bytes(b"model")
    shared_dir = tmp_path / "shared"
    downloaded = []

    def downloader(target):
        downloaded.append(target)
        audio_tokenizer = target / "audio_tokenizer"
        audio_tokenizer.mkdir(parents=True)
        (audio_tokenizer / "config.json").write_text("{}")
        (audio_tokenizer / "model.safetensors").write_bytes(b"audio")
        (audio_tokenizer / "preprocessor_config.json").write_text("{}")

    adapter = OmniVoiceAdapter(
        shared_dir=shared_dir,
        component_downloader=downloader,
        model_loader=lambda root, use_cuda: object(),
    )
    adapter.load(model(model_root))

    assert downloaded
    assert (model_root / "audio_tokenizer").is_symlink()
    assert (model_root / "audio_tokenizer" / "model.safetensors").read_bytes() == b"audio"
