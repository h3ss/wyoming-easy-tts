from __future__ import annotations

from wyoming_easy_tts import device


def test_device_detection_prefers_cuda(monkeypatch):
    monkeypatch.setattr(device, "_cuda_available", lambda: True)
    monkeypatch.setattr(device, "_cuda_backend", lambda: "cuda")
    assert device.detect_device() == "cuda"


def test_device_detection_falls_back_to_cpu(monkeypatch):
    monkeypatch.setattr(device, "_cuda_available", lambda: False)
    monkeypatch.setattr(device, "_vulkan_available", lambda: False)
    monkeypatch.setattr(device, "_mps_available", lambda: False)
    assert device.detect_device() == "cpu"


def test_rocm_preserves_display_backend(monkeypatch):
    monkeypatch.setattr(device, "_cuda_available", lambda: True)
    monkeypatch.setattr(device, "_cuda_backend", lambda: "rocm")
    assert device.resolve_device_backend("rocm") == ("rocm", "cuda")
