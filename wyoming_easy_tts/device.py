"""Inference device discovery and normalization."""

from __future__ import annotations

AUTO_DEVICE = "auto"


def _torch():
    try:
        import torch
    except ImportError:
        return None
    return torch


def _cuda_available() -> bool:
    torch = _torch()
    if torch is None:
        return False
    try:
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _cuda_backend() -> str:
    torch = _torch()
    if torch is not None and getattr(torch.version, "hip", None):
        return "rocm"
    return "cuda"


def _vulkan_available() -> bool:
    try:
        import torchvulkan
    except ImportError:
        return False
    try:
        return bool(torchvulkan.is_available())
    except Exception:
        return False


def _mps_available() -> bool:
    torch = _torch()
    if torch is None:
        return False
    try:
        return bool(torch.backends.mps.is_available())
    except (AttributeError, RuntimeError):
        return False


def detect_device() -> str:
    if _cuda_available():
        return _cuda_backend()
    if _vulkan_available():
        return "vulkan"
    if _mps_available():
        return "mps"
    return "cpu"


def resolve_device_backend(device: str) -> tuple[str, str]:
    if device == AUTO_DEVICE:
        device = detect_device()
    if device == "rocm":
        if not _cuda_available() or _cuda_backend() != "rocm":
            raise RuntimeError("ROCm was requested but is not available")
        return "rocm", "cuda"
    if device == "vulkan" and not _vulkan_available():
        raise RuntimeError("Vulkan was requested but is not available")
    return device, device


def resolve_device(device: str) -> str:
    return resolve_device_backend(device)[1]
