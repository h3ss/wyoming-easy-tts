"""LRU cache for loaded voice models."""

from __future__ import annotations

from collections import OrderedDict
from itertools import count
from threading import RLock
from typing import Callable, Generic, Iterable, TypeVar

from .models import ModelRecord

T = TypeVar("T")


class ModelCacheError(ValueError):
    """Raised when a model is not installed."""


class ModelCache(Generic[T]):
    def __init__(
        self,
        slots: int,
        loader: Callable[[ModelRecord], T],
        unloader: Callable[[T], None],
    ) -> None:
        if slots < 1:
            raise ValueError("Model cache slots must be greater than zero")
        self._slots = slots
        self._loader = loader
        self._unloader = unloader
        self._loaded: OrderedDict[str, T] = OrderedDict()
        self._models: dict[str, ModelRecord] = {}
        self._usage: dict[str, int] = {}
        self._counter = count(1)
        self._lock = RLock()

    def reconcile(self, models: Iterable[ModelRecord]) -> None:
        model_list = list(models)
        with self._lock:
            self._models = {model.id: model for model in model_list}
            installed = set(self._models)
            for model_id in list(self._loaded):
                if model_id not in installed:
                    self._unloader(self._loaded.pop(model_id))
            while len(self._loaded) > self._slots:
                _, value = self._loaded.popitem(last=False)
                self._unloader(value)
            ordered = sorted(installed, key=lambda model_id: (-self._usage.get(model_id, 0), model_id))
            for model_id in ordered:
                if len(self._loaded) >= self._slots:
                    break
                if model_id not in self._loaded:
                    self._loaded[model_id] = self._loader(self._models[model_id])

    def touch(self, model_id: str) -> T:
        with self._lock:
            if model_id not in self._models:
                raise ModelCacheError(f"Unknown model: {model_id}")
            self._usage[model_id] = next(self._counter)
            if model_id in self._loaded:
                self._loaded.move_to_end(model_id)
                return self._loaded[model_id]
            if len(self._loaded) >= self._slots:
                _, value = self._loaded.popitem(last=False)
                self._unloader(value)
            value = self._loader(self._models[model_id])
            self._loaded[model_id] = value
            return value

    def loaded_ids(self) -> list[str]:
        with self._lock:
            return list(self._loaded)

    def reload(self, model_id: str) -> None:
        with self._lock:
            if model_id not in self._loaded:
                return
            value = self._loaded.pop(model_id)
            self._unloader(value)
            self._loaded[model_id] = self._loader(self._models[model_id])

    def memory_usage(self) -> dict:
        with self._lock:
            result = {}
            for model_id, adapter in self._loaded.items():
                if not hasattr(adapter, "memory_usage"):
                    continue
                try:
                    result[model_id] = adapter.memory_usage()
                except Exception:
                    continue
            return result
