from __future__ import annotations
import time
import asyncio
from functools import wraps
from typing import Callable, Iterator, Generator, Protocol, Any, Optional


class Predictable(Protocol):
    def predict(self, X) -> Any: ...


def simple_cache(ttl: float = 60.0):
    """Simple in-memory cache decorator with ttl (seconds)."""
    def deco(fn: Callable):
        store = {}

        @wraps(fn)
        def wrapper(*args, **kwargs):
            # create a hashable key from args/kwargs by using repr (safe for simple use)
            key = repr((args, tuple(sorted(kwargs.items()))))
            entry = store.get(key)
            now = time.time()
            if entry and now - entry[0] < ttl:
                return entry[1]
            res = fn(*args, **kwargs)
            store[key] = (now, res)
            return res

        def cache_clear():
            store.clear()

        wrapper.clear = cache_clear  # type: ignore[attr-defined]
        return wrapper

    return deco


def timed(fn: Callable):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        t0 = time.time()
        res = fn(*args, **kwargs)
        t1 = time.time()
        wrapper._last_runtime = t1 - t0  # type: ignore[attr-defined]
        return res

    return wrapper


class WindowIterator:
    """Iterator over a sliding window of a sequence."""

    def __init__(self, seq, size: int):
        self._seq = seq
        self._size = size
        self._i = 0

    def __iter__(self) -> Iterator[list]:
        self._i = 0
        return self

    def __next__(self) -> list:
        if self._i + self._size > len(self._seq):
            raise StopIteration
        window = self._seq[self._i:self._i + self._size]
        self._i += 1
        return window


def data_stream_generator(seq, chunk: int = 1) -> Generator[list, None, None]:
    """Yield chunks from a sequence as a generator."""
    for i in range(0, len(seq), chunk):
        yield seq[i:i + chunk]


class TrainerWrapper:
    """Advanced OOP wrapper showing private/protected/static members and async API."""

    _protected_cache_ttl = 30.0  # protected-like

    def __init__(self, model: Predictable):
        self.__private_model = model  # name-mangled private

    @staticmethod
    def static_info():
        return {"engine": "tf/bayes/smoke"}

    @simple_cache(ttl=10.0)
    def predict_cached(self, X):
        # public method using cached predictions
        return self.__private_model.predict(X)

    @timed
    def predict_timed(self, X):
        return self.__private_model.predict(X)

    async def predict_async(self, X):
        # Async wrapper simulating IO-bound work
        await asyncio.sleep(0)
        return self.__private_model.predict(X)


def bitwise_flags_set(value: int, mask: int) -> bool:
    return (value & mask) == mask


def bitwise_set(value: int, mask: int) -> int:
    return value | mask


def bitwise_clear(value: int, mask: int) -> int:
    return value & (~mask)


__all__ = [
    "Predictable",
    "simple_cache",
    "timed",
    "WindowIterator",
    "data_stream_generator",
    "TrainerWrapper",
    "bitwise_flags_set",
    "bitwise_set",
    "bitwise_clear",
]
