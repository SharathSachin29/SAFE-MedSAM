"""Bounded single-flight GPU inference lock and queue coordinator."""

from __future__ import annotations

import asyncio
import threading
import time
from contextlib import asynccontextmanager
from typing import AsyncIterator, Dict

from backend.core.exceptions import QueueBusyError


class BoundedInferenceLock:
    """Allows strictly ONE active GPU/model inference at a time with bounded waiting."""

    def __init__(self, max_queue_size: int = 4, timeout_sec: float = 300.0) -> None:
        self.max_queue_size = max(1, int(max_queue_size))
        self.timeout_sec = float(timeout_sec)
        self._thread_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._active = 0
        self._waiting = 0
        self._total_acquired = 0
        self._total_rejected = 0
        self._last_acquire_wait_ms = 0.0

    @asynccontextmanager
    async def acquire(self) -> AsyncIterator[float]:
        with self._state_lock:
            if self._active + self._waiting >= self.max_queue_size + 1:
                self._total_rejected += 1
                raise QueueBusyError(
                    "Inference queue is full. Please retry shortly.",
                    detail={"active": self._active, "waiting": self._waiting, "max_queue_size": self.max_queue_size},
                )
            self._waiting += 1

        t0 = time.perf_counter()
        acquired = False
        try:
            loop = asyncio.get_running_loop()
            acquired = await loop.run_in_executor(None, lambda: self._thread_lock.acquire(timeout=self.timeout_sec))
            if not acquired:
                with self._state_lock:
                    self._total_rejected += 1
                raise QueueBusyError(
                    f"Timed out waiting for GPU lock after {self.timeout_sec:.1f}s.",
                    code="queue_timeout",
                )
            wait_ms = (time.perf_counter() - t0) * 1000.0
            with self._state_lock:
                self._waiting -= 1
                self._active += 1
                self._total_acquired += 1
                self._last_acquire_wait_ms = wait_ms
            yield wait_ms
        except BaseException:
            if not acquired:
                with self._state_lock:
                    if self._waiting > 0:
                        self._waiting -= 1
            raise
        finally:
            if acquired:
                with self._state_lock:
                    self._active -= 1
                self._thread_lock.release()

    def status(self) -> Dict[str, object]:
        with self._state_lock:
            return {
                "busy": self._active > 0,
                "active": self._active,
                "waiting": self._waiting,
                "max_queue_size": self.max_queue_size,
                "total_acquired": self._total_acquired,
                "total_rejected": self._total_rejected,
                "last_acquire_wait_ms": round(self._last_acquire_wait_ms, 2),
            }
