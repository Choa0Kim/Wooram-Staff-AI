"""Document processors the OCR worker can run.

Stage 3-A uses StubProcessor: it waits a fixed time and can fail on purpose, so the
queue's behaviour (backlog, retries, dead letters, more workers, backpressure) can be
measured before a real OCR engine exists. Stage 3-B swaps in the real OCR processor
behind the same `run(job) -> dict` interface.
"""
from __future__ import annotations

import os
import random
import time
from typing import Any, Protocol


class Processor(Protocol):
    name: str

    def run(self, job: dict[str, Any]) -> dict[str, Any]:
        """Process one job record and return a JSON-serialisable result, or raise on failure."""


class StubProcessingError(RuntimeError):
    """Injected failure used to exercise retries and the dead letter queue."""


class StubProcessor:
    name = "stub"

    def __init__(self, delay_ms: int = 1000, fail_rate: float = 0.0, seed: int | None = None) -> None:
        self.delay_ms = delay_ms
        self.fail_rate = fail_rate
        self._random = random.Random(seed)

    def run(self, job: dict[str, Any]) -> dict[str, Any]:
        time.sleep(self.delay_ms / 1000)
        if self._random.random() < self.fail_rate:
            raise StubProcessingError(f"injected failure (fail_rate={self.fail_rate})")
        return {"engine": self.name, "delay_ms": self.delay_ms, "document_sha256": job.get("sha256")}


def processor_from_env() -> Processor:
    seed = os.getenv("OCR_STUB_SEED")
    return StubProcessor(
        delay_ms=int(os.getenv("OCR_STUB_DELAY_MS", "1000")),
        fail_rate=float(os.getenv("OCR_STUB_FAIL_RATE", "0")),
        seed=int(seed) if seed else None,
    )
