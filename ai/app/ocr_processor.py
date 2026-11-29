"""Document processors the OCR worker can run.

OCR_PROCESSOR picks one (D-036):

- tesseract (default)  real OCR, app/ocr_tesseract.py (stage 3-B)
- stub                 waits a fixed time and can fail on purpose, so the queue's behaviour
                       (backlog, retries, dead letters, more workers, backpressure) can be
                       measured without OCR cost (stage 3-A experiments)

Both follow the same `run(job) -> dict` interface.

Fault injection: if OCR_STUB_CRASH_MARKER is set and a document's PDF title contains
it, the stub ends the whole worker process at once, the way a real OCR engine can die
on a malformed file. This is how poison-message handling and container restarts are
tested; it is off by default.
"""
from __future__ import annotations

import logging
import os
import random
import time
from typing import Any, Callable, Protocol

logger = logging.getLogger("wooram.ocr_processor")
CRASH_EXIT_CODE = 70  # EX_SOFTWARE


class Processor(Protocol):
    name: str

    def run(self, job: dict[str, Any]) -> dict[str, Any]:
        """Process one job record and return a JSON-serialisable result, or raise on failure."""


class StubProcessingError(RuntimeError):
    """Injected failure used to exercise retries and the dead letter queue."""


def pdf_title(path: str | None) -> str:
    """The PDF's title metadata, or "" if the file or title is missing or unreadable."""
    if not path:
        return ""
    try:
        from pypdf import PdfReader

        metadata = PdfReader(path).metadata
        return str(metadata.title or "") if metadata else ""
    except Exception:  # noqa: BLE001 - an unreadable title only means "no marker"
        return ""


class StubProcessor:
    name = "stub"

    def __init__(
        self,
        delay_ms: int = 1000,
        fail_rate: float = 0.0,
        seed: int | None = None,
        crash_marker: str = "",
        exit_fn: Callable[[int], None] = os._exit,
    ) -> None:
        self.delay_ms = delay_ms
        self.fail_rate = fail_rate
        self.crash_marker = crash_marker
        self._exit = exit_fn
        self._random = random.Random(seed)

    def run(self, job: dict[str, Any]) -> dict[str, Any]:
        if self.crash_marker and self.crash_marker in pdf_title(job.get("document_path")):
            logger.error("injected crash on job %s (title contains %r)", job.get("job_id"), self.crash_marker)
            self._exit(CRASH_EXIT_CODE)
        time.sleep(self.delay_ms / 1000)
        if self._random.random() < self.fail_rate:
            raise StubProcessingError(f"injected failure (fail_rate={self.fail_rate})")
        return {"engine": self.name, "delay_ms": self.delay_ms, "document_sha256": job.get("sha256")}


def processor_from_env() -> Processor:
    kind = os.getenv("OCR_PROCESSOR", "tesseract").strip().lower()
    if kind == "tesseract":
        from .ocr_tesseract import TesseractProcessor

        return TesseractProcessor()
    if kind != "stub":
        raise ValueError(f"OCR_PROCESSOR must be 'tesseract' or 'stub', not {kind!r}")
    seed = os.getenv("OCR_STUB_SEED")
    return StubProcessor(
        delay_ms=int(os.getenv("OCR_STUB_DELAY_MS", "1000")),
        fail_rate=float(os.getenv("OCR_STUB_FAIL_RATE", "0")),
        seed=int(seed) if seed else None,
        crash_marker=os.getenv("OCR_STUB_CRASH_MARKER", ""),
    )
