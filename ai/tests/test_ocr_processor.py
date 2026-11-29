"""Tests for the stub processor's fault injection (D-035) and processor selection (D-036)."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pypdf import PdfWriter

from app.ocr_processor import CRASH_EXIT_CODE, StubProcessor, pdf_title, processor_from_env


class InjectedExit(Exception):
    pass


def write_pdf(folder: str, title: str) -> str:
    writer = PdfWriter()
    writer.add_blank_page(width=595, height=842)
    writer.add_metadata({"/Title": title})
    path = Path(folder) / f"{abs(hash(title))}.pdf"
    with path.open("wb") as handle:
        writer.write(handle)
    return str(path)


class StubCrashMarkerTest(unittest.TestCase):
    def setUp(self) -> None:
        self.folder = tempfile.TemporaryDirectory()
        self.exits: list[int] = []

    def tearDown(self) -> None:
        self.folder.cleanup()

    def exit_fn(self, code: int) -> None:
        self.exits.append(code)
        raise InjectedExit

    def processor(self, marker: str) -> StubProcessor:
        return StubProcessor(delay_ms=0, crash_marker=marker, exit_fn=self.exit_fn)

    def test_title_with_the_marker_ends_the_process(self) -> None:
        path = write_pdf(self.folder.name, "loan POISON-DOC 001")
        with self.assertRaises(InjectedExit):
            self.processor("POISON-DOC").run({"job_id": "j1", "document_path": path})
        self.assertEqual(self.exits, [CRASH_EXIT_CODE])

    def test_title_without_the_marker_is_processed(self) -> None:
        path = write_pdf(self.folder.name, "ordinary loan application")
        result = self.processor("POISON-DOC").run({"job_id": "j1", "document_path": path, "sha256": "x"})
        self.assertEqual(result["engine"], "stub")
        self.assertEqual(self.exits, [])

    def test_no_marker_configured_never_crashes(self) -> None:
        path = write_pdf(self.folder.name, "POISON-DOC but injection is off")
        self.processor("").run({"job_id": "j1", "document_path": path})
        self.assertEqual(self.exits, [])

    def test_missing_file_has_no_title_and_does_not_crash(self) -> None:
        self.assertEqual(pdf_title(str(Path(self.folder.name) / "missing.pdf")), "")
        self.processor("POISON-DOC").run({"job_id": "j1", "document_path": "/no/such/file.pdf"})
        self.assertEqual(self.exits, [])


class ProcessorSelectionTest(unittest.TestCase):
    def test_tesseract_is_the_default(self) -> None:
        with patch.dict(os.environ, {}, clear=False), patch("app.ocr_tesseract.TesseractProcessor") as engine:
            os.environ.pop("OCR_PROCESSOR", None)
            self.assertIs(processor_from_env(), engine.return_value)

    def test_stub_can_be_chosen_for_queue_experiments(self) -> None:
        with patch.dict(os.environ, {"OCR_PROCESSOR": "stub", "OCR_STUB_DELAY_MS": "5"}):
            processor = processor_from_env()
        self.assertIsInstance(processor, StubProcessor)
        self.assertEqual(processor.delay_ms, 5)

    def test_unknown_processor_is_rejected(self) -> None:
        with patch.dict(os.environ, {"OCR_PROCESSOR": "magic"}), self.assertRaises(ValueError):
            processor_from_env()


if __name__ == "__main__":
    unittest.main()
