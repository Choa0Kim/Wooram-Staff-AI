"""Tests for the stub processor's fault injection (stage 3-A hardening, D-035)."""
import tempfile
import unittest
from pathlib import Path

from pypdf import PdfWriter

from app.ocr_processor import CRASH_EXIT_CODE, StubProcessor, pdf_title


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


if __name__ == "__main__":
    unittest.main()
