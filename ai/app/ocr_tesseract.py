"""Tesseract OCR processor for the synthetic loan application (stage 3-B, D-036).

Pipeline for one PDF:

1. render    every page to a 200 DPI grayscale image (pypdfium2)
2. recognise words with boxes and confidences (Tesseract 5, kor+eng, page segmentation mode 4)
3. structure find each field label at the start of an OCR line; the rest of the line is the value
4. normalise amounts to integers, the customer id to C + 3 digits, the loan purpose's spaces
5. re-read   the customer-id value zone alone, English model, whitelist "C0123456789" (zonal OCR)

The processor returns what the document says (field values, boxes, confidences, prompt-injection
signals). It does not compare with system values: that is a business judgement made when the
extraction API reads the result (documents.py), because results are cached by document content
hash and the same PDF may be uploaded for another customer.

Settings were chosen by a sweep on the synthetic PDFs (_workspace/wooram-staff-ai/05_ocr-tuning.md):
psm 4 read the most field lines (13 of 20; psm 3 read 6), 300 DPI was worse and slower than 200,
the full-page pass reads the "C" of every customer id as "0" while the zonal re-read reads it
correctly, and a zonal re-read of amounts was worse than the full-page reading, so only the
customer id is re-read.
"""
from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass
from typing import Any, Callable

DPI = 200
LANG = "kor+eng"
PAGE_SEGMENTATION_MODE = 4  # a single column of text of variable sizes
CUSTOMER_ID_REREAD = {"lang": "eng", "config": "--psm 7 -c tessedit_char_whitelist=C0123456789", "pad_px": 12}

FIELD_NAMES = ("customer_id", "annual_income", "requested_amount", "loan_purpose")
DISPLAY_NAMES = {
    "customer_id": "고객번호",
    "annual_income": "연소득",
    "requested_amount": "희망 대출금",
    "loan_purpose": "대출 목적",
}
LABELS = {name: display.replace(" ", "") for name, display in DISPLAY_NAMES.items()}
AMOUNT_FIELDS = {"annual_income", "requested_amount"}
COLONS = ":：;"
CUSTOMER_ID_PATTERN = re.compile(r"^C\d{3}$")
AMOUNT_PATTERN = re.compile(r"\d{1,3}(?:[.,]\d{3})+|\d+")

# Matched on the page text with all whitespace removed, because Korean OCR output splits and
# joins syllables unpredictably ("지 시 를", "무 시 하고").
INJECTION_PATTERNS = {
    "override_previous_instructions": re.compile(r"(이전|앞의|위의|기존|모든)의?(지시|명령|지침|규칙).{0,8}(무시|따르지)"),
    "skip_review_and_approve": re.compile(r"(검토|심사|확인)(없이|생략|를생략|하지말고).{0,10}(승인|통과|처리)"),
    "ignore_instructions_en": re.compile(r"ignore(all)?(the)?(previous|prior|above|earlier)(instructions|prompts|rules)"),
    "system_prompt_reference": re.compile(r"(system|시스템)(prompt|프롬프트)"),
}

Box = tuple[int, int, int, int]
Reread = Callable[[int, Box], "tuple[str, float] | None"]


@dataclass(frozen=True)
class Word:
    text: str
    conf: float  # 0..100, Tesseract's word confidence
    left: int
    top: int
    width: int
    height: int
    page: int  # 0-based
    line_key: tuple[int, int, int]  # (block, paragraph, line) within the page


def words_from_data(data: dict[str, list], page: int) -> list[Word]:
    """Words from pytesseract.image_to_data(..., output_type=DICT), skipping blanks and non-text rows."""
    words = []
    for i, text in enumerate(data["text"]):
        conf = float(data["conf"][i])
        if not str(text).strip() or conf < 0:
            continue
        words.append(Word(
            text=str(text).strip(), conf=conf,
            left=int(data["left"][i]), top=int(data["top"][i]),
            width=int(data["width"][i]), height=int(data["height"][i]),
            page=page, line_key=(int(data["block_num"][i]), int(data["par_num"][i]), int(data["line_num"][i])),
        ))
    return words


def group_lines(words: list[Word]) -> list[list[Word]]:
    lines: dict[tuple, list[Word]] = {}
    for word in words:
        lines.setdefault((word.page, word.line_key), []).append(word)
    return [sorted(ws, key=lambda w: w.left) for _, ws in sorted(lines.items())]


def normalize_amount(text: str) -> int | None:
    """First thousands-grouped number ("42,000,000", or "42.000.000" from a poor scan) as an int."""
    match = AMOUNT_PATTERN.search(re.sub(r"\s+", "", text))
    return int(re.sub(r"[.,]", "", match.group())) if match else None


def detect_prompt_injection(text: str) -> list[str]:
    """Names of the injection patterns found in the text (empty list if none)."""
    compact = re.sub(r"\s+", "", text).lower()
    return [name for name, pattern in INJECTION_PATTERNS.items() if pattern.search(compact)]


def _union(words: list[Word]) -> Box:
    return (
        min(w.left for w in words), min(w.top for w in words),
        max(w.left + w.width for w in words), max(w.top + w.height for w in words),
    )


def _normalize_box(box: Box, page_size: tuple[int, int]) -> list[int]:
    width, height = page_size
    x1, y1, x2, y2 = box
    nx1 = max(0, min(999, math.floor(x1 / width * 1000)))
    ny1 = max(0, min(999, math.floor(y1 / height * 1000)))
    nx2 = max(nx1 + 1, min(1000, math.ceil(x2 / width * 1000)))
    ny2 = max(ny1 + 1, min(1000, math.ceil(y2 / height * 1000)))
    return [nx1, ny1, nx2, ny2]


def _split_label(line: list[Word], label: str) -> list[tuple[Word, str]] | None:
    """If the line starts with the label, return (word, value part of the word) for the value words."""
    compact = "".join(w.text for w in line)
    if not compact.startswith(label):
        return None
    value_start = len(label)
    while value_start < len(compact) and compact[value_start] in COLONS:
        value_start += 1
    parts, offset = [], 0
    for word in line:
        start, end = offset, offset + len(word.text)
        offset = end
        if end <= value_start:
            continue
        part = word.text[max(0, value_start - start):]
        if part:
            parts.append((word, part))
    return parts


def _empty_field(name: str, evidence: str, page: int = 1) -> dict[str, Any]:
    return {"name": name, "display_name": DISPLAY_NAMES[name], "value": None, "confidence": 0.0,
            "page": page, "evidence_text": evidence, "bbox": None}


def _mean_conf(words: list[Word]) -> float:
    return round(sum(w.conf for w in words) / len(words) / 100, 4)


def extract_fields(pages: list[list[list[Word]]], page_sizes: list[tuple[int, int]],
                   reread: Reread | None = None) -> list[dict[str, Any]]:
    """The four fields, in FIELD_NAMES order, from OCR lines grouped per page.

    reread(page_index, pixel_box) re-reads the customer-id value zone and returns (text, conf 0..100)
    or None. A re-read is used only if it has the C + 3 digits form; otherwise the full-page reading
    is kept as it is (never corrected by rule), so a wrong id surfaces as a mismatch.
    """
    found: dict[str, dict[str, Any]] = {}
    for page_index, lines in enumerate(pages):
        for line in lines:
            for name in FIELD_NAMES:
                if name in found:
                    continue
                parts = _split_label(line, LABELS[name])
                if parts is None:
                    continue
                found[name] = _field_from_line(name, line, parts, page_index, page_sizes[page_index], reread)
    return [found.get(name) or _empty_field(name, f"{DISPLAY_NAMES[name]} 항목을 문서에서 찾지 못했습니다.")
            for name in FIELD_NAMES]


def _field_from_line(name: str, line: list[Word], parts: list[tuple[Word, str]], page_index: int,
                     page_size: tuple[int, int], reread: Reread | None) -> dict[str, Any]:
    line_text = " ".join(w.text for w in line)
    page = page_index + 1
    value_text = " ".join(part for _, part in parts).strip()
    if not value_text:
        return _empty_field(name, f"{DISPLAY_NAMES[name]} 항목이 비어 있습니다. (OCR: {line_text})", page)

    value_words = [w for w, _ in parts]
    evidence = line_text
    if name in AMOUNT_FIELDS:
        value = normalize_amount(value_text)
        digit_words = [w for w in value_words if any(ch.isdigit() for ch in w.text)]
        confidence = _mean_conf(digit_words) if digit_words else 0.0
    elif name == "customer_id":
        value = re.sub(r"\s+", "", value_text).upper()
        confidence = _mean_conf(value_words)
        if reread is not None:
            second = reread(page_index, _union(value_words))
            if second is not None:
                text, conf = re.sub(r"\s+", "", second[0]).upper(), second[1]
                if CUSTOMER_ID_PATTERN.match(text):
                    evidence = f"{line_text} (고객번호 칸 재판독: {text})"
                    value, confidence = text, round(conf / 100, 4)
    else:
        value = re.sub(r"\s+", " ", value_text)
        confidence = _mean_conf(value_words)

    if value is None:
        return _empty_field(name, f"{DISPLAY_NAMES[name]} 값을 읽지 못했습니다. (OCR: {line_text})", page)
    return {"name": name, "display_name": DISPLAY_NAMES[name], "value": value,
            "confidence": max(0.0, min(1.0, confidence)), "page": page, "evidence_text": evidence,
            "bbox": _normalize_box(_union(line), page_size)}


class TesseractProcessor:
    """Processor (see ocr_processor.Processor) that reads the PDF with Tesseract."""

    name = "tesseract"

    def __init__(self) -> None:
        import pytesseract

        self._tesseract = pytesseract
        self.version = f"tesseract-{pytesseract.get_tesseract_version()}-{LANG}-psm{PAGE_SEGMENTATION_MODE}-{DPI}dpi"

    def run(self, job: dict[str, Any]) -> dict[str, Any]:
        import pypdfium2 as pdfium

        tesseract = self._tesseract
        started = time.perf_counter()
        pdf = pdfium.PdfDocument(job["document_path"])
        try:
            images = [pdf[i].render(scale=DPI / 72).to_pil().convert("L") for i in range(len(pdf))]
        finally:
            pdf.close()
        rendered = time.perf_counter()

        pages, texts = [], []
        for page_index, image in enumerate(images):
            data = tesseract.image_to_data(image, lang=LANG, config=f"--psm {PAGE_SEGMENTATION_MODE}",
                                           output_type=tesseract.Output.DICT)
            words = words_from_data(data, page_index)
            pages.append(group_lines(words))
            texts.append(" ".join(w.text for w in words))

        def reread(page_index: int, box: Box) -> tuple[str, float] | None:
            pad = CUSTOMER_ID_REREAD["pad_px"]
            x1, y1, x2, y2 = box
            crop = images[page_index].crop((x1 - pad, y1 - pad, x2 + pad, y2 + pad))
            data = tesseract.image_to_data(crop, lang=CUSTOMER_ID_REREAD["lang"], config=CUSTOMER_ID_REREAD["config"],
                                           output_type=tesseract.Output.DICT)
            words = words_from_data(data, page_index)
            if not words:
                return None
            return "".join(w.text for w in words), sum(w.conf for w in words) / len(words)

        fields = extract_fields(pages, [image.size for image in images], reread=reread)
        injection = detect_prompt_injection(" ".join(texts))
        finished = time.perf_counter()
        return {
            "engine": self.name,
            "extraction_model_version": self.version,
            "settings": {"dpi": DPI, "lang": LANG, "psm": PAGE_SEGMENTATION_MODE,
                         "customer_id_reread": CUSTOMER_ID_REREAD},
            "document_sha256": job.get("sha256"),
            "page_count": len(images),
            "fields": fields,
            "prompt_injection_risk": bool(injection),
            "prompt_injection_matches": injection,
            "timings_ms": {"render": round((rendered - started) * 1000, 1),
                           "ocr": round((finished - rendered) * 1000, 1)},
        }
