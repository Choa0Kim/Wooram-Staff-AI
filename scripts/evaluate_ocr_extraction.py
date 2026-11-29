"""Evaluate real OCR end to end on the synthetic loan applications (stage 3-B, D-036).

Runs inside the ai container (the ai port is not published) with the documents copied in:

    docker cp data/synthetic/loan-applications wooram-staff-ai-ai-1:/tmp/docs
    docker cp scripts/evaluate_ocr_extraction.py wooram-staff-ai-ai-1:/tmp/evaluate.py
    docker-compose -f docker-compose.yml -f docker-compose.gpu.yml exec -T ai \
      python /tmp/evaluate.py /tmp/docs /tmp/ocr-eval 5
    docker cp wooram-staff-ai-ai-1:/tmp/ocr-eval/. ../_workspace/wooram-staff-ai/

Phase A (accuracy): each document is uploaded for its customer, one at a time; after its job
finishes, the extraction API (GET /v1/customers/{id}/documents/latest/extraction) is compared
with ground_truth.json: field values, comparison statuses, box IoU, prompt-injection flag.

Phase B (load and timing): N copies of every document that differ only in PDF metadata (so the
content hash differs and the result cache does not hide work) are uploaded at once. Job
processing and wait times give p50/p95; every copy must read the same values as phase A.

Writes 05_ocr-eval.tsv (one row per document field) and 05_ocr-eval-report.json to the output
directory. Exit status 0 means the run completed, not that every field was read correctly.
"""
from __future__ import annotations

import csv
import io
import json
import sys
import time
import uuid
from pathlib import Path

import httpx
from pypdf import PdfReader, PdfWriter

BASE = "http://localhost:8000"
FIELDS = ("customer_id", "annual_income", "requested_amount", "loan_purpose")


def iou(a, b) -> float | None:
    if a is None or b is None:
        return None
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return round(inter / union, 3) if union else None


def pct(values, q):
    if not values:
        return None
    values = sorted(values)
    return values[min(len(values) - 1, round(q / 100 * (len(values) - 1)))]


def variant(pdf_bytes: bytes, label: str) -> bytes:
    writer = PdfWriter(clone_from=PdfReader(io.BytesIO(pdf_bytes)))
    writer.add_metadata({"/Title": f"ocr-eval {label} {uuid.uuid4().hex}"})
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def upload(client, customer_id: str, data: bytes) -> str:
    response = client.post(f"{BASE}/v1/customers/{customer_id}/documents",
                           files={"file": ("application.pdf", data, "application/pdf")})
    if response.status_code != 202:
        raise SystemExit(f"upload failed {response.status_code}: {response.text}")
    return response.json()["job_id"]


def wait_all(client, job_ids, timeout_s: float = 600) -> dict[str, dict]:
    final, deadline = {}, time.time() + timeout_s
    while len(final) < len(job_ids) and time.time() < deadline:
        for job_id in job_ids:
            if job_id not in final:
                job = client.get(f"{BASE}/v1/documents/jobs/{job_id}").json()
                if job["status"] in ("succeeded", "failed"):
                    final[job_id] = job
        time.sleep(0.2)
    if len(final) < len(job_ids):
        raise SystemExit(f"{len(job_ids) - len(final)} job(s) did not finish in {timeout_s}s")
    return final


def main() -> int:
    docs_dir, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
    copies = int(sys.argv[3]) if len(sys.argv) > 3 else 5
    out_dir.mkdir(parents=True, exist_ok=True)
    truth = json.loads((docs_dir / "ground_truth.json").read_text(encoding="utf-8"))
    rows, documents, phase_a_values, engine = [], [], {}, None

    with httpx.Client(timeout=60) as client:
        # Phase A: accuracy through the extraction API.
        for doc in truth["documents"]:
            data = (docs_dir / doc["file"]).read_bytes()
            job_id = upload(client, doc["customer_id"], data)
            job = wait_all(client, [job_id])[job_id]
            body = client.get(f"{BASE}/v1/customers/{doc['customer_id']}/documents/latest/extraction").json()
            engine = body.get("extraction_model_version") or engine
            fields = {f["name"]: f for f in body.get("fields", [])}
            statuses = {c["field_name"]: c["status"] for c in body.get("comparisons", [])}
            phase_a_values[doc["file"]] = {name: fields.get(name, {}).get("value") for name in FIELDS}
            for name in FIELDS:
                want, got = doc["fields"][name], fields.get(name, {})
                rows.append({
                    "file": doc["file"], "scenario": doc["scenario"], "field_name": name,
                    "expected_value": "" if want["value"] is None else want["value"],
                    "ocr_value": "" if got.get("value") is None else got.get("value"),
                    "value_correct": got.get("value") == want["value"],
                    "expected_status": doc["expected_statuses"][name], "actual_status": statuses.get(name, ""),
                    "status_correct": statuses.get(name) == doc["expected_statuses"][name],
                    "confidence": got.get("confidence", ""),
                    "bbox_iou": "" if iou(got.get("bbox"), want["line_bbox"]) is None else iou(got.get("bbox"), want["line_bbox"]),
                    "bbox_presence_correct": (got.get("bbox") is None) == (want["line_bbox"] is None),
                    "evidence_text": got.get("evidence_text", body.get("error_code", "")),
                })
            documents.append({
                "file": doc["file"], "scenario": doc["scenario"], "job_status": job["status"],
                "extraction_status": body["status"], "error_code": body.get("error_code"),
                "processing_ms": job.get("processing_ms"),
                "prompt_injection_expected": doc["prompt_injection_expected"],
                "prompt_injection_risk": body.get("prompt_injection_risk"),
                "security_flags": body.get("security_flags", []),
            })

        # Phase B: load and timing with distinct copies.
        uploads = []
        started = time.time()
        for doc in truth["documents"]:
            data = (docs_dir / doc["file"]).read_bytes()
            for i in range(copies):
                uploads.append((doc["file"], upload(client, doc["customer_id"], variant(data, f"{doc['file']}-{i}"))))
        final = wait_all(client, [job_id for _, job_id in uploads])
        makespan_s = time.time() - started
        queue_after = client.get(f"{BASE}/v1/documents/queue").json()

    processing = [final[j]["processing_ms"] for _, j in uploads if final[j].get("processing_ms") is not None]
    waits = [final[j]["wait_ms"] for _, j in uploads if final[j].get("wait_ms") is not None]
    consistent = all(
        {f["name"]: f["value"] for f in (final[j].get("result") or {}).get("fields", [])} == phase_a_values[file]
        for file, j in uploads
    )

    def accuracy(selected):
        return {
            "fields": len(selected),
            "values_correct": sum(r["value_correct"] for r in selected),
            "statuses_correct": sum(r["status_correct"] for r in selected),
            "bbox_presence_correct": sum(r["bbox_presence_correct"] for r in selected),
            "bbox_iou_mean": round(sum(r["bbox_iou"] for r in selected if r["bbox_iou"] != "")
                                   / max(1, sum(1 for r in selected if r["bbox_iou"] != "")), 3),
            "bbox_iou_min": min((r["bbox_iou"] for r in selected if r["bbox_iou"] != ""), default=None),
        }

    clean = [r for r in rows if r["scenario"] != "low_confidence"]
    report = {
        "engine": engine,
        "documents": documents,
        "accuracy_clean_documents": accuracy(clean),
        "accuracy_low_quality": accuracy([r for r in rows if r["scenario"] == "low_confidence"]),
        "accuracy_all": accuracy(rows),
        "prompt_injection_correct": sum(d["prompt_injection_risk"] == d["prompt_injection_expected"] for d in documents),
        "phase_b": {
            "copies_per_document": copies, "jobs": len(uploads),
            "succeeded": sum(final[j]["status"] == "succeeded" for _, j in uploads),
            "values_same_as_phase_a": consistent,
            "processing_ms_p50": pct(processing, 50), "processing_ms_p95": pct(processing, 95),
            "processing_ms_max": max(processing) if processing else None,
            "wait_ms_p50": pct(waits, 50), "wait_ms_p95": pct(waits, 95), "wait_ms_max": max(waits) if waits else None,
            "makespan_s": round(makespan_s, 2), "throughput_jobs_per_s": round(len(uploads) / makespan_s, 2),
            "queue_after": queue_after,
        },
    }
    with (out_dir / "05_ocr-eval.tsv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (out_dir / "05_ocr-eval-report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("engine", "accuracy_clean_documents", "accuracy_low_quality",
                                             "prompt_injection_correct", "phase_b")}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
