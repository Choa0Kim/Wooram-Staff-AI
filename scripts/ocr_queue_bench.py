"""OCR queue benchmark (stage 3-A, D-034): upload N distinct PDFs fast, then follow every job.

Runs inside the ai container because the ai port is not published. From wooram-staff-ai/:

    Get-Content -Raw scripts\\ocr_queue_bench.py | docker-compose -f docker-compose.yml \\
      -f docker-compose.gpu.yml exec -T ai python - 20 e1a-1worker 120

Arguments: N uploads, a label, optional timeout seconds. Experiment knobs are shell
environment variables read by docker-compose.yml (OCR_WORKER_COUNT, OCR_QUEUE_MAX,
OCR_STUB_DELAY_MS, OCR_STUB_FAIL_RATE, OCR_STUB_SEED) plus `--scale ocr-worker=N`.
Each PDF gets a unique title so the result cache (idempotency) does not hide work.
Prints one JSON summary line: accepted/429 counts, wait and processing times,
makespan, throughput, retries and the final queue counts.
"""
import io
import json
import statistics
import sys
import time
import uuid

import httpx
from pypdf import PdfWriter

BASE = "http://localhost:8000"
N = int(sys.argv[1])
LABEL = sys.argv[2]
TIMEOUT_S = float(sys.argv[3]) if len(sys.argv) > 3 else 300


def pdf(i: int) -> bytes:
    writer = PdfWriter()
    writer.add_blank_page(width=595, height=842)
    writer.add_metadata({"/Title": f"bench-{LABEL}-{i}-{uuid.uuid4().hex}"})  # distinct content per upload
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def pct(values, q):
    if not values:
        return None
    values = sorted(values)
    return values[min(len(values) - 1, round(q / 100 * (len(values) - 1)))]


with httpx.Client(timeout=30) as client:
    accepted, rejected, retry_after, upload_ms = [], 0, [], []
    for i in range(N):
        started = time.perf_counter()
        response = client.post(f"{BASE}/v1/customers/C001/documents",
                               files={"file": (f"b{i}.pdf", pdf(i), "application/pdf")})
        upload_ms.append((time.perf_counter() - started) * 1000)
        if response.status_code == 202:
            accepted.append(response.json()["job_id"])
        elif response.status_code == 429:
            rejected += 1
            retry_after.append(int(response.headers.get("Retry-After", "0")))
        else:
            raise SystemExit(f"unexpected upload status {response.status_code}: {response.text}")

    deadline = time.time() + TIMEOUT_S
    final = {}
    while time.time() < deadline and len(final) < len(accepted):
        for job_id in accepted:
            if job_id in final:
                continue
            job = client.get(f"{BASE}/v1/documents/jobs/{job_id}").json()
            if job["status"] in ("succeeded", "failed"):
                final[job_id] = job
        time.sleep(0.5)
    queue = client.get(f"{BASE}/v1/documents/queue").json()

done = list(final.values())
waits = [j["wait_ms"] for j in done if j["wait_ms"] is not None]
processing = [j["processing_ms"] for j in done if j["processing_ms"] is not None]
makespan_ms = (max(j["finished_at"] for j in done) - min(j["created_at"] for j in done)) if done else None
print(json.dumps({
    "label": LABEL,
    "uploads": N,
    "accepted": len(accepted),
    "rejected_429": rejected,
    "retry_after_s": sorted(set(retry_after)),
    "upload_ms_p50": round(statistics.median(upload_ms), 1),
    "finished": len(done),
    "unfinished": len(accepted) - len(done),
    "succeeded": sum(j["status"] == "succeeded" for j in done),
    "failed": sum(j["status"] == "failed" for j in done),
    "total_failed_attempts": sum(j["attempts"] for j in done),
    "jobs_retried": sum(j["attempts"] > 0 for j in done),
    "wait_ms_p50": pct(waits, 50),
    "wait_ms_p95": pct(waits, 95),
    "wait_ms_max": max(waits) if waits else None,
    "processing_ms_p50": pct(processing, 50),
    "makespan_ms": makespan_ms,
    "throughput_per_s": round(len(done) / (makespan_ms / 1000), 2) if makespan_ms else None,
    "queue_after": queue,
}, ensure_ascii=False))
