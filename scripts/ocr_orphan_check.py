"""Orphan-recovery check helper (stage 3-A experiment 4), run inside the ai container.

  python - upload          -> uploads one distinct PDF, prints the job id
  python - status <job_id> -> prints the job record and queue counts

Experiment: start the worker with OCR_STUB_DELAY_MS=15000 and OCR_VISIBILITY_TIMEOUT_MS=5000,
upload one job, `docker kill` the worker while the job is running, start a new worker,
and poll `status` until the job succeeds; the worker log shows "recovered 1 orphaned job(s)".
"""
import io
import json
import sys
import uuid

import httpx
from pypdf import PdfWriter

BASE = "http://localhost:8000"
with httpx.Client(timeout=30) as client:
    if sys.argv[1] == "upload":
        writer = PdfWriter()
        writer.add_blank_page(width=595, height=842)
        writer.add_metadata({"/Title": f"orphan-{uuid.uuid4().hex}"})
        buffer = io.BytesIO()
        writer.write(buffer)
        response = client.post(f"{BASE}/v1/customers/C001/documents",
                               files={"file": ("orphan.pdf", buffer.getvalue(), "application/pdf")})
        print(response.json()["job_id"])
    else:
        job = client.get(f"{BASE}/v1/documents/jobs/{sys.argv[2]}").json()
        queue = client.get(f"{BASE}/v1/documents/queue").json()
        print(json.dumps({k: job.get(k) for k in ("status", "attempts", "created_at", "started_at", "finished_at",
                                                    "wait_ms", "processing_ms")}
                         | {"queue_processing": queue["processing"], "queue_queued": queue["queued"]}))
