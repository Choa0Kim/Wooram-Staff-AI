"""Resilience experiment helper (stage 3-A hardening, D-035), run inside the ai container.

  python - upload <normal> <poison> <marker>  -> uploads poison PDFs first (title contains the
                                                 marker), then normal ones; prints their job ids
  python - status <normal_ids> <poison_ids>   -> comma-separated ids ("-" for none); prints counts
                                                 by status, poison job details and queue counts

From wooram-staff-ai/:
  Get-Content -Raw scripts\\ocr_resilience_check.py | docker-compose -f docker-compose.yml \\
    -f docker-compose.gpu.yml exec -T ai python - upload 5 1 POISON-DOC

The worker crashes on poison documents only when it runs with OCR_STUB_CRASH_MARKER set to the
same marker.
"""
import collections
import io
import json
import sys
import uuid

import httpx
from pypdf import PdfWriter

BASE = "http://localhost:8000"


def pdf(title: str) -> bytes:
    writer = PdfWriter()
    writer.add_blank_page(width=595, height=842)
    writer.add_metadata({"/Title": title})
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def upload(client: httpx.Client, title: str) -> str:
    response = client.post(f"{BASE}/v1/customers/C001/documents",
                           files={"file": ("doc.pdf", pdf(title), "application/pdf")})
    response.raise_for_status()
    return response.json()["job_id"]


with httpx.Client(timeout=30) as client:
    if sys.argv[1] == "upload":
        normal, poison, marker = int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
        poison_ids = [upload(client, f"{marker} {uuid.uuid4().hex}") for _ in range(poison)]
        normal_ids = [upload(client, f"normal {uuid.uuid4().hex}") for _ in range(normal)]
        print(json.dumps({"normal": ",".join(normal_ids) or "-", "poison": ",".join(poison_ids) or "-"}))
    else:
        groups = {"normal": sys.argv[2], "poison": sys.argv[3]}
        summary = {}
        for name, ids in groups.items():
            jobs = []
            for job_id in (i for i in ids.split(",") if i != "-"):
                response = client.get(f"{BASE}/v1/documents/jobs/{job_id}")
                # A job whose record vanished (e.g. Redis lost it) is "missing", not "failed".
                jobs.append(response.json() if response.status_code == 200 else {"status": "missing"})
            summary[name] = dict(collections.Counter(j["status"] for j in jobs))
            if name == "poison":
                summary["poison_jobs"] = [
                    {k: j.get(k) for k in ("status", "attempts", "recoveries", "last_error")} for j in jobs
                ]
        summary["queue"] = client.get(f"{BASE}/v1/documents/queue").json()
        print(json.dumps(summary, ensure_ascii=False))
