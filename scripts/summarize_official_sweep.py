"""Summarize official retrieval weight-sweep TSV files."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = REPO_ROOT.parent
DEFAULT_WORKSPACE = WORKSPACE_ROOT / "_workspace" / "wooram-staff-ai"
DEFAULT_OUT = DEFAULT_WORKSPACE / "06_official-bm25-weight-sweep.tsv"


def score(rows: list[dict[str, str]], method: str) -> dict[str, str]:
    question_ids = sorted(
        {row["question_id"] for row in rows if row["expected_answerability"] == "answerable"}
    )
    top1 = top3 = top5 = 0
    top1_failures: list[str] = []
    for question_id in question_ids:
        hits = [
            row
            for row in rows
            if row["question_id"] == question_id and row["method"] == method
        ]
        hits.sort(key=lambda row: int(row["rank"]))
        hit1 = bool(hits[:1] and hits[0]["evidence_hit"] == "true")
        hit3 = any(row["evidence_hit"] == "true" for row in hits[:3])
        hit5 = any(row["evidence_hit"] == "true" for row in hits[:5])
        top1 += hit1
        top3 += hit3
        top5 += hit5
        if method == "hybrid" and not hit1:
            top1_failures.append(question_id)
    total = len(question_ids)
    return {
        "top1": f"{top1}/{total}",
        "top3": f"{top3}/{total}",
        "top5": f"{top5}/{total}",
        "hybrid_top1_failures": ",".join(top1_failures) if method == "hybrid" else "",
    }


def summarize(workspace: Path, weights: list[str]) -> list[dict[str, str]]:
    output_rows: list[dict[str, str]] = []
    for weight in weights:
        path = workspace / f"06_official-topk-bm25w-{weight}.tsv"
        with path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle, delimiter="\t"))
        for method in ("dense", "bm25", "hybrid"):
            row = {
                "bm25_weight": weight,
                "method": method,
                **score(rows, method),
            }
            output_rows.append(row)
    return output_rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, default=DEFAULT_WORKSPACE)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument(
        "--weights",
        nargs="+",
        default=["1.25", "1", "0.75", "0.5", "0.25", "0"],
    )
    args = parser.parse_args()

    rows = summarize(args.workspace, args.weights)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "bm25_weight",
                "method",
                "top1",
                "top3",
                "top5",
                "hybrid_top1_failures",
            ],
            delimiter="\t",
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"wrote {args.out}")
    for row in rows:
        if row["method"] == "hybrid":
            print(row)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
