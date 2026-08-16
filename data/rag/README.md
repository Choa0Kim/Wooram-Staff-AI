# RAG corpus

Approved policy and guidance documents for Evidence RAG. Customer-uploaded
documents never live here (D-016); they stay case-scoped.

Corpus target from `rag-chunking-spec.md`: 6–7 documents, 60–100 pages, roughly
200–400 structure-aware chunks. Current state: 7 documents, 67 pages. Chunking
does not exist yet, so no chunk count is claimed.

## What is committed and what is not

| Path | Committed | Why |
| --- | --- | --- |
| `sources.yaml` | yes | URLs, versions, hashes, licence notes |
| `synthetic/*.md` and `synthetic/*.pdf` | yes | authored here |
| `official/*.pdf` | **no** | third-party files, redistribution licence unclear |

`official/` is gitignored. Those documents are public and free to download from
the publisher, but their licence condition on korea.kr reads
`'텍스트'에 한하여` — text only — so republishing the attachments from this
repository is not clearly permitted. This repository therefore stores their
coordinates, not their bytes.

Nothing derived from the official documents is committed either. Chunk text and
citations live in `_workspace/` (a local-only repository) and in the Qdrant
Docker volume, never here.

## Rebuilding the corpus

```powershell
.\ai\.venv\Scripts\python.exe -m pip install -r scripts\requirements-corpus.txt
.\ai\.venv\Scripts\python.exe scripts\fetch_corpus.py
.\ai\.venv\Scripts\python.exe scripts\build_corpus_manifest.py
.\ai\.venv\Scripts\python.exe scripts\verify_corpus.py
```

- `fetch_corpus.py` downloads the official PDFs and checks each sha256. A
  mismatch is a hard failure: if a publisher swaps a file at the same URL,
  indexing it silently would make the manifest describe content the corpus no
  longer holds.
- `build_corpus_manifest.py` renders the synthetic markdown to PDF and writes
  `_workspace/wooram-staff-ai/06_rag-corpus-manifest.json`. Page counts and
  hashes are read from the files, never hand-entered. Output is deterministic —
  re-running produces byte-identical PDFs and manifest.
- `verify_corpus.py` recomputes everything independently and checks that each
  synthetic guide still contains its articles, table and per-page stamp.

## Synthetic guides

`synthetic-001` 고객 신용심사 검토 가이드 and `synthetic-002` 고객 제출서류 검증
가이드 are fictional. Every rendered page is stamped
`합성 예시 문서 — 실제 사내 규정 아님`, because the spec forbids ever displaying a
synthetic guide as a real policy. They deliberately contain 조/항 structure,
단서 exception clauses, an FAQ section and a simple table so structure-aware
chunking has real boundaries to find.
