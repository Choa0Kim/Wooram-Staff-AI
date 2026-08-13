# Architecture

## Boundary

WooRam Staff AI is an isolated employee-workbench repository. It consumes only
explicitly copied, provenance-recorded contracts or artifacts from the original
projects; it never writes to the upstream repositories.

```text
staff browser
    |
    v
Spring Boot web ---- MySQL (workflow and audit state)
    |
    v
FastAPI ai -------- Qdrant (approved evidence chunks)
    |  |  |
    |  |  +-------- Ollama (draft generation)
    |  +----------- replaceable document provider (VLM/OCR)
    +-------------- XGBoost + predicted-class TreeSHAP
```

The web service owns staff sessions, customer access checks, workflow state and
human approval. The AI service owns deterministic AI contracts. AI tools are
read-only and may return only a `draft`; they cannot approve a case or change a
credit grade.

## Upstream provenance

| Source | Commit | Use |
| --- | --- | --- |
| `Fisa5th-AI-Final-Wooram/Web-Server` | `ad7d90f521cb7c53b03ced34c7625e22dbdbf70f` | Spring/Thymeleaf conventions and structured report contract |
| `Fisa5th-AI-Final-Wooram/LLM` | `3c658ba236b83aa52c430b7762ab95dfc2c57499` | Model and AI-service contract reference; contents not copied yet |

Any future copied artifact must add its relative path, upstream path, commit and
hash to this table or a dedicated manifest before use.
