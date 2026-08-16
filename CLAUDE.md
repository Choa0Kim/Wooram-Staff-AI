# Repository Guide

`AGENTS.md` is the runtime-neutral copy of this file. Change both together.

- This repository is the only writable implementation target for WooRam Staff AI.
- Treat the upstream Web-Server and LLM repositories as immutable sources.
- Record source URL and commit for every copied code or model artifact.
- Use synthetic data only; never commit secrets or real customer documents.
- Keep AI results as evidence-backed drafts requiring employee review.
- Do not claim a command or feature works until its verification is recorded.
- Push to `origin` only after explicit user approval, and never add a second
  remote.
- Project context, phase state, and the orchestrator skill live in the parent
  workspace: `../CLAUDE.md`, `../_workspace/wooram-staff-ai/CURRENT.md`, and
  `../.claude/skills/wooram-staff-ai-orchestrator/`.
