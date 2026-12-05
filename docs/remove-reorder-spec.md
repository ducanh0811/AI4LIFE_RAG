# Remove document reorder

User request, 2026-12-05: push the current work to main, remove reorder, then
review with mattpocock-skills:code-review and push to main again.

First push: `106c0ad`. Review the follow-up against this fixed point.

Required behavior:

- Remove the document reorder stage, implementation and configuration from the
  active retrieval path. Keep the existing absence of reranking.
- Preserve descending search/RRF scores through top-k selection and chat context;
  retain the existing deterministic ID tie-break and duplicate-hit behavior.
- Remove obsolete frontend stage labels and update current workflow documentation.
- Preserve existing chat/retrieval HTTP contracts and the agentic RAG placeholder.
- Do not inspect or modify `.env`. Keep tests independent of private credentials.

Verify search ordering with at least three results, run relevant tests and report
existing full-suite failures separately. Review Standards and Spec independently
before the second commit/push. No force push or unrelated ingestion changes.
