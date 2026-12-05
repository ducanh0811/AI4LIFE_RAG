# Remove reorder review — 2026-12-05

Reviewed using `mattpocock-skills:code-review` with fresh parallel Standards and
Spec reviewers. Fixed point: `106c0ad9b8681aa3ff08e7f4866b8c91f554aeaf`.
Scope: `git diff --merge-base 106c0ad` plus `docs/remove-reorder-spec.md`.

## Standards

No actionable findings. The changes preserve the documented separation of
composition, configuration and service logic. Test doubles remain under `tests/`
and need no model servers or private credentials. No actionable baseline smells.

## Spec

No findings. Reorder implementation, configuration, runtime stage and frontend
labels are removed. Sorting, duplicate hits, HTTP contracts and the agentic
placeholder are preserved. Remaining baseline progress notes are historical.

Standards: **0 findings**; Spec: **0 findings**. No blocking issue on either axis.

## Verification

- New regression test failed before removal: received `a, c, b` instead of
  `a, b, c`. It passes after removal and verifies the retrieval trace stages.
- Focused Python suite: **47 passed**. Four obsolete reorder unit tests were
  removed and one pipeline regression test was added (previous focused count 50).
- Frontend: **4 passed**; JavaScript syntax check passed.
- Changed Python files: Ruff lint and format passed. `git diff --check` passed.
- Full suite: **203 passed, 7 failed, 2 collection errors, 1 skipped**.
  The same ingestion failures/errors remain as before this change; see
  [baseline validation](agentic-rag-validation.md) for their names.
- Dotenv reads were disabled for tests; `.env` was not inspected or modified.
