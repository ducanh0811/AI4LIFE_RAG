# Agentic placeholder / Harrier validation — 2026-12-05

Follow-up: document reorder was also removed after initial commit `106c0ad`.
Current focused suite: **47 passed** (four obsolete reorder tests removed, one
regression test added). Current full suite: **203 passed, 7 failed, 2 collection
errors, 1 skipped**, with the same ingestion failures listed below. Independent
Standards/Spec review: **0 findings on each axis**. See
[the follow-up review](remove-reorder-review.md). The results below describe the
initial placeholder/Harrier change before this follow-up.

Scope: agentic orchestration is a placeholder only. `/v1/chat/agentic` returns 501;
existing `/v1/chat` remains single-pass. Reranking was removed. Harrier defaults,
query instruction, tokenizer selection and 1024-dimensional response validation
were configured. No model weights or live server were installed or started.
The user's `.env` was not modified. The credential helper was tested only against
synthetic temporary files, not the user's keys.

## Verification

- Focused Python suite: **50 passed** (chat, retrieval, credential helper/provider
  adapters, frontend API, telemetry and ingestion configuration).
- Frontend: **4 passed** using `node --test tests/frontend.test.mjs`.
- JavaScript syntax: `node --check frontend/assets/app.mjs` passed.
- Changed Python files: Ruff lint and format checks passed (21 files).
- `git diff --check`: passed.
- Full Python run with collection continuation: **206 passed, 7 failed, 1 skipped,
  2 collection errors**. This is not a green full suite.

Dotenv loading was disabled for Python verification using:

```python
from pydantic_settings.sources import DotEnvSettingsSource
DotEnvSettingsSource._read_env_files = lambda self: {}
import pytest
raise SystemExit(pytest.main(["-q", "--tb=no", "--continue-on-collection-errors"]))
```

Remaining failures in unchanged ingestion tests:

- `test_celery_task_helpers.py::test_a_failure_before_any_document_resolved_needs_no_compensation`
- `test_celery_task_helpers.py::test_compensation_without_adapters_is_recorded_as_failed`
- `test_celery_task_helpers.py::test_terminal_failure_removes_only_the_current_jobs_writes`
- `test_celery_task_helpers.py::test_failure_after_both_indexes_are_checkpointed_preserves_indexed_document`
- `test_celery_task_helpers.py::test_completed_operation_tombstone_cannot_be_compensated_or_marked_failed`
- `test_neo4j.py::test_replacement_clears_only_the_document_graph_before_writing_topology`
- `test_seed.py::test_seed_writes_a_file_the_worker_can_read_and_submits_its_uri`

Collection errors already present on the initial full-suite attempt:

- `tests/ingestion/test_documents_api.py`: imports a removed batch dispatcher.
- `tests/ingestion/test_job_processor.py`: fixtures use the removed normalized
  document schema instead of the current `text` input.

Full-repository Ruff also reports existing unused imports in
`test_bundle_builder.py`, `test_graph_projection_builder.py`, `test_storage.py`,
and import ordering in `test_schemas.py`. Those unrelated files were not changed.

## Runtime still requires configuration

Existing `.env` settings override defaults. Both `EMBEDDING_MODEL` and
`TOKENIZER_MODEL` must select `microsoft/harrier-oss-v1-0.6b`, with an external
server at `EMBEDDING_URL` that actually serves it. Rebuild the tokenizer cache
and reindex after switching models; use a new collection when the old dense
dimension differs. No live inference, credentials, Docker build, or reindexing
was verified in this change.
