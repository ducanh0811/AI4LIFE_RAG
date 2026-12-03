"""Read normalized JSON from the API/worker shared local data directory."""

from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path

from packages.modules.ingestion.api.schemas import NormalizedDocumentRequest
from packages.modules.ingestion.core.config import Settings
from packages.modules.ingestion.domain.sources import parse_local_uri


class IngestionSourceError(Exception):
    """Base error while resolving a normalized document reference."""


class PermanentIngestionSourceError(IngestionSourceError):
    """Retrying cannot repair a missing, invalid or inaccessible source."""


class RetryableIngestionSourceError(IngestionSourceError):
    """Temporary filesystem failure which can be retried."""


def resolve_source_path(source_uri: str, data_dir: Path) -> Path:
    try:
        root = Path(data_dir).resolve()
        path = (root / parse_local_uri(source_uri)).resolve()
        if not path.is_relative_to(root):
            raise ValueError("source path escapes DATA_DIR")
        return path
    except (ValueError, RuntimeError, OSError) as exc:
        raise PermanentIngestionSourceError("invalid local source path") from exc


class LocalNormalizedDocumentReader:
    def __init__(self, data_dir: Path, *, tenant_id: str = "default") -> None:
        self.data_dir = Path(data_dir)
        self.tenant_id = tenant_id

    @classmethod
    def from_settings(
        cls, settings: Settings, *, tenant_id: str = "default"
    ) -> LocalNormalizedDocumentReader:
        return cls(settings.data_dir, tenant_id=tenant_id)

    async def read(self, source_uri: str) -> NormalizedDocumentRequest:
        path = resolve_source_path(source_uri, self.data_dir)
        try:
            raw = await asyncio.to_thread(path.read_bytes)
        except FileNotFoundError as exc:
            raise PermanentIngestionSourceError(
                f"source file does not exist: {source_uri}"
            ) from exc
        except (PermissionError, IsADirectoryError) as exc:
            raise PermanentIngestionSourceError(
                f"source file is not readable: {source_uri}"
            ) from exc
        except OSError as exc:
            raise RetryableIngestionSourceError(f"source read failed: {source_uri}") from exc
        try:
            payload = json.loads(raw.decode("utf-8"))
            if isinstance(payload, dict) and set(payload) == {"text"}:
                payload = self._text_document(payload["text"], source_uri)
            return NormalizedDocumentRequest.model_validate(payload)
        except (UnicodeDecodeError, ValueError) as exc:
            raise PermanentIngestionSourceError(
                f"source must be UTF-8 JSON satisfying the normalized-document contract: {source_uri}"
            ) from exc

    def _text_document(self, text: object, source_uri: str) -> dict:
        """Adapt minimal input to the indexing contract without storing an envelope.

        Identity is stable across worker retries. Source files must remain immutable
        while queued/processing; each seed invocation creates a fresh URI.
        """
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text must be a nonblank string")
        identity = hashlib.sha256(source_uri.encode("utf-8")).hexdigest()
        content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
        return {
            "schema_version": "1.0",
            "ingestion_job_id": "source-" + identity,
            "tenant_id": self.tenant_id,
            "document_id": "text-" + identity,
            "source": {"connector": "manual-text", "original_uri": source_uri},
            "content": {"text": text},
            "normalized": {
                "text": text,
                "content_hash": content_hash,
                "normalization_version": "text-v1",
            },
        }
