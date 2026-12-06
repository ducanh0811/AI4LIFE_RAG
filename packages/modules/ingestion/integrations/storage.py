"""Read normalized JSON from the API/worker shared local data directory."""

from __future__ import annotations

import asyncio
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
    def __init__(self, data_dir: Path) -> None:
        self.data_dir = Path(data_dir)

    @classmethod
    def from_settings(cls, settings: Settings) -> LocalNormalizedDocumentReader:
        return cls(settings.data_dir)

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
            if len(raw) > 10 * 1024 * 1024:
                raise ValueError("source exceeds 10 MiB")
            text = raw.decode("utf-8")
            if path.suffix.lower() in {".md", ".markdown"}:
                return NormalizedDocumentRequest(text=text)
            payload = json.loads(text)
            return NormalizedDocumentRequest.model_validate(payload)
        except (UnicodeDecodeError, ValueError) as exc:
            raise PermanentIngestionSourceError(
                f"source must be UTF-8 JSON satisfying the normalized-document contract: {source_uri}"
            ) from exc
