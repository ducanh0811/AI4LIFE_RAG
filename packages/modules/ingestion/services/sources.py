"""Discover and preview existing Markdown without processing documents."""

from pathlib import Path
from urllib.parse import quote

from packages.modules.ingestion.core.errors import NotFoundError, ValidationError
from packages.modules.ingestion.integrations.storage import (
    LocalNormalizedDocumentReader,
    PermanentIngestionSourceError,
    resolve_source_path,
)


class MarkdownSources:
    def __init__(self, root: Path):
        self.root = root.resolve()

    def list(self):
        sources = []
        for path in sorted(self.root.rglob("*")):
            if not path.is_file() or not (path.suffix.lower() in {".md", ".markdown"}
                                          or path.name.lower().endswith(".chunks.json")):
                continue
            if not path.resolve().is_relative_to(self.root):
                continue
            relative = path.relative_to(self.root).as_posix()
            sources.append(
                {
                    "name": relative,
                    "size_bytes": path.stat().st_size,
                    "source_uri": "local://" + quote(relative, safe="/"),
                }
            )
        return {"sources": sources}

    async def preview(self, source_uri: str):
        try:
            path = resolve_source_path(source_uri, self.root)
            if path.suffix.lower() not in {".md", ".markdown"} and not path.name.lower().endswith(".chunks.json"):
                raise ValidationError("Select Markdown or a prepared .chunks.json file")
            if not path.is_file():
                raise NotFoundError("Source file not found")
            if path.stat().st_size > 10 * 1024 * 1024:
                raise ValidationError("Source exceeds 10 MiB", status_code=413)
            document = await LocalNormalizedDocumentReader(self.root).read(source_uri)
        except PermanentIngestionSourceError as exc:
            raise ValidationError(str(exc)) from exc
        return {
            "source_uri": source_uri,
            "name": path.relative_to(self.root).as_posix(),
            "text": document.text,
            "format": document.format or "markdown",
            **({"chunk_count": len(document.prepared_chunks),
                "original_source_uri": document.original_source_uri,
                "chunks_preview": [chunk.model_dump(include={"text", "title", "summary", "keywords"})
                                   for chunk in document.prepared_chunks[:3]],
                "preparation": document.preparation} if document.prepared_chunks else {}),
        }
