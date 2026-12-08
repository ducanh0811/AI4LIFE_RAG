"""Source addresses shared by sentence sectioning, enrichment and evaluation."""

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class ProtectedPiece:
    text: str
    start_offset: int
    end_offset: int
    provenance: dict[str, Any]


@dataclass(frozen=True, slots=True)
class SourceUnit:
    unit_id: int
    kind: str
    text: str
    start_offset: int
    end_offset: int
    sentence_id: int | None
    paragraph_id: int | None
    pages: tuple[int, ...]
    heading_path: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class SourceHeading:
    title: str | None
    heading_path: tuple[str, ...]
    start_offset: int
    end_offset: int


@dataclass(frozen=True, slots=True)
class BookSourceMap:
    source_hash: str
    units: tuple[SourceUnit, ...]
    headings: tuple[SourceHeading, ...]

    @property
    def numbered_text(self) -> str:
        return "\n\n".join(
            f"[{unit.sentence_id}] {unit.text}"
            if unit.sentence_id is not None
            else f"[U{unit.unit_id} {unit.kind}] {unit.text}"
            for unit in self.units
        )
