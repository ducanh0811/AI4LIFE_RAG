"""Expand +-2 neighboring chunks in one Qdrant ordinal-range query (with by_ids fallback)."""

from __future__ import annotations

from packages.modules.retrieval.domain.models import RetrievedPassage


def _to_passage(payload: dict, *, source_uri: str) -> RetrievedPassage:
    return RetrievedPassage(
        chunk_id=payload["chunk_id"],
        score=0.0,
        text=payload["source_text"],
        heading_path=payload.get("heading_path") or [],
        source_uri=source_uri,
        ordinal=payload.get("ordinal"),
        token_count=payload.get("token_count"),
        metadata=payload,
    )


def _matches_boundary(
    payload: dict,
    *,
    job_id: str,
    source_uri: str,
    anchor_section: str | None,
    anchor_heading: list[str],
) -> bool:
    if payload.get("ingestion_job_id") != job_id or payload.get("source_uri") != source_uri:
        return False
    source_text = payload.get("source_text")
    if not isinstance(source_text, str) or not source_text.strip():
        return False
    heading = payload.get("heading_path") or []
    same_section = bool(anchor_section and payload.get("semantic_section_id") == anchor_section)
    if not same_section and anchor_heading and heading != anchor_heading:
        return False
    return True


async def _expand_by_links_fallback(
    reader,
    anchor: RetrievedPassage,
    *,
    job_id: str,
    source_uri: str,
    anchor_section: str | None,
    radius: int,
) -> list[RetrievedPassage]:
    seen = {anchor.chunk_id}

    def _link(metadata: dict, field: str) -> str | None:
        value = metadata.get(field)
        return value if isinstance(value, str) and value and value not in seen else None

    prev_chain: list[RetrievedPassage] = []
    next_chain: list[RetrievedPassage] = []
    prev_cursor: dict | None = anchor.metadata
    next_cursor: dict | None = anchor.metadata

    for _ in range(radius):
        prev_id = _link(prev_cursor, "previous_chunk_id") if prev_cursor else None
        next_id = _link(next_cursor, "next_chunk_id") if next_cursor else None
        batch_ids = list(dict.fromkeys(cid for cid in (prev_id, next_id) if cid))
        if not batch_ids:
            break
        payloads = await reader.by_ids(batch_ids)
        prev_payload = payloads.get(prev_id) if prev_id else None
        if (
            prev_payload
            and prev_id not in seen
            and _matches_boundary(
                prev_payload,
                job_id=job_id,
                source_uri=source_uri,
                anchor_section=anchor_section,
                anchor_heading=anchor.heading_path,
            )
        ):
            seen.add(prev_id)
            passage = _to_passage(prev_payload, source_uri=source_uri)
            prev_chain.append(passage)
            prev_cursor = prev_payload
        else:
            prev_cursor = None

        next_payload = payloads.get(next_id) if next_id else None
        if (
            next_payload
            and next_id not in seen
            and _matches_boundary(
                next_payload,
                job_id=job_id,
                source_uri=source_uri,
                anchor_section=anchor_section,
                anchor_heading=anchor.heading_path,
            )
        ):
            seen.add(next_id)
            passage = _to_passage(next_payload, source_uri=source_uri)
            next_chain.append(passage)
            next_cursor = next_payload
        else:
            next_cursor = None

    return [*reversed(prev_chain), *next_chain]


async def expand_by_ordinal(
    reader,
    anchor: RetrievedPassage,
    *,
    radius: int = 2,
) -> list[RetrievedPassage]:
    """Fetch up to `radius` previous + `radius` next chunks around `anchor` in reading order."""
    job_id = anchor.metadata.get("ingestion_job_id")
    source_uri = anchor.source_uri
    if not job_id or not source_uri or radius < 1:
        return []
    anchor_section = anchor.metadata.get("semantic_section_id")
    anchor_ordinal = anchor.ordinal if isinstance(anchor.ordinal, int) else anchor.metadata.get("ordinal")

    if not isinstance(anchor_ordinal, int) or not hasattr(reader, "by_ordinal_range"):
        return await _expand_by_links_fallback(
            reader,
            anchor,
            job_id=job_id,
            source_uri=source_uri,
            anchor_section=anchor_section,
            radius=radius,
        )

    min_ordinal = max(0, anchor_ordinal - radius)
    max_ordinal = anchor_ordinal + radius
    candidates = await reader.by_ordinal_range(
        ingestion_job_id=job_id,
        min_ordinal=min_ordinal,
        max_ordinal=max_ordinal,
    )
    by_ord: dict[int, dict] = {}
    for payload in candidates:
        ordinal = payload.get("ordinal")
        chunk_id = payload.get("chunk_id")
        if (
            isinstance(ordinal, int)
            and isinstance(chunk_id, str)
            and chunk_id != anchor.chunk_id
            and payload.get("source_uri") == source_uri
        ):
            by_ord.setdefault(ordinal, payload)

    prev_chain: list[RetrievedPassage] = []
    for step in range(1, radius + 1):
        payload = by_ord.get(anchor_ordinal - step)
        if not payload or not _matches_boundary(
            payload,
            job_id=job_id,
            source_uri=source_uri,
            anchor_section=anchor_section,
            anchor_heading=anchor.heading_path,
        ):
            break
        prev_chain.append(_to_passage(payload, source_uri=source_uri))

    next_chain: list[RetrievedPassage] = []
    for step in range(1, radius + 1):
        payload = by_ord.get(anchor_ordinal + step)
        if not payload or not _matches_boundary(
            payload,
            job_id=job_id,
            source_uri=source_uri,
            anchor_section=anchor_section,
            anchor_heading=anchor.heading_path,
        ):
            break
        next_chain.append(_to_passage(payload, source_uri=source_uri))

    return [*reversed(prev_chain), *next_chain]
