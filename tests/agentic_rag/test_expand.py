import asyncio

from packages.modules.agentic_rag.expand import expand_by_ordinal
from packages.modules.retrieval.domain.models import RetrievedPassage


def _passage(
    chunk_id: str,
    text: str,
    *,
    ordinal: int | None = 3,
    heading: list[str] | None = None,
    job_id: str = "job1",
    source_uri: str = "local://book.md",
    section_id: str | None = "secA",
    prev_id: str | None = None,
    next_id: str | None = None,
) -> RetrievedPassage:
    return RetrievedPassage(
        chunk_id=chunk_id,
        score=0.9,
        text=text,
        heading_path=heading or ["Chương 2"],
        source_uri=source_uri,
        ordinal=ordinal,
        metadata={
            "chunk_id": chunk_id,
            "ordinal": ordinal,
            "ingestion_job_id": job_id,
            "source_uri": source_uri,
            "semantic_section_id": section_id,
            "heading_path": heading or ["Chương 2"],
            "source_text": text,
            "previous_chunk_id": prev_id,
            "next_chunk_id": next_id,
        },
    )


def test_expand_by_ordinal_fetches_two_prev_and_two_next_in_one_query():
    anchor = _passage("c3", "Anchor", ordinal=3)
    calls = []

    class FakeReader:
        async def by_ordinal_range(self, *, ingestion_job_id, min_ordinal, max_ordinal):
            calls.append((ingestion_job_id, min_ordinal, max_ordinal))
            return [
                {
                    "chunk_id": f"c{idx}",
                    "ordinal": idx,
                    "ingestion_job_id": "job1",
                    "source_uri": "local://book.md",
                    "semantic_section_id": "secA",
                    "heading_path": ["Chương 2"],
                    "source_text": f"Chunk {idx}",
                }
                for idx in range(min_ordinal, max_ordinal + 1)
            ]

    expanded = asyncio.run(expand_by_ordinal(FakeReader(), anchor))
    assert calls == [("job1", 1, 5)]
    assert [p.chunk_id for p in expanded] == ["c1", "c2", "c4", "c5"]
    assert [p.ordinal for p in expanded] == [1, 2, 4, 5]


def test_expand_by_ordinal_stops_outward_at_section_and_heading_boundary():
    anchor = _passage("c3", "Anchor", ordinal=3, section_id="secA", heading=["Chương 2"])

    class FakeReader:
        async def by_ordinal_range(self, *, ingestion_job_id, min_ordinal, max_ordinal):
            return [
                # c1 matches secA, but c2 crosses boundary -> c1 must NOT be jumped to!
                {
                    "chunk_id": "c1",
                    "ordinal": 1,
                    "ingestion_job_id": "job1",
                    "source_uri": "local://book.md",
                    "semantic_section_id": "secA",
                    "heading_path": ["Chương 2"],
                    "source_text": "Should not jump over c2",
                },
                {
                    "chunk_id": "c2",
                    "ordinal": 2,
                    "ingestion_job_id": "job1",
                    "source_uri": "local://book.md",
                    "semantic_section_id": "secOTHER",
                    "heading_path": ["Chương 1"],
                    "source_text": "Different chapter",
                },
                {
                    "chunk_id": "c4",
                    "ordinal": 4,
                    "ingestion_job_id": "job1",
                    "source_uri": "local://book.md",
                    "semantic_section_id": "secA",
                    "heading_path": ["Chương 2"],
                    "source_text": "Next 1 valid",
                },
                {
                    "chunk_id": "c5",
                    "ordinal": 5,
                    "ingestion_job_id": "other-job",
                    "source_uri": "local://book.md",
                    "semantic_section_id": "secA",
                    "heading_path": ["Chương 2"],
                    "source_text": "Wrong job",
                },
            ]

    expanded = asyncio.run(expand_by_ordinal(FakeReader(), anchor))
    assert [p.chunk_id for p in expanded] == ["c4"]


def test_expand_falls_back_to_prev_next_links_when_ordinal_missing():
    anchor = _passage("c2", "Middle", ordinal=None, prev_id="c1", next_id="c3")

    class LinkOnlyReader:
        async def by_ids(self, ids):
            store = {
                "c1": {
                    "chunk_id": "c1",
                    "ingestion_job_id": "job1",
                    "source_uri": "local://book.md",
                    "semantic_section_id": "secA",
                    "heading_path": ["Chương 2"],
                    "source_text": "Prev 1",
                },
                "c3": {
                    "chunk_id": "c3",
                    "ingestion_job_id": "job1",
                    "source_uri": "local://book.md",
                    "semantic_section_id": "secA",
                    "heading_path": ["Chương 2"],
                    "source_text": "Next 1",
                },
            }
            return {cid: store[cid] for cid in ids if cid in store}

    expanded = asyncio.run(expand_by_ordinal(LinkOnlyReader(), anchor))
    assert [p.chunk_id for p in expanded] == ["c1", "c3"]
