import pytest

from packages.modules.ingestion.domain.chunking import (
    ChunkingResult,
    NormalizedText,
    NormalizedTextFormat,
    SectionTree,
    TextChunk,
)
from packages.modules.ingestion.services.chunking.router import ChunkingRouter
from packages.modules.ingestion.services.chunking.token_counter import RegexTokenCounter

MARKDOWN = """# Catalog quat cong nghiep

## Quat ly tam CF-200
Model CF-200 la quat ly tam dat luu luong 18.000-22.000 m3/h, cot ap tinh 850 Pa.

## Quat huong truc AF-100
Model AF-100 la quat huong truc luu luong 12.000 m3/h, cot ap thap 220 Pa.
"""


def _document(text: str = MARKDOWN, **overrides: object) -> NormalizedText:
    fields: dict[str, object] = {
        "tenant_id": "t1",
        "document_id": "doc-1",
        "text": text,
        "content_hash": "hash",
        "language": "vi",
        "metadata": {"kb_id": "kb_test"},
    }
    fields.update(overrides)
    return NormalizedText(**fields)


def test_markdown_is_chunked_into_a_navigable_section_tree():
    result = ChunkingRouter().chunk(_document())

    assert isinstance(result, ChunkingResult)
    assert isinstance(result.section_tree, SectionTree)
    assert result.section_tree.document_id == "doc-1"
    assert len(result.chunks) >= 1


def test_headings_become_sections_rather_than_vector_chunks():
    result = ChunkingRouter().chunk(_document())

    titles = [section.title for section in result.section_tree.iter_sections()]
    assert "Quat ly tam CF-200" in titles
    assert "Quat huong truc AF-100" in titles
    # A heading line must never be indexed on its own.
    for chunk in result.chunks:
        assert chunk.text.strip() not in {"# Catalog quat cong nghiep", "## Quat ly tam CF-200"}


def test_chunk_ordinals_are_unique_and_contiguous_from_zero():
    chunks = ChunkingRouter().chunk(_document()).chunks

    ordinals = sorted(chunk.ordinal for chunk in chunks)
    assert ordinals == list(range(len(chunks)))


def test_chunk_ids_are_unique_and_deterministic_across_runs():
    first = ChunkingRouter().chunk(_document()).chunks
    again = ChunkingRouter().chunk(_document()).chunks

    ids = [chunk.id for chunk in first]
    assert len(set(ids)) == len(ids)
    assert ids == [chunk.id for chunk in again]


def test_every_chunk_and_the_tree_record_a_traceable_strategy():
    # The literal names are versioned implementation details (markdown-structure-vN,
    # markdown-prose-vN), so assert they are present and stable rather than fixed.
    first = ChunkingRouter().chunk(_document())
    again = ChunkingRouter().chunk(_document())

    assert first.section_tree.strategy
    assert first.section_tree.strategy == again.section_tree.strategy
    for chunk in first.chunks:
        assert chunk.strategy
    assert [chunk.strategy for chunk in first.chunks] == [chunk.strategy for chunk in again.chunks]


def test_chunk_offsets_stay_inside_the_source_document():
    for chunk in ChunkingRouter().chunk(_document()).chunks:
        assert 0 <= chunk.start_offset <= chunk.end_offset <= len(MARKDOWN)
        # Offsets must address the real source so citations can be verified.
        assert chunk.text.strip() in MARKDOWN


def test_the_analysis_profile_measures_the_source_document():
    analysis = ChunkingRouter().chunk(_document()).analysis

    assert analysis is not None
    assert analysis.profile.total_tokens > 0
    assert analysis.profile.heading_count >= 3
    assert len(analysis.blocks) >= 1


def test_the_section_tree_chunks_are_exactly_the_returned_chunks():
    result = ChunkingRouter().chunk(_document())

    assert {chunk.id for chunk in result.section_tree.content_chunks()} == {
        chunk.id for chunk in result.chunks
    }


def test_prose_without_any_heading_still_produces_a_chunk():
    result = ChunkingRouter().chunk(_document(text="Mot doan van ban khong co tieu de nao.\n"))

    assert len(result.chunks) >= 1
    assert "khong co tieu de" in result.chunks[0].text


def test_an_injected_strategy_replaces_the_default_markdown_chunker():
    marker = TextChunk(
        id="only-chunk",
        ordinal=0,
        text="stub",
        start_offset=0,
        end_offset=4,
        heading_path=(),
        strategy="stub-1",
        metadata={},
    )

    class StubChunker:
        name = "stub-1"

        def chunk(self, document: NormalizedText) -> ChunkingResult:
            tree = SectionTree(
                document_id=document.document_id,
                strategy=self.name,
                roots=[],
            )
            return ChunkingResult(chunks=(marker,), section_tree=tree)

    result = ChunkingRouter(StubChunker()).chunk(_document())

    assert result.chunks == (marker,)


def test_an_unregistered_normalized_format_is_rejected():
    class Unsupported(str):
        pass

    document = _document()
    # Bypass the frozen dataclass to simulate a future format reaching the router.
    object.__setattr__(document, "normalized_format", Unsupported("html"))

    with pytest.raises(ValueError) as info:
        ChunkingRouter().chunk(document)

    assert "No chunking strategy is registered" in str(info.value)


def test_markdown_is_the_only_registered_format_today():
    assert list(NormalizedTextFormat) == [NormalizedTextFormat.MARKDOWN]


def test_the_regex_token_counter_is_deterministic_and_model_agnostic():
    counter = RegexTokenCounter()

    assert counter.count("") == 0
    assert counter.count("mot hai ba") == 3
    # Word runs and standalone punctuation each count once: a , b .
    assert counter.count("a, b.") == 4
    assert counter.count("mot hai ba") == counter.count("mot  hai\nba")
