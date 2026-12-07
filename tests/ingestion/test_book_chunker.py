import pytest

from packages.modules.ingestion.core.config import Settings
from packages.modules.ingestion.domain.chunking import NormalizedText
from packages.modules.ingestion.services.chunking.book_chunker import BookSemanticChunker
from packages.modules.ingestion.services.chunking.llm_sectioner import SemanticSection
from packages.modules.ingestion.services.chunking.token_counter import RegexTokenCounter


class WholeSection:
    async def section(self, source):
        return (SemanticSection(
            start_unit=1, end_unit=len(source.units), title="Khái niệm mạng",
            summary="Giới thiệu truyền dữ liệu.", keywords=["mạng", "truyền", "dữ liệu"],
            evidence_unit_ids=[1],
        ),) if source.units else ()


async def test_book_chunks_preserve_source_ranges_and_split_only_between_sentences():
    source = "<!-- page 4 -->\n# Lời nói đầu\n" + " ".join(
        f"Câu {i} nói về một hệ thống mạng truyền thông công nghiệp." for i in range(20)
    )
    settings = Settings(_env_file=None, chunk_target_tokens=50, chunk_soft_max_tokens=70,
                        chunk_hard_max_tokens=90, chunk_min_tokens=10)
    chunker = BookSemanticChunker(sectioner=WholeSection(), settings=settings)
    result = await chunker.chunk(NormalizedText(text=source))
    assert len(result.chunks) > 1
    covered_ids = []
    for chunk in result.chunks:
        assert chunk.text == source[chunk.start_offset:chunk.end_offset]
        assert chunk.text.endswith(".")
        assert chunk.token_count <= 90
        assert chunk.heading_path == ("Lời nói đầu",)
        assert chunk.metadata["pages"] == [4]
        assert chunk.metadata["semantic_section"]["summary"] == "Giới thiệu truyền dữ liệu."
        covered_ids.extend(chunk.metadata["sentence_ids"])
    assert covered_ids == list(range(1, 21))
    assert result.section_tree.content_chunks() == result.chunks


async def test_oversized_sentence_reports_source_span_instead_of_splitting_it():
    source = "# Mục\n" + "mạng " * 920 + "."
    with pytest.raises(ValueError, match=r"sentence.*source.*900"):
        await BookSemanticChunker(sectioner=WholeSection()).chunk(NormalizedText(text=source))


async def test_large_table_reuses_protected_splitter_and_keeps_schema():
    source = "# Chương 1\n| Tên | Giá trị |\n| --- | --- |\n" + "".join(
        f"| Mạng {i} | Truyền dữ liệu {i} |\n" for i in range(35)
    )
    settings = Settings(_env_file=None, chunk_target_tokens=50, chunk_soft_max_tokens=70,
                        chunk_hard_max_tokens=90, chunk_min_tokens=10)
    result = await BookSemanticChunker(sectioner=WholeSection(), settings=settings).chunk(
        NormalizedText(text=source)
    )
    assert len(result.chunks) > 1
    assert all(c.content_type == "table" for c in result.chunks)
    assert all("| Tên | Giá trị |" in c.text for c in result.chunks)
    assert all(c.token_count == RegexTokenCounter().count(c.text) <= 90 for c in result.chunks)


async def test_semantic_metadata_does_not_change_source_chunk_identity():
    document = NormalizedText(text="# Mục\nMột câu đầy đủ.")
    first = await BookSemanticChunker(sectioner=WholeSection()).chunk(document)

    class DifferentSummary(WholeSection):
        async def section(self, source):
            return tuple(s.model_copy(update={"summary": "Một tóm tắt khác."})
                         for s in await super().section(source))

    second = await BookSemanticChunker(sectioner=DifferentSummary()).chunk(document)
    assert first.chunks[0].id == second.chunks[0].id
    assert first.chunks[0].metadata != second.chunks[0].metadata
