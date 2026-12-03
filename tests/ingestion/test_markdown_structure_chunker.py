"""Regression boundaries for deterministic Markdown chunking.

The table cases deliberately describe both the currently supported path and
the known limits.  They make it possible to change the splitter without
silently hiding a loss of table schema or source coverage.
"""

from __future__ import annotations

import pytest

from packages.modules.ingestion.core.config import Settings
from packages.modules.ingestion.core.metrics import chunk_fallback_total
from packages.modules.ingestion.domain.chunking import NormalizedText
from packages.modules.ingestion.services.chunking.markdown_structure_chunker import (
    MarkdownStructureChunker,
)
from packages.modules.ingestion.services.chunking.token_counter import RegexTokenCounter


def _settings(*, hard_max_tokens: int) -> Settings:
    return Settings(
        chunk_min_tokens=1,
        chunk_target_tokens=10,
        chunk_soft_max_tokens=15,
        chunk_hard_max_tokens=hard_max_tokens,
        chunk_semantic_enabled=False,
        chunk_semantic_min_tokens=20,
    )


def _document(text: str, *, document_id: str = "test") -> NormalizedText:
    return NormalizedText(
        tenant_id="tenant",
        document_id=document_id,
        text=text,
        content_hash="content-hash",
    )


def _chunk(text: str, *, hard_max_tokens: int, document_id: str = "test"):
    return MarkdownStructureChunker(
        settings=_settings(hard_max_tokens=hard_max_tokens),
        token_counter=RegexTokenCounter(),
    ).chunk(_document(text, document_id=document_id))


def _assert_valid_gfm_rows(text: str) -> None:
    """Every rendered data line must retain the schema's cell count."""

    lines = text.splitlines()
    assert len(lines) >= 3
    header_cells = MarkdownStructureChunker._table_cells(lines[0])
    assert MarkdownStructureChunker._is_table_delimiter(lines[1])
    assert all(
        len(MarkdownStructureChunker._table_cells(row)) == len(header_cells) for row in lines[2:]
    )


def _wide_table(*, columns: int, rows: int, hierarchical: bool = False) -> str:
    first_header = "| " + " | ".join(f"H{column}" for column in range(columns)) + " |"
    hierarchy = (
        "| " + " | ".join(f"Group{column // 2}" for column in range(columns)) + " |\n"
        if hierarchical
        else ""
    )
    delimiter = "| " + " | ".join("---" for _ in range(columns)) + " |"
    data = "".join(
        "| " + " | ".join(f"r{row}c{column}" for column in range(columns)) + " |\n"
        for row in range(rows)
    )
    return f"{hierarchy}{first_header}\n{delimiter}\n{data}"


TABLE = """| H1 | H2 |
| --- | --- |
| alpha bravo charlie | delta echo foxtrot |
| golf hotel india | juliet kilo lima |
| mike november oscar | papa quebec romeo |
"""

FINANCIAL_COST_ROW = (
    "| Custo das mercadorias vendidas e das matérias consumidas | 9;16 | "
    "-55.363.061,32 | -54.185.447,67 |\n"
)

FINANCIAL_MARKDOWN = (
    """## 2.0 DEMONSTRAÇÕES FINANCEIRAS

## 2.1 BALANÇO INDIVIDUAL

em 31/12/2023 (montantes em EUROS)

| RUBRICAS | NOTAS | DATAS - 31/12/2023 | 31/12/2022 |
|---|---|---|---|
| ATIVO | | | |
| Ativo não corrente | | | |
| Ativos fixos tangíveis | 3;6;16 | 9.043.306,86 | 10.002.676,38 |
| Ativos intangíveis | 3;5 | 208.679,71 | 250.777,61 |
| Participações financeiras - método da equivalência patrimonial | 14 | 8.455,18 | 7.278,68 |
| Outros investimentos financeiros | 14 | 189.921,62 | 206.111,59 |
| Total do ativo | | 43.625.038,87 | 45.605.131,25 |

## 2.2 DEMONSTRAÇÃO DOS RESULTADOS POR NATUREZAS

do período findo em 31-12-2023 (montantes em EUROS)

| RENDIMENTOS E GASTOS | NOTAS | PERÍODO - 2023 | PERÍODO - 2022 |
|---|---|---|---|
| Vendas e serviços prestados | 3;10;16 | 67.755.184,06 | 69.320.743,87 |
| Subsídios à exploração | 17 | 14.007,44 | 3.246,20 |
"""
    + FINANCIAL_COST_ROW
    + """\
| Resultado antes de impostos | | 3.243.498,94 | 5.175.908,62 |
| Resultado líquido do período | 17 | 2.290.070,91 | 3.810.080,25 |
"""
)


def test_financial_markdown_keeps_each_table_schema_and_section() -> None:
    result = _chunk(FINANCIAL_MARKDOWN, hard_max_tokens=200, document_id="financial-statements")

    assert result.analysis.profile.table_count == 2
    table_chunks = [chunk for chunk in result.chunks if chunk.content_type == "table"]
    assert len(table_chunks) >= 2
    assert all(chunk.token_count <= 200 for chunk in table_chunks)
    assert all(
        MarkdownStructureChunker._is_table_delimiter(chunk.text.splitlines()[1])
        for chunk in table_chunks
    )
    assert {chunk.heading_path[-1] for chunk in table_chunks} == {
        "2.1 BALANÇO INDIVIDUAL",
        "2.2 DEMONSTRAÇÃO DOS RESULTADOS POR NATUREZAS",
    }


def test_financial_markdown_falls_back_instead_of_raising_when_table_schema_cannot_fit() -> None:
    metric = chunk_fallback_total.labels(
        reason="table_cell_exceeds_chunk_budget",
        original_candidate_type="table",
    )
    before = metric._value.get()
    result = _chunk(FINANCIAL_MARKDOWN, hard_max_tokens=45, document_id="financial-fallback")

    fallback_chunks = [
        chunk
        for chunk in result.chunks
        if chunk.provenance.get("fallback_reason") == "table_cell_exceeds_chunk_budget"
    ]
    assert fallback_chunks
    assert all(chunk.content_type == "other" for chunk in fallback_chunks)
    assert all(chunk.token_count <= 45 for chunk in result.chunks)
    assert "Ativos fixos tangíveis" in "\n".join(chunk.text for chunk in fallback_chunks)
    assert result.fallback_counts == {"table_cell_exceeds_chunk_budget": 1}
    assert metric._value.get() == before + 1


def test_unbalanced_fence_falls_back_to_other_without_rejecting_document() -> None:
    result = _chunk("## SQL\n\n```sql\nSELECT * FROM ledger", hard_max_tokens=20)

    assert len(result.chunks) == 1
    chunk = result.chunks[0]
    assert chunk.content_type == "other"
    assert chunk.strategy == "markdown-other-v1"
    assert chunk.provenance["classification"] == "fallback"
    assert chunk.provenance["fallback_reason"] == "unbalanced_fence"
    assert chunk.text == "```sql\nSELECT * FROM ledger"


def test_malformed_table_and_marker_only_list_fall_back_to_other() -> None:
    result = _chunk("| rubric | amount |\n| -- | --- |\n| ativo | 10 |\n\n1.\n", hard_max_tokens=20)

    fallback_chunks = [
        chunk for chunk in result.chunks if chunk.provenance.get("classification") == "fallback"
    ]
    assert [chunk.provenance["fallback_reason"] for chunk in fallback_chunks] == [
        "malformed_table_candidate",
        "marker_only_list",
    ]
    assert all(chunk.content_type == "other" for chunk in fallback_chunks)
    assert "| rubric | amount |" in fallback_chunks[0].text
    assert fallback_chunks[1].text == "1."


def test_pipe_prose_with_hyphenated_values_is_not_misclassified_as_a_table() -> None:
    text = "| item-01 | plan-a |\n| item-02 | plan-b |\n"

    result = _chunk(text, hard_max_tokens=20)

    assert len(result.analysis.blocks) == 1
    assert result.analysis.blocks[0].content_type == "prose"
    assert result.fallback_counts == {}


def test_oversized_table_cell_falls_back_with_full_source_preserved() -> None:
    text = """| Key | Detail |
| --- | --- |
| invoice-1 | alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima |
"""

    result = _chunk(text, hard_max_tokens=15, document_id="cell-fallback")

    fallback_chunks = [
        chunk
        for chunk in result.chunks
        if chunk.provenance.get("fallback_reason") == "table_cell_exceeds_chunk_budget"
    ]
    assert fallback_chunks
    assert all(chunk.content_type == "other" for chunk in fallback_chunks)
    assert "".join("".join(chunk.text.split()) for chunk in fallback_chunks) == "".join(
        text.split()
    )


def test_invalid_specialized_output_is_not_silently_downgraded(monkeypatch) -> None:
    chunker = MarkdownStructureChunker(
        settings=_settings(hard_max_tokens=20),
        token_counter=RegexTokenCounter(),
    )
    monkeypatch.setattr(
        chunker,
        "_route_block",
        lambda block: ((), "markdown-table-v1"),
    )

    with pytest.raises(ValueError, match="routing emitted no chunks"):
        chunker.chunk(_document(TABLE, document_id="invalid-specialized-output"))


def test_long_prose_preserves_source_without_overlap() -> None:
    text = " ".join(f"word{index}" for index in range(1, 61))

    result = _chunk(text, hard_max_tokens=20)

    assert len(result.chunks) == 3
    assert all(
        left.end_offset <= right.start_offset
        for left, right in zip(result.chunks[:-1], result.chunks[1:], strict=True)
    )
    assert all(
        text[chunk.start_offset : chunk.end_offset].split() == chunk.text.split()
        for chunk in result.chunks
    )
    assert "".join("".join(chunk.text.split()) for chunk in result.chunks) == "".join(text.split())


def test_table_that_fits_hard_limit_is_kept_as_one_table_chunk() -> None:
    result = _chunk(TABLE, hard_max_tokens=100)

    assert len(result.chunks) == 1
    chunk = result.chunks[0]
    assert chunk.content_type == "table"
    assert chunk.text == TABLE.strip()
    assert chunk.provenance.get("synthetic_table_header") is None


def test_table_split_repeats_a_valid_header_on_every_chunk() -> None:
    """A 27-token cap fits header + one row but requires multiple chunks."""

    result = _chunk(TABLE, hard_max_tokens=27, document_id="split-table")

    assert len(result.chunks) == 3
    assert all(chunk.provenance["synthetic_table_header"] for chunk in result.chunks)
    assert all(
        chunk.text.splitlines()[:2] == ["| H1 | H2 |", "| --- | --- |"] for chunk in result.chunks
    )
    assert all(chunk.token_count <= 27 for chunk in result.chunks)


def test_oversized_table_row_is_fragmented_with_a_header_on_every_chunk() -> None:
    """A row too large for its header remains schema-addressable after splitting."""

    result = _chunk(TABLE, hard_max_tokens=20, document_id="oversized-row")

    assert len(result.chunks) > 3
    assert all(chunk.content_type == "table" for chunk in result.chunks)
    assert all(chunk.provenance["synthetic_table_header"] for chunk in result.chunks)
    assert all(chunk.provenance["oversized_table_row_fragment"] for chunk in result.chunks)
    assert all(
        chunk.text.splitlines()[:2] == ["| H1 | H2 |", "| --- | --- |"] for chunk in result.chunks
    )
    assert all(chunk.token_count <= 20 for chunk in result.chunks)
    assert all(
        left.end_offset <= right.start_offset
        for left, right in zip(result.chunks[:-1], result.chunks[1:], strict=True)
    )


def test_oversized_table_cell_is_fragmented_with_its_column_schema() -> None:
    long_cell = " ".join(f"detail{index}" for index in range(1, 31))
    text = f"""| Key | Detail |
| --- | --- |
| invoice-1 | {long_cell} |
"""

    result = _chunk(text, hard_max_tokens=20, document_id="oversized-cell")

    assert len(result.chunks) > 1
    assert all(chunk.provenance["oversized_table_row_fragment"] for chunk in result.chunks)
    assert all(
        chunk.text.splitlines()[:2] == ["| Key | Detail |", "| --- | --- |"]
        for chunk in result.chunks
    )
    assert all(chunk.token_count <= 20 for chunk in result.chunks)


def test_oversized_table_fallback_keeps_complete_rows_and_escaped_pipes() -> None:
    long_cell = " ".join(f"detail{index}" for index in range(1, 25))
    text = f"""| Key | Detail |
| --- | --- |
| invoice\\|primary | escaped\\|pipe {long_cell} |
"""

    result = _chunk(text, hard_max_tokens=24, document_id="valid-row-fallback")

    assert len(result.chunks) > 1
    assert all(chunk.provenance["oversized_table_row_fragment"] for chunk in result.chunks)
    assert all(_assert_valid_gfm_rows(chunk.text) is None for chunk in result.chunks)
    assert any(r"invoice\|primary" in chunk.text for chunk in result.chunks)
    assert any(r"escaped\|pipe" in chunk.text for chunk in result.chunks)
    emitted_details = " ".join(
        MarkdownStructureChunker._table_cells(chunk.text.splitlines()[2])[1]
        for chunk in result.chunks
    )
    assert emitted_details.replace(r"\|", "|").split() == (f"escaped|pipe {long_cell}").split()


def test_horizontal_split_is_row_major_and_covers_each_data_column_once() -> None:
    result = _chunk(_wide_table(columns=7, rows=2), hard_max_tokens=44, document_id="wide-table")

    assert [chunk.provenance["partition_index"] for chunk in result.chunks] == [0, 1, 0, 1]
    assert all(chunk.provenance["trace_column_range"] == [0, 3] for chunk in result.chunks)
    for row in range(2):
        row_chunks = result.chunks[row * 2 : row * 2 + 2]
        assert {tuple(chunk.provenance["column_range"]) for chunk in row_chunks} == {
            (3, 5),
            (5, 7),
        }
        assert set().union(
            *(set(range(*chunk.provenance["column_range"])) for chunk in row_chunks)
        ) == {3, 4, 5, 6}
    assert all(_assert_valid_gfm_rows(chunk.text) is None for chunk in result.chunks)


def test_horizontal_split_reduces_trace_columns_when_needed() -> None:
    text = _wide_table(columns=7, rows=1)

    def usable_trace_counts(hard_max_tokens: int) -> list[int]:
        chunker = MarkdownStructureChunker(settings=_settings(hard_max_tokens=hard_max_tokens))
        lines = list(chunker._line_pieces(text, 0))
        layout = chunker._table_layout(
            header="\n".join(line.text for line in lines[:2]),
            rows=lines[2:],
            table_start=0,
            table_end=len(text),
        )
        assert layout is not None
        return [
            trace_count
            for trace_count in (3, 2, 1)
            if chunker._pack_column_ranges(layout, trace_count=trace_count) is not None
        ]

    assert usable_trace_counts(31) == [3, 2, 1]
    assert usable_trace_counts(25) == [2, 1]
    assert usable_trace_counts(20) == [1]


def test_horizontal_split_flattens_a_hierarchical_header_to_valid_gfm() -> None:
    result = _chunk(
        _wide_table(columns=7, rows=1, hierarchical=True),
        hard_max_tokens=51,
        document_id="hierarchical-wide-table",
    )

    assert result.analysis.blocks[0].content_type.value == "table"
    assert all("Group0 / H0" in chunk.text.splitlines()[0] for chunk in result.chunks)
    assert all(_assert_valid_gfm_rows(chunk.text) is None for chunk in result.chunks)


def test_headerless_table_rows_are_classified_and_split_as_prose() -> None:
    text = """| alpha bravo charlie | delta echo foxtrot |
| golf hotel india | juliet kilo lima |
| mike november oscar | papa quebec romeo |
"""

    result = _chunk(text, hard_max_tokens=20, document_id="headerless")

    assert len(result.analysis.blocks) == 1
    assert result.analysis.blocks[0].content_type.value == "prose"
    assert all(chunk.content_type == "prose" for chunk in result.chunks)
    assert len(result.chunks) == 2


def test_headerless_rows_after_a_table_inherit_its_schema() -> None:
    text = """| H1 | H2 |
| --- | --- |
| first row | one |

| continuation row | two |
| final row | three |
"""

    result = _chunk(text, hard_max_tokens=100, document_id="continuation")

    assert len(result.analysis.blocks) == 2
    assert [block.content_type.value for block in result.analysis.blocks] == ["table", "table"]
    assert result.analysis.blocks[1].provenance["table_continuation"] is True
    assert result.chunks[1].provenance["synthetic_table_header"] is True
    assert result.chunks[1].text.splitlines()[:2] == ["| H1 | H2 |", "| --- | --- |"]


def test_long_headerless_table_continuation_repeats_schema_after_its_own_split() -> None:
    rows = "".join(
        f"| continuation {index} alpha bravo | value {index} charlie delta |\n"
        for index in range(1, 5)
    )
    text = "| H1 | H2 |\n| --- | --- |\n| initial | row |\n\n" + rows

    result = _chunk(text, hard_max_tokens=27, document_id="long-continuation")

    continuation_chunks = result.chunks[1:]
    assert len(continuation_chunks) > 1
    assert all(chunk.provenance["synthetic_table_header"] for chunk in continuation_chunks)
    assert all(
        chunk.text.splitlines()[:2] == ["| H1 | H2 |", "| --- | --- |"]
        for chunk in continuation_chunks
    )


def test_multiple_headerless_table_continuations_keep_the_original_schema() -> None:
    text = """| H1 | H2 |
| --- | --- |
| initial | row |

| continuation one | row |

| continuation two | row |
"""

    result = _chunk(text, hard_max_tokens=100, document_id="multiple-continuations")

    assert [block.content_type.value for block in result.analysis.blocks] == [
        "table",
        "table",
        "table",
    ]
    assert all(
        chunk.text.splitlines()[:2] == ["| H1 | H2 |", "| --- | --- |"]
        for chunk in result.chunks[1:]
    )
