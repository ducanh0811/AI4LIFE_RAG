from packages.modules.ingestion.domain.chunking import SectionNode, SectionTree, TextChunk
from packages.modules.ingestion.services.search_enrichment.enricher import SearchEnricher


def _chunk(
    chunk_id: str,
    ordinal: int,
    *,
    context_prefix: str | None = None,
    parent_section_id: str = "s1",
) -> TextChunk:
    return TextChunk(
        id=chunk_id,
        ordinal=ordinal,
        text=f"body {chunk_id}",
        start_offset=ordinal * 10,
        end_offset=ordinal * 10 + 6,
        heading_path=("Root",),
        strategy="markdown-block-router-v1",
        metadata={"tenant_id": "t1"},
        content_type="prose",
        token_count=7,
        parent_section_id=parent_section_id,
        language="vi",
        context_prefix=context_prefix,
        provenance={"block_index": ordinal},
    )


def _tree(sections: list[SectionNode]) -> SectionTree:
    return SectionTree(
        document_id="doc-1",
        strategy="markdown-block-router-v1",
        roots=sections,
    )


def _section(
    section_id: str,
    title: str,
    *,
    level: int = 1,
    heading_path: tuple[str, ...] = ("Root",),
    parent_id: str | None = None,
) -> SectionNode:
    return SectionNode(
        id=section_id, title=title, level=level, heading_path=heading_path, parent_id=parent_id
    )


def test_one_document_is_produced_per_content_chunk_in_ordinal_order():
    section = _section("s1", "Root")
    section.content_chunks = [_chunk("b", 1), _chunk("a", 0)]

    documents = SearchEnricher().enrich(_tree([section]))

    assert [document.id for document in documents] == ["a", "b"]


def test_source_text_is_the_chunk_text_untouched():
    section = _section("s1", "Root")
    section.content_chunks = [_chunk("a", 0)]

    document = SearchEnricher().enrich(_tree([section]))[0]

    assert document.source_text == "body a"


def test_search_text_prefixes_the_heading_path_for_embedding_context():
    section = _section("s1.1", "Child", level=2, heading_path=("Root", "Child"), parent_id="s1")
    section.content_chunks = [_chunk("a", 0)]

    document = SearchEnricher().enrich(_tree([section]))[0]

    assert document.search_text == "Root > Child\n\nbody a"


def test_a_context_prefix_sits_between_the_path_and_the_body():
    section = _section("s1", "Root")
    section.content_chunks = [_chunk("a", 0, context_prefix="Bang thong so")]

    document = SearchEnricher().enrich(_tree([section]))[0]

    assert document.search_text == "Root\n\nBang thong so\n\nbody a"


def test_empty_context_parts_do_not_leave_blank_separators():
    section = _section("s1", "Root", heading_path=())
    section.content_chunks = [_chunk("a", 0)]

    document = SearchEnricher().enrich(_tree([section]))[0]

    assert document.search_text == "body a"


def test_metadata_joins_section_context_with_chunk_provenance():
    child = _section("s1.1", "Child", level=2, heading_path=("Root", "Child"), parent_id="s1")
    child.content_chunks = [_chunk("a", 3, parent_section_id="s1.1")]
    grandchild = _section("s1.1.1", "Leaf", level=3, heading_path=("Root", "Child", "Leaf"))
    child.children = [grandchild]

    document = SearchEnricher().enrich(_tree([child]))[0]

    metadata = document.metadata
    assert metadata["tenant_id"] == "t1"  # preserved from the chunk
    assert metadata["section_id"] == "s1.1"
    assert metadata["chunk_id"] == "a"
    assert metadata["ordinal"] == 3
    assert metadata["title"] == "Child"
    assert metadata["heading_path"] == ["Root", "Child"]
    assert metadata["parent_section_id"] == "s1.1"
    assert metadata["parent_section_parent_id"] == "s1"
    assert metadata["level"] == 2
    assert metadata["has_child_sections"] is True
    assert metadata["start_offset"] == 30
    assert metadata["end_offset"] == 36
    assert metadata["content_type"] == "prose"
    assert metadata["token_count"] == 7
    assert metadata["language"] == "vi"
    assert metadata["provenance"] == {"block_index": 3}


def test_metadata_records_the_strategies_that_produced_the_document():
    section = _section("s1", "Root")
    section.content_chunks = [_chunk("a", 0)]

    metadata = SearchEnricher().enrich(_tree([section]))[0].metadata

    assert metadata["chunking_strategy"] == "markdown-block-router-v1"
    assert metadata["enrichment_strategy"] == "search-enrichment-v1"
    assert metadata["section_tree_strategy"] == "markdown-block-router-v1"


def test_a_leaf_section_reports_no_child_sections():
    section = _section("s1", "Root")
    section.content_chunks = [_chunk("a", 0)]

    metadata = SearchEnricher().enrich(_tree([section]))[0].metadata

    assert metadata["has_child_sections"] is False


def test_heading_only_sections_contribute_no_documents():
    heading_only = _section("s1", "Root")
    with_content = _section("s2", "Body", heading_path=("Body",))
    with_content.content_chunks = [_chunk("a", 0)]

    documents = SearchEnricher().enrich(_tree([heading_only, with_content]))

    assert [document.id for document in documents] == ["a"]


def test_a_tree_without_content_yields_nothing():
    assert SearchEnricher().enrich(_tree([_section("s1", "Root")])) == ()
