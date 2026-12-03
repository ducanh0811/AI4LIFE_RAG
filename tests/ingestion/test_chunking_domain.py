from packages.modules.ingestion.domain.chunking import (
    NormalizedText,
    NormalizedTextFormat,
    SectionNode,
    SectionTree,
    TextChunk,
    deterministic_chunk_id,
)


def _chunk(ordinal: int, text: str, parent_section_id: str) -> TextChunk:
    return TextChunk(
        id=deterministic_chunk_id(document_id="doc-1", ordinal=ordinal, text=text),
        ordinal=ordinal,
        text=text,
        start_offset=0,
        end_offset=len(text),
        heading_path=("Root",),
        strategy="test-1",
        metadata={},
        parent_section_id=parent_section_id,
    )


def test_deterministic_chunk_id_is_stable_and_input_sensitive():
    first = deterministic_chunk_id(document_id="doc-1", ordinal=0, text="alpha")
    again = deterministic_chunk_id(document_id="doc-1", ordinal=0, text="alpha")
    assert first == again
    assert len(first) == 64  # sha256 hex digest

    # Every component participates in the identity.
    assert first != deterministic_chunk_id(document_id="doc-2", ordinal=0, text="alpha")
    assert first != deterministic_chunk_id(document_id="doc-1", ordinal=1, text="alpha")
    assert first != deterministic_chunk_id(document_id="doc-1", ordinal=0, text="beta")


def test_normalized_text_defaults_to_markdown():
    document = NormalizedText(
        tenant_id="t1",
        document_id="doc",
        text="# Title",
        content_hash="hash",
    )
    assert document.normalized_format is NormalizedTextFormat.MARKDOWN
    assert document.language is None
    assert document.metadata == {}


def test_section_tree_orders_content_items_by_ordinal_across_sections():
    # Deliberately attach the higher ordinal to the first section so a naive
    # depth-first walk would return them out of order.
    first = SectionNode(id="s1", title="First", level=1, heading_path=("First",), parent_id=None)
    second = SectionNode(id="s2", title="Second", level=1, heading_path=("Second",), parent_id=None)
    first.content_chunks = [_chunk(2, "later text", "s1")]
    second.content_chunks = [_chunk(1, "earlier text", "s2")]

    tree = SectionTree(
        document_id="doc",
        strategy="test-1",
        roots=[first, second],
    )

    ordinals = [chunk.ordinal for _, chunk in tree.iter_content_items()]
    assert ordinals == [1, 2]
    assert [chunk.ordinal for chunk in tree.content_chunks()] == [1, 2]


def test_section_tree_iterates_sections_and_reports_parent_child_edges():
    child = SectionNode(
        id="s1.1", title="Child", level=2, heading_path=("Root", "Child"), parent_id="s1"
    )
    root = SectionNode(id="s1", title="Root", level=1, heading_path=("Root",), parent_id=None)
    root.children = [child]
    tree = SectionTree(document_id="doc", strategy="test-1", roots=[root])

    assert [section.id for section in tree.iter_sections()] == ["s1", "s1.1"]
    assert tree.edges() == [("s1", "s1.1")]


def test_section_tree_as_dict_carries_document_identity():
    root = SectionNode(id="s1", title="Root", level=1, heading_path=("Root",), parent_id=None)
    root.content_chunks = [_chunk(0, "body", "s1")]
    tree = SectionTree(document_id="doc", strategy="test-1", roots=[root])

    payload = tree.as_dict()
    assert payload["document_id"] == "doc"
    assert payload["strategy"] == "test-1"
