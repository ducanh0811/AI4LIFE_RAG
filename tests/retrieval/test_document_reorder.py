from packages.modules.retrieval.domain.models import RetrievedPassage
from packages.modules.retrieval.services.document_reorder import reorder_for_long_context


def _passages(count: int) -> list[RetrievedPassage]:
    return [
        RetrievedPassage(
            chunk_id=f"c{rank}",
            doc_id=f"d{rank}",
            kb_id="kb",
            score=float(count - rank),
            text=f"passage {rank}",
            heading_path=[],
            neighbor_texts=[f"neighbor {rank}"],
            metadata={"rank": rank},
        )
        for rank in range(1, count + 1)
    ]


def test_reorder_places_best_passages_at_context_boundaries() -> None:
    result = reorder_for_long_context(_passages(8))

    assert [passage.chunk_id for passage in result] == [
        "c1",
        "c3",
        "c5",
        "c7",
        "c8",
        "c6",
        "c4",
        "c2",
    ]


def test_reorder_handles_odd_count() -> None:
    result = reorder_for_long_context(_passages(5))

    assert [passage.chunk_id for passage in result] == ["c1", "c3", "c5", "c4", "c2"]


def test_reorder_preserves_passage_objects_and_fields() -> None:
    passages = _passages(4)
    result = reorder_for_long_context(passages)

    assert {id(passage) for passage in result} == {id(passage) for passage in passages}
    assert result[-1] is passages[1]
    assert result[-1].score == passages[1].score
    assert result[-1].neighbor_texts == ["neighbor 2"]
    assert result[-1].metadata == {"rank": 2}


def test_reorder_leaves_short_inputs_unchanged_without_aliasing() -> None:
    for count in range(3):
        passages = _passages(count)
        result = reorder_for_long_context(passages)

        assert result == passages
        assert result is not passages
