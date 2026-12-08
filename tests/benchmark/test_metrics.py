from packages.modules.benchmark.evidence import EvidenceResolver
from packages.modules.benchmark.metrics import RetrievalScorer, aggregate
from packages.modules.retrieval.domain.models import RetrievedPassage
from tests.benchmark.test_evidence import make_case


def passage(source, start, end):
    return RetrievedPassage(chunk_id=f"{start}", score=1, text=source[start:end], heading_path=[],
                            metadata={"start_offset": start, "end_offset": end})


def test_partial_evidence_recall_and_union_rank_are_measured_separately():
    source = "<!-- page 1 -->\nThông tin có ý nghĩa. Dữ liệu biểu diễn thông tin."
    case = make_case(evidence=[{"page": 1, "quote": "Thông tin có ý nghĩa."},
                              {"page": 1, "quote": "Dữ liệu biểu diễn thông tin."}])
    mapping = EvidenceResolver().resolve(case, source)
    start = source.index("Thông tin")
    cut = source.index("có ý")
    end = source.index(" Dữ liệu")
    result = RetrievalScorer().score(case, mapping, [passage(source, start, cut),
                                                     passage(source, cut, end)])
    assert result.evidence_recall_at_k == 0.5
    assert result.evidence_hit_at_k is True
    assert result.mrr_at_k == 0.5
    assert result.mapped_quote_count == 2


def test_same_quote_from_wrong_page_does_not_count_as_evidence():
    source = "<!-- page 1 -->\nThông tin có ý nghĩa.\n<!-- page 2 -->\nThông tin có ý nghĩa."
    case = make_case()
    mapping = EvidenceResolver().resolve(case, source)
    start = source.rindex("Thông tin")
    result = RetrievalScorer().score(case, mapping, [passage(source, start, len(source))])
    assert result.evidence_recall_at_k == 0
    assert result.page_hit_at_k is False


def test_page_only_proxy_and_unanswerable_have_no_quote_recall_denominator():
    source = "<!-- page 1 -->\nHai trạm trong hình."
    hit = passage(source, source.index("Hai trạm"), len(source))
    for case in [make_case(evidence=[{"page": 1, "figure_id": "F005", "note": "Hai trạm"}]),
                 make_case(type="unanswerable")]:
        result = RetrievalScorer().score(case, EvidenceResolver().resolve(case, source), [hit])
        assert result.evidence_recall_at_k is None
        assert result.evidence_hit_at_k is None
        assert result.mrr_at_k is None


def test_aggregate_excludes_unknown_scores_and_reports_groups_and_latency_samples():
    results = [
        {"case_id": "1", "state": "completed", "difficulty": "easy", "type": "fact",
         "needs_image": False, "hops": 1, "metrics": {"retrieval": {"evidence_recall_at_k": 0.5,
         "mapping_status": "mapped"}}, "timings": {"total_ms": 100}, "usage": None},
        {"case_id": "2", "state": "completed", "difficulty": "hard", "type": "figure",
         "needs_image": True, "hops": 2, "metrics": {"retrieval": {"evidence_recall_at_k": None,
         "mapping_status": "unmapped_figure"}}, "timings": {"total_ms": 300}, "usage": None},
        {"case_id": "3", "state": "failed", "difficulty": "hard", "type": "fact",
         "needs_image": False, "hops": 1, "metrics": {}, "timings": {}, "usage": None},
    ]
    result = aggregate(results)
    assert result["metrics"]["evidence_recall_at_k"] == {"mean": 0.5, "scored": 1}
    assert result["scored_case_ids"]["evidence_recall_at_k"] == ["1"]
    assert result["scored_case_ids"]["correctness"] == []
    assert result["counts"]["failed"] == 1
    assert result["counts"]["unmapped"] == 1
    assert result["groups"]["needs_image"]["true"]["count"] == 1
    assert result["latency_ms"] == {"p50": 100, "p95": 300, "sample_count": 2}
    assert result["usage"] is None


def test_usage_fields_missing_from_one_case_are_not_assumed_zero():
    results = [
        {"state": "completed", "metrics": {}, "timings": {}, "usage": {"total_tokens": 10, "prompt_tokens": 7}},
        {"state": "completed", "metrics": {}, "timings": {}, "usage": {"total_tokens": 20}},
    ]
    assert aggregate(results)["usage"] == {"total_tokens": 30}


def test_projected_table_does_not_credit_a_quote_in_an_omitted_column():
    source = "<!-- page 1 -->\n| A | B |\n| --- | --- |\n| visible | omitted |\n"
    case = make_case(evidence=[{"page": 1, "quote": "omitted"}])
    mapping = EvidenceResolver().resolve(case, source)
    start = source.index("| visible")
    metadata = {"provenance": {"horizontal_table_projection": True,
        "trace_column_range": [0, 0], "column_range": [0, 1],
        "source_spans": [{"start": start, "end": len(source)}]}}
    projected = RetrievedPassage(chunk_id="a", score=1, text="| A |\n| --- |\n| visible |",
                                  heading_path=[], metadata=metadata)
    result = RetrievalScorer().score(case, mapping, [projected])
    assert result.evidence_recall_at_k == 0
    assert result.mrr_at_k == 0
    included = RetrievedPassage(chunk_id="b", score=1, text="| B |\n| --- |\n| omitted |",
        heading_path=[], metadata={"provenance": {**metadata["provenance"], "column_range": [1, 2]}})
    result = RetrievalScorer().score(case, mapping, [projected, included])
    assert result.evidence_recall_at_k == 1
    assert result.mrr_at_k == 0.5


def test_oversized_projected_cells_keep_original_offsets_and_can_be_exported():
    from hashlib import sha256

    from packages.modules.ingestion.api.schemas import NormalizedDocumentRequest
    from tests.ingestion.test_markdown_structure_chunker import _chunk

    row = ["trace", "earlier", "skip", "excluded", "long " * 30, "five", "six", "last"]
    source = ("<!-- page 1 -->\n| " + " | ".join(f"H{i}" for i in range(8))
              + " |\n| " + " | ".join("---" for _ in row) + " |\n| " + " | ".join(row) + " |\n")
    chunks = _chunk(source, hard_max_tokens=25).chunks
    fragments = [c for c in chunks if c.provenance.get("oversized_table_row_fragment")]
    assert fragments
    for chunk in fragments:
        cells = [cell for cell in chunk.text.splitlines()[-1].split("|") if cell.strip()]
        assert len(cells) == 1
        assert source[chunk.start_offset:chunk.end_offset] == cells[0].strip()
    document = NormalizedDocumentRequest.model_validate({
        "format": "prepared-chunks-v1", "text": source,
        "source_hash": sha256(source.encode()).hexdigest(),
        "prepared_chunks": [{"text": c.text, "start_offset": c.start_offset,
            "end_offset": c.end_offset, "content_type": "table", "provenance": c.provenance,
            "title": "table", "summary": "table data", "keywords": ["table", "row", "column"]}
            for c in chunks]})
    assert len(document.prepared_chunks) == len(chunks)
