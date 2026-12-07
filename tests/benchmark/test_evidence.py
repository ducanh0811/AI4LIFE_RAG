from packages.modules.benchmark.domain import BenchmarkCase
from packages.modules.benchmark.evidence import EvidenceResolver


def make_case(**overrides):
    return BenchmarkCase.model_validate({
        "id": "Q1", "difficulty": "easy", "type": "fact", "needs_image": False,
        "hops": 1, "question": "Thông tin là gì?", "answer": "Một câu trả lời.",
        "key_facts": ["Một ý"], "evidence": [{"page": 1, "quote": "Thông tin có ý nghĩa."}],
        "pages": [1], "section": "1.1", **overrides,
    })


def test_quote_matches_only_the_requested_page_and_normalizes_nfc_whitespace():
    source = "<!-- page 1 -->\nThông tin  có\ný nghĩa.\n<!-- page 2 -->\nThông tin có ý nghĩa."
    result = EvidenceResolver().resolve(make_case(), source)
    assert result.status == "mapped" and result.mapped_quote_count == 1
    span = result.quotes[0].spans[0]
    assert span[1] < source.index("<!-- page 2 -->")
    assert source[span[0]:span[1]].startswith("Thông")


def test_accents_and_numbers_are_not_fuzzily_replaced():
    case = make_case(evidence=[{"page": 1, "quote": "Tốc độ 1.25 Mbit/s."}])
    source = "<!-- page 1 -->\nToc do 1.25 Mbit/s. Tốc độ 1.26 Mbit/s."
    result = EvidenceResolver().resolve(case, source)
    assert result.status == "unmapped" and result.mapped_quote_count == 0
    assert result.total_quote_count == 1


def test_quote_can_span_a_page_marker_without_losing_its_source_offsets():
    source = "<!-- page 1 -->\nThông tin có\n<!-- page 2 -->\ný nghĩa."
    result = EvidenceResolver().resolve(make_case(), source)
    assert result.mapped_quote_count == 1
    start, end = result.quotes[0].spans[0]
    assert "<!-- page 2 -->" in source[start:end]


def test_unknown_figure_is_explicit_and_unanswerable_nearest_quote_is_not_gold():
    figure = make_case(needs_image=True, evidence=[{"page": 1, "figure_id": "F005", "note": "Hai trạm"}])
    mapped = EvidenceResolver().resolve(figure, "<!-- page 1 -->\nHình hai trạm.")
    assert mapped.status == "unmapped_figure" and mapped.total_quote_count == 0
    unavailable = EvidenceResolver().resolve(make_case(type="unanswerable"),
                                             "<!-- page 1 -->\nThông tin có ý nghĩa.")
    assert unavailable.status == "unanswerable" and unavailable.quotes == ()
