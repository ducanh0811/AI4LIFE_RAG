"""Evidence metrics with explicit denominators; page/lexical matches are proxies."""

from collections import defaultdict
from dataclasses import asdict, dataclass
from math import ceil, isfinite

from packages.modules.benchmark.evidence import normalize_text

METRIC_VERSION = "source-evidence-v1"


@dataclass(frozen=True)
class RetrievalMetrics:
    evidence_recall_at_k: float | None
    evidence_hit_at_k: bool | None
    mrr_at_k: float | None
    page_hit_at_k: bool | None
    mapped_quote_count: int
    total_quote_count: int
    mapping_status: str
    k: int

    def as_dict(self):
        return asdict(self)


def _source_spans(passage, mapped):
    metadata = passage.metadata
    provenance = metadata.get("provenance") or {}
    projected = provenance.get("source_spans")
    spans = []
    if isinstance(projected, list) and projected:
        for item in projected:
            if not isinstance(item, dict):
                continue
            start = item.get("start_offset", item.get("start", item.get("source_start")))
            end = item.get("end_offset", item.get("end", item.get("source_end")))
            if type(start) is int and type(end) is int and 0 <= start < end <= len(mapped.text):
                spans.append((start, end))
        return spans
    start, end = metadata.get("start_offset"), metadata.get("end_offset")
    if type(start) is int and type(end) is int and 0 <= start < end <= len(mapped.text):
        return [(start, end)]
    found = mapped.find(passage.text)
    pages = metadata.get("pages") or []
    if pages:
        found = tuple((a, b) for a, b in found if any(
            p in pages and low <= a < high for p, low, high in mapped.page_spans
        ))
    return list(found) if pages or len(found) == 1 else []


def _merged(spans, source):
    result = []
    for start, end in sorted(spans):
        if result and (start <= result[-1][1]
                       or not normalize_text(source[result[-1][1]:start])):
            result[-1] = (result[-1][0], max(end, result[-1][1]))
        else:
            result.append((start, end))
    return result


class RetrievalScorer:
    def score(self, case, mapping, passages, *, top_k=None) -> RetrievalMetrics:
        spans = []
        rank_first_hit = None
        covered = 0
        for rank, passage in enumerate(passages, 1):
            spans.extend(_source_spans(passage, mapping.source))
            union = _merged(spans, mapping.source.text)
            covered = sum(any(a <= start and end <= b for a, b in union
                              for start, end in quote.spans) for quote in mapping.quotes)
            if covered and rank_first_hit is None:
                rank_first_hit = rank
        pages = set()
        for start, end in spans:
            pages.update(page for page, a, b in mapping.source.page_spans if start < b and end > a)
        for passage in passages:
            if not _source_spans(passage, mapping.source):
                pages.update(p for p in passage.metadata.get("pages", []) if type(p) is int)
        applicable = mapping.mapped_quote_count > 0 and case.type != "unanswerable"
        requested_pages = set(case.pages) or {evidence.page for evidence in case.evidence}
        return RetrievalMetrics(
            covered / mapping.mapped_quote_count if applicable else None,
            bool(covered) if applicable else None,
            1 / rank_first_hit if rank_first_hit else (0.0 if applicable else None),
            bool(pages & requested_pages) if requested_pages and case.type != "unanswerable" else None,
            mapping.mapped_quote_count, mapping.total_quote_count, mapping.status,
            len(passages) if top_k is None else top_k,
        )


METRICS = (
    "evidence_recall_at_k", "evidence_hit_at_k", "mrr_at_k", "page_hit_at_k",
    "correctness", "faithfulness", "lexical_key_fact_coverage",
    "citation_reference_validity", "correct_abstention", "false_abstention",
)


def _metrics(results):
    collected = defaultdict(list)
    for result in results:
        for group in result.get("metrics", {}).values():
            if not isinstance(group, dict):
                continue
            for key, value in group.items():
                if key in METRICS and isinstance(value, (int, float)) and isfinite(value):
                    collected[key].append(float(value))
    return {key: {"mean": sum(collected[key]) / len(collected[key]) if collected[key] else None,
                  "scored": len(collected[key])} for key in METRICS}


def aggregate(case_results) -> dict:
    results = [r.model_dump(mode="json") if hasattr(r, "model_dump") else r for r in case_results]
    grouped = {key: defaultdict(list) for key in ("difficulty", "type", "needs_image", "hops")}
    for result in results:
        for key in grouped:
            value = str(result.get(key, "unknown")).lower() if key == "needs_image" else str(result.get(key, "unknown"))
            grouped[key][value].append(result)
    latency = sorted(r["timings"]["total_ms"] for r in results
                     if isinstance(r.get("timings", {}).get("total_ms"), (int, float))
                     and isfinite(r["timings"]["total_ms"]) and r["timings"]["total_ms"] >= 0)
    usage = None
    if results and all(isinstance(r.get("usage"), dict) for r in results):
        keys = set.intersection(*(set(r["usage"]) for r in results))
        usage = {key: sum(r["usage"][key] for r in results) for key in keys} or None
    return {
        "metric_version": METRIC_VERSION,
        "counts": {
            "total": len(results),
            "completed": sum(r["state"] == "completed" for r in results),
            "failed": sum(r["state"] == "failed" for r in results),
            "skipped": sum(r["state"] == "skipped" for r in results),
            "unmapped": sum(r.get("metrics", {}).get("retrieval", {}).get("mapping_status")
                            in {"unmapped", "unmapped_figure", "partially_mapped"} for r in results),
        },
        "metrics": _metrics(results),
        "groups": {key: {value: {"count": len(items), "metrics": _metrics(items)}
                         for value, items in values.items()} for key, values in grouped.items()},
        "latency_ms": {"p50": latency[ceil(len(latency) * 0.5) - 1] if latency else None,
                       "p95": latency[ceil(len(latency) * 0.95) - 1] if latency else None,
                       "sample_count": len(latency)},
        "usage": usage,
    }
