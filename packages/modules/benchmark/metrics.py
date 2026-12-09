"""Evidence metrics with explicit denominators; page/lexical matches are proxies."""

from collections import defaultdict
from dataclasses import asdict, dataclass
from math import ceil, isfinite

from packages.modules.benchmark.evidence import normalize_text

METRIC_VERSION = "source-evidence-v2"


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


def _projected_cells(text, start, end, provenance):
    """A projected row covers only its retained columns, not the whole row."""
    columns = set()
    for name in ("trace_column_range", "column_range"):
        bounds = provenance.get(name)
        if (isinstance(bounds, list) and len(bounds) == 2
                and all(type(value) is int for value in bounds) and 0 <= bounds[0] <= bounds[1]):
            columns.update(range(*bounds))
    result = []
    cursor = start
    for line in text[start:end].splitlines(keepends=True):
        row = line.rstrip("\r\n")
        low, high = len(row) - len(row.lstrip()), len(row.rstrip())
        pipes, escaped = [], False
        for index in range(low, high):
            character = row[index]
            if character == "|" and not escaped:
                pipes.append(index)
            escaped = character == "\\" and not escaped
        bounds = [low - 1, *pipes, high]
        if pipes and pipes[0] == low:
            bounds.pop(0)
        if pipes and pipes[-1] == high - 1:
            bounds.pop()
        for column, (left, right) in enumerate(zip(bounds, bounds[1:])):
            if column in columns:
                result.append((cursor + max(low, left), cursor + min(high, right + 1)))
        cursor += len(line)
    return [(a, b) for a, b in result if a < b]


def _source_spans(passage, mapped):
    metadata = passage.metadata
    provenance = metadata.get("provenance") or {}
    projected = provenance.get("source_spans")
    spans = []
    if provenance.get("oversized_table_row_fragment"):
        start, end = provenance.get("source_start"), provenance.get("source_end")
        if type(start) is int and type(end) is int and 0 <= start < end <= len(mapped.text):
            return [(start, end)]
    if isinstance(projected, list) and projected:
        for item in projected:
            if not isinstance(item, dict):
                continue
            start = item.get("start_offset", item.get("start", item.get("source_start")))
            end = item.get("end_offset", item.get("end", item.get("source_end")))
            if type(start) is int and type(end) is int and 0 <= start < end <= len(mapped.text):
                spans.extend(_projected_cells(mapped.text, start, end, provenance)
                             if provenance.get("horizontal_table_projection") else [(start, end)])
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
    branch_groups: dict[str, list[dict]] = defaultdict(list)
    llm_call_values: list[int] = []
    llm_call_dist: dict[str, int] = defaultdict(int)
    answer_latencies: list[float] = []
    slow_candidates: list[dict] = []
    for result in results:
        for key in grouped:
            value = str(result.get(key, "unknown")).lower() if key == "needs_image" else str(result.get(key, "unknown"))
            grouped[key][value].append(result)
        agentic = result.get("agentic") or {}
        if agentic.get("branch"):
            branch_groups[str(agentic["branch"])].append(result)
        if isinstance(agentic.get("llm_calls"), int):
            calls = agentic["llm_calls"]
            llm_call_values.append(calls)
            llm_call_dist[str(calls)] += 1
        ans_ms = result.get("timings", {}).get("answer_ms")
        if isinstance(ans_ms, (int, float)) and isfinite(ans_ms) and ans_ms >= 0:
            answer_latencies.append(float(ans_ms))
            slow_candidates.append({
                "case_id": result.get("case_id"),
                "type": result.get("type"),
                "difficulty": result.get("difficulty"),
                "answer_ms": round(float(ans_ms), 2),
                "total_ms": result.get("timings", {}).get("total_ms"),
                "llm_calls": agentic.get("llm_calls"),
                "branch": agentic.get("branch"),
            })
    answer_latencies.sort()
    slowest_cases = sorted(slow_candidates, key=lambda item: item["answer_ms"], reverse=True)[:10]
    latency = sorted(r["timings"]["total_ms"] for r in results
                     if isinstance(r.get("timings", {}).get("total_ms"), (int, float))
                     and isfinite(r["timings"]["total_ms"]) and r["timings"]["total_ms"] >= 0)
    usage = None
    if results and all(isinstance(r.get("usage"), dict) for r in results):
        keys = set.intersection(*(set(r["usage"]) for r in results))
        usage = {key: sum(r["usage"][key] for r in results) for key in keys} or None
    groups_summary = {
        key: {value: {"count": len(items), "metrics": _metrics(items)}
              for value, items in values.items()}
        for key, values in grouped.items()
    }
    if branch_groups:
        groups_summary["branch"] = {
            branch: {
                "count": len(items),
                "mean_answer_ms": (
                    round(
                        sum(
                            i["timings"]["answer_ms"]
                            for i in items
                            if isinstance(i.get("timings", {}).get("answer_ms"), (int, float))
                        )
                        / max(
                            1,
                            sum(
                                1
                                for i in items
                                if isinstance(i.get("timings", {}).get("answer_ms"), (int, float))
                            ),
                        ),
                        2,
                    )
                ),
                "metrics": _metrics(items),
            }
            for branch, items in sorted(branch_groups.items())
        }
    return {
        "metric_version": METRIC_VERSION,
        "scored_case_ids": {
            key: sorted(r["case_id"] for r in results if any(
                isinstance(group, dict) and isinstance(group.get(key), (int, float))
                and isfinite(group[key]) for group in r.get("metrics", {}).values()))
            for key in METRICS
        },
        "counts": {
            "total": len(results),
            "completed": sum(r["state"] == "completed" for r in results),
            "failed": sum(r["state"] == "failed" for r in results),
            "skipped": sum(r["state"] == "skipped" for r in results),
            "unmapped": sum(r.get("metrics", {}).get("retrieval", {}).get("mapping_status")
                            in {"unmapped", "unmapped_figure", "partially_mapped"} for r in results),
        },
        "metrics": _metrics(results),
        "groups": groups_summary,
        "latency_ms": {"p50": latency[ceil(len(latency) * 0.5) - 1] if latency else None,
                       "p95": latency[ceil(len(latency) * 0.95) - 1] if latency else None,
                       "sample_count": len(latency)},
        "answer_latency_ms": {
            "min": answer_latencies[0] if answer_latencies else None,
            "mean": round(sum(answer_latencies) / len(answer_latencies), 2) if answer_latencies else None,
            "p50": answer_latencies[ceil(len(answer_latencies) * 0.5) - 1] if answer_latencies else None,
            "p95": answer_latencies[ceil(len(answer_latencies) * 0.95) - 1] if answer_latencies else None,
            "max": answer_latencies[-1] if answer_latencies else None,
            "sample_count": len(answer_latencies),
        },
        "llm_calls": {
            "total": sum(llm_call_values),
            "mean": round(sum(llm_call_values) / len(llm_call_values), 2) if llm_call_values else None,
            "distribution": dict(sorted(llm_call_dist.items())),
        } if llm_call_values else None,
        "slowest_cases": slowest_cases,
        "usage": usage,
    }
