"""LLM-graded retrieval and QA benchmark metrics aggregation."""

from collections import defaultdict
from math import ceil, isfinite

METRIC_VERSION = "llm-judge-v1"

METRICS = (
    "context_recall",
    "context_precision",
    "context_hit",
    "mrr_at_k",
    "correctness",
    "faithfulness",
    "correct_abstention",
    "false_abstention",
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
    return {
        key: {
            "mean": sum(collected[key]) / len(collected[key]) if collected[key] else None,
            "scored": len(collected[key]),
        }
        for key in METRICS
    }


def aggregate(case_results) -> dict:
    results = [r.model_dump(mode="json") if hasattr(r, "model_dump") else r for r in case_results]
    grouped = {key: defaultdict(list) for key in ("difficulty", "type", "needs_image", "hops")}
    for result in results:
        for key in grouped:
            value = str(result.get(key, "unknown")).lower() if key == "needs_image" else str(result.get(key, "unknown"))
            grouped[key][value].append(result)
    latency = sorted(
        r["timings"]["total_ms"]
        for r in results
        if isinstance(r.get("timings", {}).get("total_ms"), (int, float))
        and isfinite(r["timings"]["total_ms"])
        and r["timings"]["total_ms"] >= 0
    )
    usage = None
    if results and all(isinstance(r.get("usage"), dict) for r in results):
        keys = set.intersection(*(set(r["usage"]) for r in results))
        usage = {key: sum(r["usage"][key] for r in results) for key in keys} or None
    return {
        "metric_version": METRIC_VERSION,
        "scored_case_ids": {
            key: sorted(
                r["case_id"]
                for r in results
                if any(
                    isinstance(group, dict)
                    and isinstance(group.get(key), (int, float))
                    and isfinite(group[key])
                    for group in r.get("metrics", {}).values()
                )
            )
            for key in METRICS
        },
        "counts": {
            "total": len(results),
            "completed": sum(r["state"] == "completed" for r in results),
            "failed": sum(r["state"] == "failed" for r in results),
            "skipped": sum(r["state"] == "skipped" for r in results),
        },
        "metrics": _metrics(results),
        "groups": {
            key: {
                value: {"count": len(items), "metrics": _metrics(items)}
                for value, items in values.items()
            }
            for key, values in grouped.items()
        },
        "latency_ms": {
            "p50": latency[ceil(len(latency) * 0.5) - 1] if latency else None,
            "p95": latency[ceil(len(latency) * 0.95) - 1] if latency else None,
            "sample_count": len(latency),
        },
        "usage": usage,
    }
