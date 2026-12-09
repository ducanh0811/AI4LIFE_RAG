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
