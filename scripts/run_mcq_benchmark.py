"""Run the 200-case MCQ benchmark against the live 1-step Agentic RAG API.

Usage:
    python scripts/run_mcq_benchmark.py
    python scripts/run_mcq_benchmark.py --api-url http://127.0.0.1:8020/v1/chat/agentic --workers 3
    python scripts/run_mcq_benchmark.py --case-ids A001,B037 --no-resume
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import statistics
import time
from collections import defaultdict
from pathlib import Path

import httpx

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET = REPO_ROOT / "docs" / "Benchmark-Mang-truyen-thong-cong-nghiep-MCQ.json"
DEFAULT_OUTPUT = REPO_ROOT / "docs" / "benchmark-mcq-200-results.local.json"
DEFAULT_API_URL = "http://127.0.0.1:8020/v1/chat/agentic"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the 200-case MCQ benchmark against /v1/chat/agentic (1-step integrated MCQ)."
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET, help="Path to MCQ JSON dataset.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Path to save results JSON.")
    parser.add_argument("--api-url", default=DEFAULT_API_URL, help="Live Agentic RAG endpoint URL.")
    parser.add_argument("--top-k", type=int, default=7, help="Retrieval top_k (default: 7).")
    parser.add_argument("--workers", type=int, default=3, help="Concurrent worker threads (default: 3).")
    parser.add_argument("--timeout", type=float, default=120.0, help="Per-request timeout in seconds.")
    parser.add_argument("--case-ids", default="", help="Optional comma-separated case IDs (e.g. A001,B037).")
    parser.add_argument("--limit", type=int, default=0, help="Optional max number of cases to run.")
    parser.add_argument("--no-resume", action="store_true", help="Ignore existing partial checkpoint.")
    return parser.parse_args()


def _percentile(values: list[float], p: float) -> float:
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((p / 100.0) * (len(ordered) - 1)))))
    return ordered[idx]


def run_one(client: httpx.Client, *, api_url: str, top_k: int, timeout: float, case: dict) -> dict:
    rag_data = None
    last_err = None
    for attempt in range(4):
        try:
            response = client.post(
                api_url,
                json={
                    "message": case["question"],
                    "options": case["options"],
                    "top_k": top_k,
                },
                timeout=timeout,
            )
            if response.status_code in (429, 500, 502, 503, 504):
                last_err = f"HTTP {response.status_code}"
                time.sleep(2.0 * (attempt + 1))
                continue
            response.raise_for_status()
            rag_data = response.json()
            break
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            time.sleep(2.0 * (attempt + 1))

    if rag_data is None:
        return {
            "id": case["id"],
            "difficulty": case["difficulty"],
            "type": case["type"],
            "needs_image": case["needs_image"],
            "hops": case["hops"],
            "state": "failed",
            "error": last_err,
            "correct": None,
        }

    choice = rag_data.get("selected_option")
    perf = rag_data.get("performance") or {}
    rag_ms = perf.get("total_ms")
    stages = perf.get("stages") or []
    retrieval_ms = sum(
        float(s.get("duration_ms", 0.0))
        for s in stages
        if isinstance(s, dict) and s.get("name") == "retrieval"
    )
    context_items = rag_data.get("context") or []
    gold_pages = sorted({int(p) for p in (case.get("pages") or []) if isinstance(p, int)})
    chunk_page_sets: list[set[int]] = []
    retrieved_pages_ordered: list[int] = []
    seen_pages: set[int] = set()
    for item in context_items:
        ps = {int(p) for p in (item.get("pages") or []) if isinstance(p, int)}
        chunk_page_sets.append(ps)
        for p in sorted(ps):
            if p not in seen_pages:
                seen_pages.add(p)
                retrieved_pages_ordered.append(p)

    retrieval_hit: int | None = None
    retrieval_recall: float | None = None
    retrieval_mrr: float | None = None
    if gold_pages and case.get("type") != "unanswerable":
        gold_set = set(gold_pages)
        matched = gold_set & seen_pages
        retrieval_hit = 1 if matched else 0
        retrieval_recall = round(len(matched) / len(gold_set), 4)
        mrr = 0.0
        for rank, ps in enumerate(chunk_page_sets, start=1):
            if ps & gold_set:
                mrr = 1.0 / rank
                break
        retrieval_mrr = round(mrr, 4)

    is_correct = choice == case["correct_option"]
    return {
        "id": case["id"],
        "difficulty": case["difficulty"],
        "type": case["type"],
        "needs_image": case["needs_image"],
        "hops": case["hops"],
        "state": "completed" if choice in {"A", "B", "C", "D"} else "no_choice",
        "choice": choice,
        "correct_option": case["correct_option"],
        "correct": 1 if is_correct else 0,
        "rag_answer": rag_data.get("answer", ""),
        "branch": rag_data.get("agentic_branch", "direct_answer"),
        "llm_calls": rag_data.get("llm_calls", 1),
        "followups": rag_data.get("followups", []),
        "total_ms": round(rag_ms, 2) if rag_ms is not None else None,
        "retrieval_ms": round(retrieval_ms, 2) if stages else None,
        "retrieval_chunks": len(context_items),
        "gold_pages": gold_pages,
        "retrieved_pages": retrieved_pages_ordered,
        "retrieval_hit": retrieval_hit,
        "retrieval_recall": retrieval_recall,
        "retrieval_mrr": retrieval_mrr,
    }


def print_summary(ordered: list[dict]) -> None:
    completed = [r for r in ordered if r["state"] != "failed"]
    failed = len(ordered) - len(completed)
    no_choice = sum(1 for r in ordered if r["state"] == "no_choice")
    correct = sum(r["correct"] for r in completed)
    acc = (correct / len(completed) * 100.0) if completed else 0.0
    latencies = [r["total_ms"] for r in completed if r.get("total_ms") is not None]

    print("\n=== MCQ BENCHMARK SUMMARY ===")
    print(f"Total: {len(ordered)} | Completed: {len(completed)} | Failed: {failed} | No-choice: {no_choice}")
    print(f"Accuracy: {correct}/{len(completed)} ({acc:.2f}%)")
    if latencies:
        print(
            f"Latency: p50={_percentile(latencies, 50):.0f}ms "
            f"p95={_percentile(latencies, 95):.0f}ms "
            f"mean={statistics.mean(latencies):.0f}ms "
            f"max={max(latencies):.0f}ms"
        )

    ret_items = [r for r in completed if r.get("retrieval_hit") is not None]
    if ret_items:
        hit_rate = sum(r["retrieval_hit"] for r in ret_items) / len(ret_items) * 100.0
        recall_avg = statistics.mean(r["retrieval_recall"] for r in ret_items) * 100.0
        mrr_avg = statistics.mean(r["retrieval_mrr"] for r in ret_items) * 100.0
        ret_ms = [r["retrieval_ms"] for r in completed if r.get("retrieval_ms") is not None]
        print(f"\n=== RETRIEVAL SUMMARY (n={len(ret_items)} answerable cases) ===")
        print(f"Page Hit Rate: {hit_rate:.2f}% | Page Recall: {recall_avg:.2f}% | MRR: {mrr_avg:.2f}%")
        if ret_ms:
            print(
                f"Retrieval Latency: p50={_percentile(ret_ms, 50):.0f}ms "
                f"p95={_percentile(ret_ms, 95):.0f}ms "
                f"mean={statistics.mean(ret_ms):.0f}ms"
            )

    for key in ("difficulty", "needs_image", "type"):
        print(f"\nBy {key}:")
        groups: dict[object, list[dict]] = defaultdict(list)
        for r in completed:
            groups[r[key]].append(r)
        for k in sorted(groups.keys(), key=str):
            xs = groups[k]
            c = sum(x["correct"] for x in xs)
            rxs = [x for x in xs if x.get("retrieval_hit") is not None]
            if rxs:
                hr = sum(x["retrieval_hit"] for x in rxs) / len(rxs) * 100.0
                rc = statistics.mean(x["retrieval_recall"] for x in rxs) * 100.0
                print(
                    f"  {str(k):14s}: {c:3d}/{len(xs):<3d} ({c / len(xs) * 100.0:6.2f}%) "
                    f"| Ret Hit={hr:6.2f}% Recall={rc:6.2f}%"
                )
            else:
                print(f"  {str(k):14s}: {c:3d}/{len(xs):<3d} ({c / len(xs) * 100.0:6.2f}%)")


def main() -> None:
    args = parse_args()
    cases = json.loads(args.dataset.read_text(encoding="utf-8"))
    if args.case_ids.strip():
        wanted = {cid.strip() for cid in args.case_ids.split(",") if cid.strip()}
        cases = [c for c in cases if c["id"] in wanted]
    if args.limit > 0:
        cases = cases[: args.limit]
    if not cases:
        raise SystemExit("No benchmark cases matched the provided filters.")

    partial_path = args.output.with_suffix(".partial.json")
    results: dict[str, dict] = {}
    if not args.no_resume and partial_path.exists():
        for item in json.loads(partial_path.read_text(encoding="utf-8")):
            if item.get("state") == "completed":
                results[item["id"]] = item
        print(f"Resumed {len(results)} completed items from {partial_path}", flush=True)

    pending = [c for c in cases if c["id"] not in results]
    with httpx.Client() as client:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futures = {
                pool.submit(
                    run_one,
                    client,
                    api_url=args.api_url,
                    top_k=args.top_k,
                    timeout=args.timeout,
                    case=case,
                ): case["id"]
                for case in pending
            }
            done = len(results)
            for fut in concurrent.futures.as_completed(futures):
                item = fut.result()
                results[item["id"]] = item
                done += 1
                if done % 20 == 0 or done == len(cases):
                    ordered_p = [results[c["id"]] for c in cases if c["id"] in results]
                    args.output.parent.mkdir(parents=True, exist_ok=True)
                    partial_path.write_text(
                        json.dumps(ordered_p, ensure_ascii=False, indent=1),
                        encoding="utf-8",
                    )
                    comp = [x for x in ordered_p if x["state"] != "failed"]
                    acc = (sum(x["correct"] for x in comp) / len(comp) * 100.0) if comp else 0.0
                    no_ch = sum(1 for x in ordered_p if x["state"] == "no_choice")
                    print(
                        f"[{done}/{len(cases)}] completed={len(comp)} no_choice={no_ch} acc={acc:.2f}%",
                        flush=True,
                    )

    ordered = [results[c["id"]] for c in cases]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(ordered, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    partial_path.unlink(missing_ok=True)
    print(f"Saved results to {args.output}", flush=True)
    print_summary(ordered)


if __name__ == "__main__":
    main()
