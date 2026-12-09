"""Streaming exports; generated strings cannot become spreadsheet formulas."""

import csv
import io
import json


def csv_cell(value):
    if value is None:
        return ""
    if isinstance(value, str) and value.lstrip(" \t\r\n").startswith(("=", "+", "-", "@")):
        return "'" + value
    return value


def json_chunks(header, cases):
    prefix = json.dumps(header, ensure_ascii=False)
    yield prefix[:-1] + ',"cases":['
    for index, case in enumerate(cases()):
        if index:
            yield ","
        yield json.dumps(case, ensure_ascii=False)
    yield "]}"


def csv_chunks(cases):
    columns = ["case_id", "state", "question", "expected_answer", "actual_answer", "difficulty",
               "type", "hops", "needs_image", "evidence_recall_at_k", "mrr_at_k", "page_hit_at_k",
               "correctness", "faithfulness", "lexical_key_fact_coverage", "citation_reference_validity",
               "answer_ms", "total_ms", "llm_calls", "agentic_branch", "error"]
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer)
    yield "\ufeff"
    writer.writerow(columns)
    yield buffer.getvalue()
    for case in cases():
        buffer.seek(0)
        buffer.truncate(0)
        metrics = {**case.get("metrics", {}).get("retrieval", {}), **case.get("metrics", {}).get("qa", {})}
        agentic = case.get("agentic") or {}
        values = {**case, **metrics, "expected_answer": case.get("gold", {}).get("answer"),
                  "actual_answer": case.get("answer"),
                  "answer_ms": case.get("timings", {}).get("answer_ms"),
                  "total_ms": case.get("timings", {}).get("total_ms"),
                  "llm_calls": agentic.get("llm_calls"),
                  "agentic_branch": agentic.get("branch"),
                  "error": json.dumps(case["error"], ensure_ascii=False) if case.get("error") else ""}
        writer.writerow(csv_cell(values.get(column)) for column in columns)
        yield buffer.getvalue()
