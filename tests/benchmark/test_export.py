import csv
import io
import json

from packages.modules.benchmark.config import BenchmarkSettings
from packages.modules.benchmark.export import csv_chunks, json_chunks


def test_benchmark_artifacts_remain_inside_shared_volume(tmp_path):
    settings = BenchmarkSettings(_env_file=None, artifacts_dir=tmp_path / "artifacts")
    assert settings.root.is_relative_to(settings.artifacts_dir)


def test_exports_preserve_unicode_newlines_null_and_escape_formulas():
    row = {"case_id": "Q1", "state": "completed", "question": "  =SUM(1,2)",
           "answer": "Mạng\n<strong>nội dung</strong>", "gold": {"answer": "Đúng"},
           "usage": None, "metrics": {"qa": {"correctness": None}}}
    payload = json.loads("".join(json_chunks({"summary": {"usage": None}}, lambda: iter([row]))))
    assert payload["cases"] == [row]
    assert payload["summary"]["usage"] is None
    exported = "".join(csv_chunks(lambda: iter([row])))
    decoded = next(csv.DictReader(io.StringIO(exported.lstrip("\ufeff"))))
    assert decoded["question"] == "'  =SUM(1,2)"
    assert decoded["actual_answer"] == row["answer"]
    assert decoded["correctness"] == ""
