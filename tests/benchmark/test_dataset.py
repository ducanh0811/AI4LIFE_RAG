import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from packages.modules.benchmark.dataset import DatasetRepository, development_split, select_cases
from packages.modules.benchmark.domain import BenchmarkCase, BenchmarkRunConfig, CaseFilters

FIXTURE = Path(__file__).parent / "fixtures/small.json"


def raw_cases():
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def test_repository_imports_immutable_versions_and_discovers_local_json(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    path = data / "benchmark.json"
    path.write_text(FIXTURE.read_text(encoding="utf-8"), encoding="utf-8")
    repo = DatasetRepository(data_root=data, artifacts_root=tmp_path / "artifacts")
    listing = repo.list()
    assert len(listing) == 1 and listing[0]["case_count"] == 3
    dataset = repo.read(listing[0]["id"])
    assert dataset.cases[1].needs_image is True
    path.write_text("[]", encoding="utf-8")
    assert repo.read(dataset.id).sha256 == dataset.sha256
    with pytest.raises(ValueError, match="dataset ID"):
        repo.read("../benchmark")


@pytest.mark.parametrize("change", [
    {"hops": True}, {"hops": 0}, {"needs_image": "false"}, {"question": "   "},
    {"pages": [0]}, {"unexpected": "field"}, {"evidence": [{"page": 1}]},
])
def test_invalid_case_fields_are_rejected_with_field_locations(change):
    with pytest.raises(ValidationError):
        BenchmarkCase.model_validate({**raw_cases()[0], **change})


def test_import_limits_and_duplicate_ids_are_explicit(tmp_path):
    repo = DatasetRepository(data_root=tmp_path, artifacts_root=tmp_path / "artifacts")
    case = raw_cases()[0]
    with pytest.raises(ValueError, match="duplicate.*Q1"):
        repo.import_cases("duplicates.json", [case, case])
    with pytest.raises(ValueError, match="1000"):
        repo.import_cases("large.json", [{**case, "id": str(i)} for i in range(1001)])
    with pytest.raises(ValueError, match="10 MiB"):
        repo.import_cases("huge.json", [{**case, "answer": "a" * (10 * 1024 * 1024)}])
    with pytest.raises(ValueError, match="at least one"):
        repo.import_cases("empty.json", [])


def test_external_symlink_is_not_a_discoverable_dataset(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    outside = tmp_path / "outside.json"
    outside.write_text(FIXTURE.read_text(encoding="utf-8"), encoding="utf-8")
    try:
        (data / "linked.json").symlink_to(outside)
    except OSError:
        pytest.skip("This Windows account cannot create symlinks")
    assert DatasetRepository(data_root=data, artifacts_root=tmp_path / "artifacts").list() == []


def test_real_dataset_counts_and_development_holdout_split(tmp_path):
    book = Path(__file__).resolve().parents[2] / "data/Benchmark-Mang-truyen-thong-cong-nghiep.json"
    if not book.exists():
        pytest.skip("Local reference dataset is not distributed with repository")
    repo = DatasetRepository(data_root=book.parent, artifacts_root=tmp_path)
    dataset = repo.import_cases(book.name, json.loads(book.read_text(encoding="utf-8")))
    assert len(dataset.cases) == 200
    assert sum(case.needs_image for case in dataset.cases) == 75
    assert sum(case.hops > 1 for case in dataset.cases) == 71
    assert sum(case.type == "unanswerable" for case in dataset.cases) == 8
    development, holdout = development_split(dataset.cases)
    assert (len(development), len(holdout)) == (40, 160)
    assert not set(development) & set(holdout)
    assert set(development) | set(holdout) == {case.id for case in dataset.cases}
    assert (development, holdout) == development_split(dataset.cases)
    assert {case.type for case in dataset.cases if case.id in development} == {case.type for case in dataset.cases}


def test_case_filters_are_frozen_before_run_and_unknown_ids_fail():
    cases = [BenchmarkCase.model_validate(case) for case in raw_cases()]
    assert [c.id for c in select_cases(cases, CaseFilters(needs_image=True))] == ["Q2"]
    assert [c.id for c in select_cases(cases, CaseFilters(case_ids=["Q3", "Q1"]))] == ["Q1", "Q3"]
    with pytest.raises(ValueError, match="Unknown case"):
        select_cases(cases, CaseFilters(case_ids=["missing"]))
    with pytest.raises(ValidationError):
        BenchmarkRunConfig(dataset_id="dataset", retrieval={"top_k": 10, "top_n": 5})


def test_corrupted_snapshot_cannot_keep_the_old_dataset_hash(tmp_path):
    repo = DatasetRepository(data_root=tmp_path, artifacts_root=tmp_path / "artifacts")
    dataset = repo.import_cases("benchmark.json", raw_cases())
    path = repo.root / f"{dataset.id}.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["cases"][0]["answer"] = "A changed answer"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="checksum"):
        repo.read(dataset.id)
