"""Local discovery and immutable imports, addressed only by opaque dataset IDs."""

import json
import os
import re
from collections import defaultdict
from hashlib import sha256
from math import floor
from pathlib import Path
from uuid import uuid4

from pydantic import TypeAdapter

from packages.modules.benchmark.domain import BenchmarkCase, BenchmarkDataset, CaseFilters

MAX_BYTES = 10 * 1024 * 1024
MAX_CASES = 1000


def _canonical(cases):
    return json.dumps([case.model_dump(mode="json") for case in cases],
                      ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


class DatasetRepository:
    def __init__(self, *, data_root: Path, artifacts_root: Path):
        self.data_root = Path(data_root).resolve()
        self.root = Path(artifacts_root) / "datasets"

    def import_cases(self, name: str, cases: list[dict]) -> BenchmarkDataset:
        encoded = json.dumps(cases, ensure_ascii=False, sort_keys=True).encode("utf-8")
        if len(encoded) > MAX_BYTES:
            raise ValueError("Benchmark exceeds 10 MiB")
        if not isinstance(cases, list) or not cases:
            raise ValueError("Benchmark must contain at least one case")
        if len(cases) > MAX_CASES:
            raise ValueError("Benchmark exceeds 1000 cases")
        validated = TypeAdapter(list[BenchmarkCase]).validate_python(cases)
        seen = set()
        for case in validated:
            if case.id in seen:
                raise ValueError(f"Benchmark contains duplicate case ID {case.id}")
            seen.add(case.id)
        canonical = _canonical(validated)
        digest = sha256(canonical).hexdigest()
        dataset_id = sha256(name.encode() + b"\0" + canonical).hexdigest()
        dataset = BenchmarkDataset(id=dataset_id, name=name, sha256=digest, cases=validated)
        path = self.root / f"{dataset_id}.json"
        if not path.exists():
            self.root.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(f".{uuid4().hex}.tmp")
            try:
                temporary.write_text(dataset.model_dump_json(), encoding="utf-8")
                os.replace(temporary, path)
            finally:
                temporary.unlink(missing_ok=True)
        return self.read(dataset_id)

    def read(self, dataset_id: str) -> BenchmarkDataset:
        if not re.fullmatch(r"[0-9a-f]{64}", dataset_id):
            raise ValueError("Invalid dataset ID")
        path = self.root / f"{dataset_id}.json"
        dataset = BenchmarkDataset.model_validate_json(path.read_text(encoding="utf-8"))
        canonical = _canonical(dataset.cases)
        expected_id = sha256(dataset.name.encode() + b"\0" + canonical).hexdigest()
        if dataset.id != dataset_id or dataset.sha256 != sha256(canonical).hexdigest() or expected_id != dataset_id:
            raise ValueError("Dataset snapshot checksum mismatch")
        return dataset

    def list(self) -> list[dict]:
        entries = []
        known = set()
        for path in sorted(self.data_root.rglob("*")):
            if not path.is_file() or path.suffix.lower() != ".json":
                continue
            if not path.resolve().is_relative_to(self.data_root):
                continue
            name = path.relative_to(self.data_root).as_posix()
            try:
                if path.stat().st_size > MAX_BYTES:
                    raise ValueError("Benchmark exceeds 10 MiB")
                payload = json.loads(path.read_text(encoding="utf-8-sig"))
                if isinstance(payload, dict) and payload.get("format") == "prepared-chunks-v1":
                    continue
                dataset = self.import_cases(name, payload)
            except (ValueError, TypeError, UnicodeDecodeError) as error:
                entries.append({"id": None, "name": name, "case_count": None,
                                "valid": False, "error": str(error)[:600]})
                continue
            entries.append(self._summary(dataset))
            known.add(dataset.id)
        if self.root.exists():
            for path in sorted(self.root.glob("*.json")):
                if path.stem not in known and re.fullmatch(r"[0-9a-f]{64}", path.stem):
                    try:
                        entries.append(self._summary(self.read(path.stem)))
                    except ValueError as error:
                        entries.append({"id": path.stem, "name": "Invalid saved dataset",
                                        "valid": False, "error": str(error)[:600], "case_count": None})
        return entries

    @staticmethod
    def _summary(dataset):
        return {"id": dataset.id, "name": dataset.name, "sha256": dataset.sha256,
                "case_count": len(dataset.cases), "valid": True,
                "needs_image_count": sum(case.needs_image for case in dataset.cases),
                "unanswerable_count": sum(case.type == "unanswerable" for case in dataset.cases)}


def development_split(cases: list[BenchmarkCase], *, seed: int = 20261207):
    """Deterministic stratified 40-case development set; remainder stays holdout."""
    groups = defaultdict(list)
    for case in cases:
        groups[case.type].append(case)
    size = min(40, len(cases))
    if not groups:
        return [], []
    keys = sorted(groups)
    allocation = {key: 1 if index < size else 0 for index, key in enumerate(keys)}
    remaining = size - sum(allocation.values())
    capacity = sum(len(groups[key]) - allocation[key] for key in keys)
    weights = {key: (len(groups[key]) - allocation[key]) * remaining / capacity
               if capacity else 0 for key in keys}
    for key in keys:
        allocation[key] += floor(weights[key])
    for key in sorted(keys, key=lambda k: (-(weights[k] % 1), k)):
        if sum(allocation.values()) == size:
            break
        if allocation[key] < len(groups[key]):
            allocation[key] += 1
    selected = set()
    for key in keys:
        ordered = sorted(groups[key], key=lambda case: sha256(f"{seed}:{case.id}".encode()).digest())
        selected.update(case.id for case in ordered[:allocation[key]])
    return ([case.id for case in cases if case.id in selected],
            [case.id for case in cases if case.id not in selected])


def select_cases(cases: list[BenchmarkCase], filters: CaseFilters):
    unknown = set(filters.case_ids) - {case.id for case in cases}
    if unknown:
        raise ValueError("Unknown case IDs: " + ", ".join(sorted(unknown)))
    partition = None
    if filters.partition != "full":
        development, holdout = development_split(cases)
        partition = set(development if filters.partition == "development" else holdout)
    result = [case for case in cases if (
        (not filters.case_ids or case.id in filters.case_ids)
        and (not filters.difficulty or case.difficulty in filters.difficulty)
        and (not filters.types or case.type in filters.types)
        and (filters.needs_image is None or case.needs_image == filters.needs_image)
        and (filters.min_hops is None or case.hops >= filters.min_hops)
        and (filters.max_hops is None or case.hops <= filters.max_hops)
        and (partition is None or case.id in partition)
    )]
    return result[:filters.limit] if filters.limit is not None else result
