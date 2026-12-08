"""Atomic per-run inspection artifacts, independent of Redis job TTL."""

import json
import os
import re
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

_UNSET = object()


class IngestionArtifacts:
    def __init__(self, root: Path):
        self.root = Path(root)

    def _job(self, job: str, suffix: str):
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,100}", job):
            raise ValueError("Invalid ingestion job ID")
        return self.root / f"{job}.{suffix}.json"

    @staticmethod
    def _read(path):
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None

    def _write(self, path, payload):
        self.root.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + "." + uuid4().hex + ".tmp")
        try:
            temporary.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)

    def snapshot(self, job, text=None):
        path = self._job(job, "source")
        existing = self._read(path)
        if existing is not None:
            return existing["text"]
        if text is None:
            return None
        self._write(path, {"text": text})
        return text

    def input_document(self, job, payload=None):
        """Freeze prepared input too, so retry never drops its chunk boundaries."""
        path = self._job(job, "input")
        existing = self._read(path)
        if existing is not None or payload is None:
            return existing
        self._write(path, payload)
        return payload

    def result(self, job):
        return self._read(self._job(job, "result"))

    def current(self):
        return self._read(self.root / "current.json")

    def semantic(self, job, payload=None, *, include_source=True):
        path = self._job(job, "semantic")
        if payload is not None:
            self._write(path, payload)
        state = self._read(path)
        if state and include_source:
            state = {**state, **(self._read(self._job(job, "sentences")) or {})}
        return state

    def sentence_map(self, job, payload):
        path = self._job(job, "sentences")
        if not path.exists():
            self._write(path, payload)

    def require_ready(self, *, expected_job=_UNSET):
        current = self.current()
        if current and current["state"] != "ready":
            raise RuntimeError("Document index unavailable while ingestion is incomplete")
        job = current["ingestion_job_id"] if current else None
        if expected_job is not _UNSET and job != expected_job:
            raise RuntimeError("Document index unavailable because the document changed")
        return job

    def begin(self, job):
        self._write(self.root / "current.json", {"state": "indexing", "ingestion_job_id": job})

    def complete(self, job, result):
        self._write(
            self._job(job, "result"), {**result, "ingestion_job_id": job, "phase": "indexed"}
        )
        self._write(self.root / "current.json", {"state": "ready", "ingestion_job_id": job})

    def prepare(self, job, result):
        self._write(
            self._job(job, "result"), {**result, "ingestion_job_id": job, "phase": "chunked"}
        )

    @contextmanager
    def lock(self):
        """OS releases the lock on worker death; a stale file is harmless."""
        self.root.mkdir(parents=True, exist_ok=True)
        with (self.root / "ingestion.lock").open("a+b") as stream:
            if stream.tell() == 0:
                stream.write(b"0")
                stream.flush()
            stream.seek(0)
            try:
                if os.name == "nt":
                    import msvcrt

                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                raise RuntimeError("Another ingestion is already running") from exc
            try:
                yield
            finally:
                stream.seek(0)
                if os.name == "nt":
                    msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(stream, fcntl.LOCK_UN)
