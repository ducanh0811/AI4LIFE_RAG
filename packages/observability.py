"""Bounded operational telemetry. Never retains questions, answers or credentials."""

from __future__ import annotations

import copy
import math
import threading
import time
from collections import deque
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from uuid import uuid4

_current: ContextVar[Trace | None] = ContextVar("workflow_trace", default=None)


class Trace:
    def __init__(self, kind):
        self.trace_id = uuid4().hex
        self.kind = kind
        self.started_at = datetime.now(timezone.utc).isoformat()
        self.started = time.perf_counter()
        self.steps = []
        self.values = {}
        self.status = "ok"
        self.error_type = None
        self.total_ms = 0

    def export(self):
        return copy.deepcopy(
            {
                "trace_id": self.trace_id,
                "kind": self.kind,
                "started_at": self.started_at,
                "total_ms": self.total_ms,
                "status": self.status,
                "error_type": self.error_type,
                "steps": self.steps,
                "usage": self.values.get("usage"),
                "counts": {k: v for k, v in self.values.items() if k != "usage"},
                **({
                    "answer_ms": next(
                        (step["duration_ms"] for step in self.steps if step["name"] == "answering"),
                        None,
                    ),
                    "ocr_ms": sum(
                        step["duration_ms"] or 0 for step in self.steps if step["name"] == "ocr"
                    ),
                } if self.kind == "chat" else {}),
            }
        )


@contextmanager
def stage(name):
    trace = _current.get()
    if trace is None:
        yield
        return
    started = time.perf_counter()
    step = {
        "name": name,
        "offset_ms": round((started - trace.started) * 1000, 3),
        "status": "ok",
        "duration_ms": None,
    }
    trace.steps.append(step)
    try:
        yield
    except BaseException:
        step["status"] = "error"
        raise
    finally:
        step["duration_ms"] = round((time.perf_counter() - started) * 1000, 3)


def note(name, value):
    trace = _current.get()
    if trace is None:
        return
    if name == "usage" and isinstance(value, dict):
        fields = ("prompt_tokens", "completion_tokens", "total_tokens")
        cleaned = {
            key: value[key] for key in fields if type(value.get(key)) is int and value[key] >= 0
        }
        if cleaned:
            trace.values[name] = cleaned
    elif name in {
        "search_hits",
        "returned_chunks",
        "context_chars",
    } and isinstance(value, (int, float, bool)):
        trace.values[name] = value


class TelemetryStore:
    def __init__(self, capacity=200):
        if not 1 <= capacity <= 1000:
            raise ValueError("capacity must be between 1 and 1000")
        self.capacity = capacity
        self._traces = deque(maxlen=capacity)
        self._lock = threading.Lock()
        self._active = 0
        self.started_at = datetime.now(timezone.utc).isoformat()

    @contextmanager
    def trace(self, kind):
        trace = Trace(kind)
        token = _current.set(trace)
        with self._lock:
            self._active += 1
        try:
            yield trace
        except BaseException as exc:
            trace.status = "error"
            trace.error_type = type(exc).__name__
            raise
        finally:
            trace.total_ms = round((time.perf_counter() - trace.started) * 1000, 3)
            _current.reset(token)
            with self._lock:
                self._active -= 1
                self._traces.append(trace.export())

    def snapshot(self, kind=None):
        with self._lock:
            traces = copy.deepcopy(list(reversed(self._traces)))
            active = self._active
        if kind:
            traces = [trace for trace in traces if trace["kind"] == kind]
        durations = sorted(trace["total_ms"] for trace in traces)
        successful = sum(trace["status"] == "ok" for trace in traces)
        stages = {}
        for trace in traces:
            for step in trace["steps"]:
                if step["status"] == "ok":
                    stages.setdefault(step["name"], []).append(step["duration_ms"])
        return {
            "scope": "single_api_process_recent_runs",
            "process_started_at": self.started_at,
            "capacity": self.capacity,
            "sample_count": len(traces),
            "active": active,
            "successful": successful,
            "failed": len(traces) - successful,
            "success_rate_pct": round(successful / len(traces) * 100, 1) if traces else None,
            "p50_ms": durations[math.ceil(len(durations) * 0.5) - 1] if durations else None,
            "p95_ms": durations[math.ceil(len(durations) * 0.95) - 1] if durations else None,
            "stages": [
                {
                    "name": name,
                    "mean_ms": round(sum(values) / len(values), 3),
                    "samples": len(values),
                }
                for name, values in stages.items()
            ],
            "traces": traces,
        }
