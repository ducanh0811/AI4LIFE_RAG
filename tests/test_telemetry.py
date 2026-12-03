import asyncio

import pytest

from packages.observability import TelemetryStore, note, stage


async def test_overlapping_requests_keep_independent_timelines():
    store = TelemetryStore()

    async def run(label):
        with store.trace("chat") as trace:
            with stage(label):
                await asyncio.sleep(0)
            note("returned_chunks", 2)
        return trace.export()

    first, second = await asyncio.gather(run("first"), run("second"))
    assert [s["name"] for s in first["steps"]] == ["first"]
    assert [s["name"] for s in second["steps"]] == ["second"]
    assert first["trace_id"] != second["trace_id"]
    assert first["total_ms"] >= first["steps"][0]["duration_ms"]


def test_failures_are_recorded_without_sensitive_error_text():
    store = TelemetryStore()
    with pytest.raises(RuntimeError):
        with store.trace("chat"):
            with stage("llm"):
                raise RuntimeError("secret provider URL and key")
    trace = store.snapshot()["traces"][0]
    assert trace["status"] == "error"
    assert trace["steps"][0]["status"] == "error"
    assert "secret" not in str(trace)
    assert store.snapshot()["active"] == 0


def test_retention_and_percentiles_are_explicit_and_bounded():
    store = TelemetryStore(capacity=2)
    for _ in range(3):
        with store.trace("chat"):
            note("prompt", "must never be stored")
    data = store.snapshot()
    assert data["sample_count"] == 2
    assert data["capacity"] == 2
    assert data["p95_ms"] is not None
    assert "must never be stored" not in str(data)
    assert TelemetryStore().snapshot()["p95_ms"] is None


def test_provider_usage_is_optional_and_validated():
    store = TelemetryStore()
    with store.trace("chat"):
        note(
            "usage",
            {
                "prompt_tokens": 12,
                "completion_tokens": 7,
                "total_tokens": 19,
                "secret": "not telemetry",
            },
        )
    usage = store.snapshot()["traces"][0]["usage"]
    assert usage == {"prompt_tokens": 12, "completion_tokens": 7, "total_tokens": 19}


def test_metrics_can_be_filtered_by_workflow():
    store = TelemetryStore()
    with store.trace("chat"):
        pass
    with store.trace("retrieval"):
        pass
    assert store.snapshot(kind="chat")["sample_count"] == 1
