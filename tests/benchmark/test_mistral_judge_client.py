import json

import httpx
from pydantic import BaseModel, Field

from packages.modules.benchmark.grading import MistralJudgeClient


class Verdict(BaseModel):
    ok: bool = Field()


def _response(tool_calls, usage=None):
    return httpx.Response(200, json={
        "id": "resp-1", "object": "chat.completion", "model": "mistral-small-latest",
        "created": 0, "usage": usage or {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        "choices": [{
            "index": 0, "finish_reason": "tool_calls",
            "message": {"role": "assistant", "content": None, "tool_calls": tool_calls},
        }],
    })


def _tool_call(name, arguments, call_id="call_1"):
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}


def make_client(handle):
    return MistralJudgeClient(
        api_key="test-key", model="mistral-small-latest",
        async_client=httpx.AsyncClient(transport=httpx.MockTransport(handle)),
    )


async def test_tool_choice_is_forced_not_auto():
    seen = []

    def handle(request):
        seen.append(json.loads(request.content))
        return _response([_tool_call("submit", {"ok": True})])

    client = make_client(handle)
    try:
        await client.complete_tool(
            messages=[{"role": "user", "content": "hi"}],
            tools=[{"type": "function", "function": {"name": "submit", "parameters": Verdict.model_json_schema()}}],
            tool_choice={"type": "function", "function": {"name": "submit"}},
            schemas={"submit": Verdict},
        )
    finally:
        await client.close()
    assert seen[0]["tool_choice"] != "auto"
    assert seen[0]["tool_choice"]["function"]["name"] == "submit"


async def test_single_tool_call_parses_into_pydantic_value():
    def handle(request):
        return _response([_tool_call("submit", {"ok": True})])

    client = make_client(handle)
    try:
        result = await client.complete_tool(
            messages=[{"role": "user", "content": "hi"}],
            tools=[{"type": "function", "function": {"name": "submit", "parameters": Verdict.model_json_schema()}}],
            tool_choice={"type": "function", "function": {"name": "submit"}},
            schemas={"submit": Verdict},
        )
    finally:
        await client.close()
    assert result.value == [("submit", Verdict(ok=True))]
    assert result.usage == {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}


async def test_malformed_arguments_retry_then_succeed():
    calls = []

    def handle(request):
        calls.append(request)
        if len(calls) == 1:
            return _response([_tool_call("submit", {"wrong_field": 1})])
        return _response([_tool_call("submit", {"ok": True})])

    client = make_client(handle)
    try:
        result = await client.complete_tool(
            messages=[{"role": "user", "content": "hi"}],
            tools=[{"type": "function", "function": {"name": "submit", "parameters": Verdict.model_json_schema()}}],
            tool_choice={"type": "function", "function": {"name": "submit"}},
            schemas={"submit": Verdict},
        )
    finally:
        await client.close()
    assert len(calls) == 2
    assert result.value == [("submit", Verdict(ok=True))]


async def test_raises_after_two_failed_attempts():
    calls = []

    def handle(request):
        calls.append(request)
        return _response([_tool_call("submit", {"wrong_field": 1})])

    client = make_client(handle)
    try:
        raised = False
        try:
            await client.complete_tool(
                messages=[{"role": "user", "content": "hi"}],
                tools=[{"type": "function", "function": {"name": "submit", "parameters": Verdict.model_json_schema()}}],
                tool_choice={"type": "function", "function": {"name": "submit"}},
                schemas={"submit": Verdict},
            )
        except Exception:
            raised = True
    finally:
        await client.close()
    assert raised and len(calls) == 2


async def test_multiple_tool_calls_group_by_function_name():
    def handle(request):
        return _response([
            _tool_call("assess_a", {"ok": True}, call_id="call_1"),
            _tool_call("assess_b", {"ok": False}, call_id="call_2"),
        ])

    client = make_client(handle)
    try:
        result = await client.complete_tool(
            messages=[{"role": "user", "content": "hi"}],
            tools=[
                {"type": "function", "function": {"name": "assess_a", "parameters": Verdict.model_json_schema()}},
                {"type": "function", "function": {"name": "assess_b", "parameters": Verdict.model_json_schema()}},
            ],
            tool_choice="required",
            schemas={"assess_a": Verdict, "assess_b": Verdict},
            parallel_tool_calls=True,
        )
    finally:
        await client.close()
    assert sorted(result.value) == sorted([("assess_a", Verdict(ok=True)), ("assess_b", Verdict(ok=False))])
