"""OpenAI-compatible HTTP model adapter."""

import re

import httpx

from packages.observability import note

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL | re.IGNORECASE)


class ChatOutputLimitError(RuntimeError):
    """The provider exhausted its completion budget before finishing an answer."""


class HttpChatModel:
    def __init__(self, settings, *, transport=None):
        self.settings = settings
        headers = (
            {"Authorization": f"Bearer {settings.llm_api_key}"} if settings.llm_api_key else {}
        )
        self.client = httpx.AsyncClient(
            timeout=settings.llm_timeout_seconds,
            headers=headers,
            transport=transport,
        )

    async def complete(
        self,
        *,
        messages,
        json_mode: bool = False,
        enable_thinking: bool | None = None,
    ):
        if not self.settings.llm_model.strip():
            raise RuntimeError("LLM_MODEL must be configured")
        thinking_kwargs: dict = {}
        if enable_thinking is not None:
            thinking_kwargs = {"chat_template_kwargs": {"enable_thinking": enable_thinking}}
        elif self.settings.llm_disable_thinking:
            thinking_kwargs = {"chat_template_kwargs": {"enable_thinking": False}}
        response = await self.client.post(
            self.settings.llm_base_url.rstrip("/") + "/chat/completions",
            json={
                "model": self.settings.llm_model,
                "messages": messages,
                "max_tokens": self.settings.llm_max_tokens,
                "temperature": 0.3,
                **thinking_kwargs,
                **({"response_format": {"type": "json_object"}} if json_mode else {}),
            },
        )
        response.raise_for_status()
        try:
            payload = response.json()
            note("usage", payload.get("usage"))
            choice = payload["choices"][0]
            if choice.get("finish_reason") == "length":
                raise ChatOutputLimitError("LLM output token limit reached")
            answer = choice["message"]["content"]
            if isinstance(answer, list):
                answer = "".join(
                    block["text"]
                    for block in answer
                    if isinstance(block, dict)
                    and block.get("type") == "text"
                    and isinstance(block.get("text"), str)
                )
            if isinstance(answer, str):
                answer = _THINK_BLOCK_RE.sub("", answer).strip()
            if not isinstance(answer, str) or not answer.strip():
                raise ValueError("empty model answer")
            return answer
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise RuntimeError("invalid model response") from exc

    async def close(self):
        await self.client.aclose()
