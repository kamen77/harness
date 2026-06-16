"""Model backend adapters."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from typing import Any, Protocol, Sequence


@dataclass(frozen=True)
class Message:
    role: str
    content: str
    name: str | None = None

    def as_dict(self) -> dict[str, str]:
        data = {"role": self.role, "content": self.content}
        if self.name:
            data["name"] = self.name
        return data


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    call_id: str | None = None


@dataclass(frozen=True)
class ModelResponse:
    text: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    backend: str = "unknown"
    raw: dict[str, Any] | None = None
    cached: bool = False

    def with_cache_flag(self) -> "ModelResponse":
        return ModelResponse(
            text=self.text,
            tool_calls=self.tool_calls,
            backend=self.backend,
            raw=self.raw,
            cached=True,
        )


class BackendError(RuntimeError):
    """Raised when a model backend cannot complete a request."""


class ModelBackend(Protocol):
    name: str

    def complete(
        self,
        messages: Sequence[Message],
        tools: Sequence[dict[str, Any]] | None = None,
    ) -> ModelResponse:
        ...


class EchoBackend:
    """Deterministic backend useful for smoke tests."""

    name = "echo"

    def complete(
        self,
        messages: Sequence[Message],
        tools: Sequence[dict[str, Any]] | None = None,
    ) -> ModelResponse:
        last_user = next((m.content for m in reversed(messages) if m.role == "user"), "")
        return ModelResponse(text=f"echo: {last_user}", backend=self.name)


class ReplayBackend:
    """Deterministic scripted backend for reproducible tool-call tests."""

    name = "replay"

    def __init__(self, responses: Sequence[ModelResponse | dict[str, Any] | str]):
        self._responses = [self._coerce(item) for item in responses]
        self.calls = 0

    @staticmethod
    def _coerce(item: ModelResponse | dict[str, Any] | str) -> ModelResponse:
        if isinstance(item, ModelResponse):
            return item
        if isinstance(item, str):
            return ModelResponse(text=item, backend=ReplayBackend.name)
        tool_calls = tuple(
            ToolCall(
                name=call["name"],
                arguments=dict(call.get("arguments", {})),
                call_id=call.get("call_id"),
            )
            for call in item.get("tool_calls", ())
        )
        return ModelResponse(
            text=item.get("text", ""),
            tool_calls=tool_calls,
            backend=item.get("backend", ReplayBackend.name),
            raw=dict(item),
        )

    def complete(
        self,
        messages: Sequence[Message],
        tools: Sequence[dict[str, Any]] | None = None,
    ) -> ModelResponse:
        if self.calls >= len(self._responses):
            return ModelResponse(text="replay complete", backend=self.name)
        response = self._responses[self.calls]
        self.calls += 1
        return response


class OpenAIChatBackend:
    """OpenAI-compatible chat completions backend using urllib."""

    name = "openai"

    def __init__(
        self,
        model: str,
        *,
        api_key_env: str = "OPENAI_API_KEY",
        base_url: str = "https://api.openai.com/v1/chat/completions",
        timeout: int = 60,
    ):
        self.model = model
        self.api_key_env = api_key_env
        self.base_url = base_url
        self.timeout = timeout

    def complete(
        self,
        messages: Sequence[Message],
        tools: Sequence[dict[str, Any]] | None = None,
    ) -> ModelResponse:
        api_key = os.environ.get(self.api_key_env)
        if not api_key:
            raise BackendError(f"Missing {self.api_key_env}")
        prepared_messages = []
        for message in messages:
            if message.role == "tool":
                prepared_messages.append(
                    {
                        "role": "assistant",
                        "content": f"[tool:{message.name or 'tool'}]\n{message.content}",
                    }
                )
            else:
                prepared_messages.append(message.as_dict())
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": prepared_messages,
        }
        if tools:
            payload["tools"] = [{"type": "function", "function": tool} for tool in tools]
        data = _post_json(self.base_url, payload, {"Authorization": f"Bearer {api_key}"}, self.timeout)
        choice = data["choices"][0]["message"]
        calls = []
        for call in choice.get("tool_calls", []) or []:
            fn = call.get("function", {})
            arguments = fn.get("arguments") or "{}"
            calls.append(
                ToolCall(
                    name=fn.get("name", ""),
                    arguments=json.loads(arguments),
                    call_id=call.get("id"),
                )
            )
        return ModelResponse(
            text=choice.get("content") or "",
            tool_calls=tuple(calls),
            backend=self.name,
            raw=data,
        )


class AnthropicMessagesBackend:
    """Anthropic-compatible messages backend using urllib."""

    name = "anthropic"

    def __init__(
        self,
        model: str,
        *,
        api_key_env: str = "ANTHROPIC_API_KEY",
        base_url: str = "https://api.anthropic.com/v1/messages",
        timeout: int = 60,
    ):
        self.model = model
        self.api_key_env = api_key_env
        self.base_url = base_url
        self.timeout = timeout

    def complete(
        self,
        messages: Sequence[Message],
        tools: Sequence[dict[str, Any]] | None = None,
    ) -> ModelResponse:
        api_key = os.environ.get(self.api_key_env)
        if not api_key:
            raise BackendError(f"Missing {self.api_key_env}")
        system = "\n".join(m.content for m in messages if m.role == "system")
        user_messages = [
            {"role": "assistant" if m.role == "tool" else m.role, "content": m.content}
            for m in messages
            if m.role != "system"
        ]
        payload: dict[str, Any] = {
            "model": self.model,
            "max_tokens": 1024,
            "system": system,
            "messages": user_messages,
        }
        if tools:
            payload["tools"] = [
                {
                    "name": tool["name"],
                    "description": tool.get("description", ""),
                    "input_schema": tool.get("parameters", {"type": "object"}),
                }
                for tool in tools
            ]
        headers = {
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
        }
        data = _post_json(self.base_url, payload, headers, self.timeout)
        text_parts: list[str] = []
        calls: list[ToolCall] = []
        for block in data.get("content", []):
            if block.get("type") == "text":
                text_parts.append(block.get("text", ""))
            elif block.get("type") == "tool_use":
                calls.append(
                    ToolCall(
                        name=block.get("name", ""),
                        arguments=dict(block.get("input", {})),
                        call_id=block.get("id"),
                    )
                )
        return ModelResponse(text="\n".join(text_parts), tool_calls=tuple(calls), backend=self.name, raw=data)


def _post_json(url: str, payload: dict[str, Any], headers: dict[str, str], timeout: int) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=body,
        headers={
            "Content-Type": "application/json",
            **headers,
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise BackendError(f"HTTP {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise BackendError(str(exc)) from exc


def response_to_json(response: ModelResponse) -> dict[str, Any]:
    return {
        "text": response.text,
        "tool_calls": [asdict(call) for call in response.tool_calls],
        "backend": response.backend,
        "raw": response.raw,
        "cached": response.cached,
    }


def response_from_json(data: dict[str, Any]) -> ModelResponse:
    return ModelResponse(
        text=data.get("text", ""),
        tool_calls=tuple(ToolCall(**call) for call in data.get("tool_calls", [])),
        backend=data.get("backend", "unknown"),
        raw=data.get("raw"),
        cached=data.get("cached", False),
    )


def create_backend(name: str, model: str | None = None) -> ModelBackend:
    normalized = name.lower()
    if normalized == "echo":
        return EchoBackend()
    if normalized == "replay":
        return ReplayBackend(["replay backend requires scripted responses"])
    if normalized == "openai":
        return OpenAIChatBackend(model or "gpt-4.1-mini")
    if normalized == "anthropic":
        return AnthropicMessagesBackend(model or "claude-3-5-sonnet-latest")
    raise ValueError(f"Unknown backend: {name}")
