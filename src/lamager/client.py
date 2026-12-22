"""Small async client for the Ollama HTTP API."""

import json
import os
import re
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Self

import httpx

DEFAULT_PORT = 11434

# What parsing raises when a reply is not JSON, or not the JSON we expect.
MALFORMED = (ValueError, KeyError, TypeError, AttributeError)


class OllamaError(Exception):
    """Ollama could not be reached or returned an error."""


@dataclass(frozen=True, slots=True)
class Model:
    """A model installed on disk."""

    name: str
    size: int
    parameters: str
    quantization: str
    capabilities: tuple[str, ...]

    @property
    def can_chat(self) -> bool:
        return "completion" in self.capabilities

    @property
    def is_base(self) -> bool:
        """Base models complete text; they were not trained to hold a chat."""
        return "base" in re.split(r"[:_-]", self.name)

    @classmethod
    def from_api(cls, data: dict[str, Any]) -> Self:
        details = data.get("details") or {}
        return cls(
            name=data["name"],
            size=data["size"],
            parameters=details.get("parameter_size", ""),
            quantization=details.get("quantization_level", ""),
            capabilities=tuple(data.get("capabilities") or ()),
        )


@dataclass(frozen=True, slots=True)
class RunningModel:
    """A model currently loaded in memory."""

    name: str
    size: int
    size_vram: int
    context_length: int
    expires_at: datetime

    @property
    def gpu_percent(self) -> int:
        return round(100 * self.size_vram / self.size) if self.size else 0

    @classmethod
    def from_api(cls, data: dict[str, Any]) -> Self:
        return cls(
            name=data["name"],
            size=data["size"],
            size_vram=data.get("size_vram", 0),
            context_length=data.get("context_length", 0),
            expires_at=datetime.fromisoformat(data["expires_at"]),
        )


@dataclass(frozen=True, slots=True)
class ChatStats:
    """What Ollama measured while it replied."""

    prompt_tokens: int
    reply_tokens: int
    reply_seconds: float
    cut_off: bool  # there was no room for the rest of the reply

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.reply_tokens

    @property
    def tokens_per_second(self) -> float:
        return self.reply_tokens / self.reply_seconds if self.reply_seconds else 0

    @classmethod
    def from_api(cls, data: dict[str, Any]) -> Self:
        return cls(
            prompt_tokens=data.get("prompt_eval_count") or 0,
            reply_tokens=data.get("eval_count") or 0,
            reply_seconds=(data.get("eval_duration") or 0) / 1e9,
            cut_off=data.get("done_reason") == "length",
        )


@dataclass(frozen=True, slots=True)
class ChatChunk:
    """One streamed piece of a reply. The last one carries the stats."""

    text: str = ""
    thinking: str = ""
    stats: ChatStats | None = None


@dataclass(frozen=True, slots=True)
class PullProgress:
    """How far a download is, counting all the files announced so far."""

    status: str
    completed: int = 0
    total: int = 0


def base_url() -> str:
    """Server address, taken from OLLAMA_HOST when it is set."""
    host = os.environ.get("OLLAMA_HOST", "").strip() or "127.0.0.1"
    if "://" not in host:
        host = f"http://{host}"
    url = httpx.URL(host)
    if url.host == "0.0.0.0":  # a listen address, not one to connect to
        url = url.copy_with(host="127.0.0.1")
    if url.port is None and url.scheme == "http":
        url = url.copy_with(port=DEFAULT_PORT)
    return str(url)


def error_message(body: str, status: int) -> str:
    """The reason Ollama gave for a failed request, or just its status code."""
    try:
        return json.loads(body)["error"]
    except (ValueError, KeyError, TypeError):
        return f"Ollama returned HTTP {status}"


class OllamaClient:
    def __init__(
        self, url: str | None = None, *, transport: httpx.AsyncBaseTransport | None = None
    ) -> None:
        self.url = url or base_url()
        self._http = httpx.AsyncClient(base_url=self.url, timeout=10, transport=transport)

    @property
    def is_local(self) -> bool:
        """Whether Ollama runs on this computer, as far as its address tells."""
        return httpx.URL(self.url).host in ("localhost", "127.0.0.1", "::1")

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.close()

    async def close(self) -> None:
        await self._http.aclose()

    async def models(self) -> list[Model]:
        """All installed models."""
        return await self._list("/api/tags", Model.from_api)

    async def running(self) -> list[RunningModel]:
        """Models currently loaded in memory."""
        return await self._list("/api/ps", RunningModel.from_api)

    async def chat(
        self,
        model: str,
        messages: list[dict[str, Any]],
        *,
        think: bool | None = None,
        temperature: float | None = None,
    ) -> AsyncIterator[ChatChunk]:
        """Stream the model's reply to a conversation. None leaves a setting to the model."""
        body: dict[str, Any] = {"model": model, "messages": messages}
        if think is not None:
            body["think"] = think
        if temperature is not None:
            body["options"] = {"temperature": temperature}
        async for data in self._stream("/api/chat", body):
            message = data.get("message") or {}
            yield ChatChunk(
                text=message.get("content") or "",
                thinking=message.get("thinking") or "",
                stats=ChatStats.from_api(data) if data.get("done") else None,
            )

    async def pull(self, name: str) -> AsyncIterator[PullProgress]:
        """Download a model. Stopping the iteration stops the download."""
        layers: dict[str, tuple[int, int]] = {}  # digest -> (completed, total)
        status = ""
        async for data in self._stream("/api/pull", {"model": name}):
            status = data.get("status") or ""
            if digest := data.get("digest"):
                layers[digest] = (data.get("completed") or 0, data.get("total") or 0)
            yield PullProgress(
                status=status,
                completed=sum(completed for completed, _ in layers.values()),
                total=sum(total for _, total in layers.values()),
            )
        if status != "success":
            raise OllamaError("The download ended before it was complete")

    async def load(self, model: Model) -> None:
        """Load a model into memory without generating anything."""
        await self._touch(model)

    async def unload(self, model: Model) -> None:
        """Remove a model from memory; its files stay on disk."""
        await self._touch(model, keep_alive=0)

    async def delete(self, name: str) -> None:
        """Delete a model from disk."""
        await self._request("DELETE", "/api/delete", {"model": name})

    async def _touch(self, model: Model, **options: Any) -> None:
        """Send an empty request, which only loads or unloads the model."""
        body = {"model": model.name, **options}
        if model.can_chat:
            await self._request("POST", "/api/generate", body)
        else:  # embedding models reject /api/generate
            await self._request("POST", "/api/embed", {**body, "input": []})

    async def _stream(self, path: str, body: dict[str, Any]) -> AsyncIterator[dict[str, Any]]:
        """Send a request and yield each JSON line of the reply as it arrives."""
        # Loading a big model can take minutes before the first line arrives.
        timeout = httpx.Timeout(10, read=None)
        try:
            async with self._http.stream("POST", path, json=body, timeout=timeout) as response:
                async for line in response.aiter_lines():
                    if response.is_error:
                        raise OllamaError(error_message(line, response.status_code))
                    yield self._parse_line(line)
                if response.is_error:  # an error without any explanation
                    raise OllamaError(error_message("", response.status_code))
        except httpx.RequestError as error:
            raise OllamaError(f"Lost connection to Ollama at {self.url}") from error

    def _parse_line(self, line: str) -> dict[str, Any]:
        try:
            data = json.loads(line)
        except ValueError as error:
            raise self._unexpected_reply() from error
        if not isinstance(data, dict):
            raise self._unexpected_reply()
        if "error" in data:  # failures after the reply has started
            raise OllamaError(data["error"])
        return data

    async def _list[T](self, path: str, parse: Callable[[dict[str, Any]], T]) -> list[T]:
        response = await self._request("GET", path)
        try:
            return [parse(item) for item in response.json()["models"]]
        except MALFORMED as error:
            raise self._unexpected_reply() from error

    def _unexpected_reply(self) -> OllamaError:
        return OllamaError(f"Unexpected reply from {self.url} (is it really Ollama?)")

    async def _request(
        self, method: str, path: str, body: dict[str, Any] | None = None
    ) -> httpx.Response:
        # Loading can take minutes, so only plain GETs get a read timeout.
        timeout = httpx.Timeout(10, read=10 if method == "GET" else None)
        try:
            response = await self._http.request(method, path, json=body, timeout=timeout)
        except httpx.RequestError as error:
            raise OllamaError(f"Cannot reach Ollama at {self.url}") from error
        if response.is_error:
            raise OllamaError(error_message(response.text, response.status_code))
        return response
