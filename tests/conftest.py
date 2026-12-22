"""A fake Ollama that lives in memory, so tests never touch real models."""

import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest

from lamager.client import OllamaClient


def installed(name: str, *capabilities: str) -> dict[str, Any]:
    return {
        "name": name,
        "size": 2_500_000_000,
        "details": {"parameter_size": "4.0B", "quantization_level": "Q4_K_M"},
        "capabilities": list(capabilities),
    }


class FakeOllama:
    def __init__(self) -> None:
        self.models = [
            installed("chatty:4b", "completion", "tools"),
            installed("coder:3b-base", "completion", "insert"),
            installed("embedder:latest", "embedding"),
        ]
        self.loaded: set[str] = set()
        self.requests: list[tuple[str, dict[str, Any]]] = []
        self.reply = ["Hel", "lo"]
        self.thinking = ""
        self.done: dict[str, Any] = {}  # what the last line of the reply says
        self.hang = False  # never finish the reply, until the client gives up
        self.online = True

    @property
    def names(self) -> list[str]:
        return [model["name"] for model in self.models]

    def sent_to(self, path: str) -> list[dict[str, Any]]:
        return [body for sent_path, body in self.requests if sent_path == path]

    async def handle(self, request: httpx.Request) -> httpx.Response:
        if not self.online:
            raise httpx.ConnectError("offline", request=request)
        path = request.url.path
        body = json.loads(request.content) if request.content else {}
        self.requests.append((path, body))

        if path == "/api/tags":
            return httpx.Response(200, json={"models": self.models})
        if path == "/api/ps":
            return httpx.Response(200, json={"models": [self.running(n) for n in self.loaded]})
        if path == "/api/pull":
            return httpx.Response(200, content=self.stream_pull(body["model"]))
        if body["model"] not in self.names:
            return httpx.Response(404, json={"error": f"model '{body['model']}' not found"})
        if path == "/api/chat":
            return httpx.Response(200, content=self.stream_reply())
        if path == "/api/delete":
            self.models = [m for m in self.models if m["name"] != body["model"]]
        elif body.get("keep_alive") == 0:
            self.loaded.discard(body["model"])
        else:
            self.loaded.add(body["model"])
        return httpx.Response(200, json={})

    def running(self, name: str) -> dict[str, Any]:
        return {
            "name": name,
            "size": 4_000_000_000,
            "size_vram": 3_000_000_000,
            "context_length": 4096,
            "expires_at": "2999-01-01T00:00:00.123456789+07:00",
        }

    async def stream_pull(self, name: str) -> AsyncIterator[bytes]:
        lines = [
            {"status": "pulling manifest"},
            {"status": "pulling aaa", "digest": "aaa", "total": 900, "completed": 450},
            {"status": "pulling bbb", "digest": "bbb", "total": 100},
        ]
        for line in lines:
            yield json.dumps(line).encode() + b"\n"
        if self.hang:
            await asyncio.Event().wait()
        if name == "ghost":
            yield b'{"error": "file does not exist"}\n'
            return
        self.models.append(installed(name, "completion"))
        yield b'{"status": "success"}\n'

    async def stream_reply(self) -> AsyncIterator[bytes]:
        if self.thinking:
            yield json.dumps({"message": {"thinking": self.thinking}}).encode() + b"\n"
        for text in self.reply:
            yield json.dumps({"message": {"content": text}}).encode() + b"\n"
        if self.hang:
            await asyncio.Event().wait()
        if self.done:
            yield json.dumps({"done": True, **self.done}).encode() + b"\n"


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def fake() -> FakeOllama:
    return FakeOllama()


@pytest.fixture
def client(fake: FakeOllama) -> OllamaClient:
    return OllamaClient("http://fake", transport=httpx.MockTransport(fake.handle))
