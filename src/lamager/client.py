"""Small async client for the Ollama HTTP API."""

import os
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Self

import httpx

DEFAULT_PORT = 11434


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


class OllamaClient:
    def __init__(self, url: str | None = None) -> None:
        self.url = url or base_url()
        self._http = httpx.AsyncClient(base_url=self.url, timeout=10)

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.close()

    async def close(self) -> None:
        await self._http.aclose()

    async def models(self) -> list[Model]:
        """All installed models."""
        data = await self._get("/api/tags")
        return [Model.from_api(item) for item in data["models"]]

    async def running(self) -> list[RunningModel]:
        """Models currently loaded in memory."""
        data = await self._get("/api/ps")
        return [RunningModel.from_api(item) for item in data["models"]]

    async def _get(self, path: str) -> dict[str, Any]:
        try:
            response = await self._http.get(path)
            response.raise_for_status()
        except httpx.HTTPStatusError as error:
            raise OllamaError(
                f"Ollama returned HTTP {error.response.status_code} for {path}"
            ) from error
        except httpx.RequestError as error:
            raise OllamaError(f"Cannot reach Ollama at {self.url}") from error
        return response.json()
