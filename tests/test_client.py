import httpx
import pytest

from lamager.client import OllamaClient, OllamaError, base_url

pytestmark = pytest.mark.anyio

HELLO = [{"role": "user", "content": "hi"}]


@pytest.mark.parametrize(
    ("host", "expected"),
    [
        ("", "http://127.0.0.1:11434"),
        ("0.0.0.0", "http://127.0.0.1:11434"),
        ("myserver:9999", "http://myserver:9999"),
        ("https://example.com", "https://example.com"),
    ],
)
def test_base_url(monkeypatch, host, expected):
    monkeypatch.setenv("OLLAMA_HOST", host)
    assert base_url() == expected


async def test_lists_installed_models(client):
    chatty, coder, embedder = await client.models()
    assert (chatty.name, chatty.parameters, chatty.quantization) == ("chatty:4b", "4.0B", "Q4_K_M")
    assert chatty.can_chat and not chatty.is_base
    assert coder.can_chat and coder.is_base
    assert not embedder.can_chat


async def test_load_and_unload(client, fake):
    chatty, _, embedder = await client.models()
    await client.load(chatty)
    await client.load(embedder)
    assert {model.name for model in await client.running()} == {"chatty:4b", "embedder:latest"}
    assert (await client.running())[0].gpu_percent == 75
    assert fake.sent_to("/api/embed")  # embedding models reject /api/generate

    await client.unload(chatty)
    await client.unload(embedder)
    assert await client.running() == []


async def test_chat_streams_chunks(client):
    assert [chunk.text async for chunk in client.chat("chatty:4b", HELLO)] == ["Hel", "lo"]


async def test_pull_adds_up_all_files(client, fake):
    progress = [(p.completed, p.total) async for p in client.pull("new:1b")]
    assert progress == [(0, 0), (450, 900), (450, 1000), (450, 1000)]
    assert "new:1b" in fake.names


async def test_pull_that_ends_early_is_an_error():
    transport = httpx.MockTransport(lambda request: httpx.Response(200, text='{"status": "x"}'))
    client = OllamaClient("http://fake", transport=transport)
    with pytest.raises(OllamaError, match="before it was complete"):
        [progress async for progress in client.pull("new:1b")]


async def test_errors_carry_ollamas_reason(client):
    with pytest.raises(OllamaError, match="'ghost' not found"):
        await client.delete("ghost")
    with pytest.raises(OllamaError, match="'ghost' not found"):
        [chunk async for chunk in client.chat("ghost", HELLO)]


async def test_offline(client, fake):
    fake.online = False
    with pytest.raises(OllamaError, match="Cannot reach Ollama"):
        await client.models()


@pytest.mark.parametrize("body", ["<html>hi</html>", "[]", "{}", '{"models": [{}]}'])
async def test_something_else_answers(body):
    transport = httpx.MockTransport(lambda request: httpx.Response(200, text=body))
    client = OllamaClient("http://other", transport=transport)
    with pytest.raises(OllamaError, match="Unexpected reply"):
        await client.models()


async def test_error_in_the_middle_of_a_reply():
    lines = '{"message": {"content": "Hel"}}\n{"error": "out of memory"}\n'
    transport = httpx.MockTransport(lambda request: httpx.Response(200, text=lines))
    client = OllamaClient("http://fake", transport=transport)
    with pytest.raises(OllamaError, match="out of memory"):
        [chunk async for chunk in client.chat("chatty:4b", HELLO)]
