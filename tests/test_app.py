import asyncio
from contextlib import asynccontextmanager

import pytest
from textual.widgets import DataTable, Input, Static

from lamager import app as app_module
from lamager.app import LamagerApp
from lamager.chat import ChatPanel
from lamager.confirm import ConfirmScreen
from lamager.pull import PullScreen

pytestmark = pytest.mark.anyio


@pytest.fixture(autouse=True)
def fast_refresh(monkeypatch):
    monkeypatch.setattr(app_module, "REFRESH_SECONDS", 0.05)


async def until(condition):
    """Wait for something the app does in the background."""
    async with asyncio.timeout(5):
        while not condition():
            await asyncio.sleep(0.01)


@asynccontextmanager
async def running_app(client):
    app = LamagerApp(client)
    async with app.run_test(size=(120, 30)) as pilot:
        await until(lambda: app.query_one(DataTable).row_count)
        yield app, pilot


async def open_chat(app, pilot, text):
    await pilot.press("enter")
    panel = app.query_one(ChatPanel)
    await until(lambda: panel.display and isinstance(app.focused, Input))
    app.query_one(Input).value = text
    await pilot.press("enter")
    await until(lambda: panel.reply_worker)
    return panel


async def test_table_follows_ollama(client, fake):
    async with running_app(client) as (app, _):
        table = app.query_one(DataTable)
        assert table.get_cell("chatty:4b", "").plain == "○"
        fake.loaded.add("chatty:4b")
        await until(lambda: table.get_cell("chatty:4b", "").plain == "●")
        assert table.get_cell("chatty:4b", "Processor").plain == "75% GPU / 25% CPU"
        assert table.get_cell("chatty:4b", "Unloads in").plain == "never"


async def test_survives_ollama_going_away(client, fake):
    async with running_app(client) as (app, _):
        status = app.query_one("#status", Static)
        fake.online = False
        await until(lambda: status.has_class("error"))
        fake.online = True
        await until(lambda: not status.has_class("error"))


async def test_chat_keeps_the_conversation(client, fake):
    async with running_app(client) as (app, pilot):
        panel = await open_chat(app, pilot, "hi")
        await until(lambda: not panel.replying)
        app.query_one(Input).value = "again"
        await pilot.press("enter")
        await until(lambda: len(fake.sent_to("/api/chat")) == 2)
        assert fake.sent_to("/api/chat")[1]["messages"] == [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "Hello"},
            {"role": "user", "content": "again"},
        ]


async def test_escape_stops_a_reply_then_closes(client, fake):
    fake.hang = True
    async with running_app(client) as (app, pilot):
        panel = await open_chat(app, pilot, "hi")
        note = panel.query_one(".note", Static)
        await until(lambda: str(note.render()) == "")  # the first text has arrived
        await pilot.press("escape")
        await until(lambda: not panel.replying)
        assert panel.display
        assert panel.histories["chatty:4b"][-1]["role"] == "assistant"
        await pilot.press("escape")
        await until(lambda: not panel.display)


@pytest.mark.parametrize("hang", [False, True])
async def test_new_chat_forgets_the_conversation(client, fake, hang):
    fake.hang = hang  # it must also work in the middle of a reply
    async with running_app(client) as (app, pilot):
        panel = await open_chat(app, pilot, "hi")
        note = panel.query_one(".note", Static)
        await until(lambda: str(note.render()) == "")
        await pilot.press("ctrl+n")
        await until(lambda: not panel.query(".user"))
        assert not panel.replying

        app.query_one(Input).value = "fresh"
        await pilot.press("enter")
        await until(lambda: len(fake.sent_to("/api/chat")) == 2)
        assert fake.sent_to("/api/chat")[1]["messages"] == [{"role": "user", "content": "fresh"}]


async def test_embedding_model_cannot_chat(client):
    async with running_app(client) as (app, pilot):
        await pilot.press("down", "down", "enter")
        await pilot.pause()
        assert not app.query_one(ChatPanel).display


async def test_load_and_unload_keys(client, fake):
    async with running_app(client) as (app, pilot):
        await pilot.press("l")
        await until(lambda: "chatty:4b" in app.loaded and not app.activities)
        await pilot.press("u")
        await until(lambda: not app.loaded)
        assert not fake.loaded


@pytest.mark.parametrize("key", ["escape", "n", "enter"])
async def test_delete_can_be_cancelled(client, fake, key):
    async with running_app(client) as (app, pilot):
        await pilot.press("d")
        await until(lambda: isinstance(app.screen, ConfirmScreen))
        await pilot.press(key)
        await until(lambda: not isinstance(app.screen, ConfirmScreen))
        await pilot.pause()
        assert not fake.sent_to("/api/delete")


async def test_delete_after_confirmation(client, fake):
    async with running_app(client) as (app, pilot):
        await pilot.press("down", "d")
        await until(lambda: isinstance(app.screen, ConfirmScreen))
        await pilot.press("y")
        await until(lambda: app.query_one(DataTable).row_count == 2)
        assert fake.names == ["chatty:4b", "embedder:latest"]


async def test_delete_button_can_be_clicked(client, fake):
    async with running_app(client) as (app, pilot):
        await pilot.press("d")
        await until(lambda: isinstance(app.screen, ConfirmScreen))
        await pilot.pause()
        await pilot.click("#yes")
        await until(lambda: "chatty:4b" not in fake.names)


async def test_action_keys_are_plain_letters_in_the_chat(client, fake):
    async with running_app(client) as (app, pilot):
        await open_chat(app, pilot, "hi")
        await pilot.press("d", "u", "l", "q")
        assert app.query_one(Input).value == "dulq"
        assert not isinstance(app.screen, ConfirmScreen)


async def start_download(app, pilot, name):
    await pilot.press("p")
    await until(lambda: isinstance(app.screen, PullScreen))
    app.screen.query_one(Input).value = name
    await pilot.press("enter")
    await until(lambda: app.pull_worker)


async def test_downloaded_model_appears(client):
    async with running_app(client) as (app, pilot):
        await start_download(app, pilot, "new:1b")
        await until(lambda: "new:1b" in app.query_one(DataTable).rows)
        await until(lambda: not app.download.display)


async def test_download_can_be_cancelled(client, fake):
    fake.hang = True
    async with running_app(client) as (app, pilot):
        await start_download(app, pilot, "new:1b")
        await until(lambda: "45%" in str(app.download.render()))
        await pilot.press("p")  # only one at a time
        await pilot.pause()
        assert not isinstance(app.screen, PullScreen)
        await pilot.press("x")
        await until(lambda: not app.pulling and not app.download.display)
        assert "new:1b" not in fake.names


async def test_failed_download_shows_the_reason(client):
    async with running_app(client) as (app, pilot):
        await start_download(app, pilot, "ghost")
        await until(lambda: not app.pulling)
        assert "file does not exist" in [n.message for n in app._notifications]


async def test_download_box_can_be_closed(client, fake):
    async with running_app(client) as (app, pilot):
        await pilot.press("p")
        await until(lambda: isinstance(app.screen, PullScreen))
        await pilot.press("escape")
        await until(lambda: not isinstance(app.screen, PullScreen))
        assert not fake.sent_to("/api/pull")
