import asyncio
from contextlib import asynccontextmanager

import pytest
from textual.widgets import Input, Static

from conftest import installed
from lamager import app as app_module
from lamager.app import LamagerApp
from lamager.chat import ChatPanel, TurnView
from lamager.composer import COMMANDS, Composer
from lamager.confirm import ConfirmScreen
from lamager.hardware import GIB, PC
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
async def running_app(client, pc=None):
    app = LamagerApp(client, pc)
    async with app.run_test(size=(120, 30)) as pilot:
        await until(lambda: app.table.row_count)
        yield app, pilot


async def open_chat(app, pilot, text):
    await pilot.press("enter")
    panel = app.query_one(ChatPanel)
    await until(lambda: panel.display and isinstance(app.focused, Composer))
    app.query_one(Composer).text = text
    await pilot.press("enter")
    await until(lambda: panel.reply_worker)
    return panel


async def test_table_follows_ollama(client, fake):
    async with running_app(client) as (app, _):
        table = app.table
        assert table.get_cell("chatty:4b", "Status").plain == "✓ Installed"
        fake.loaded.add("chatty:4b")
        await until(lambda: table.get_cell("chatty:4b", "Status").plain == "● Loaded")
        memory = table.get_cell("chatty:4b", "Memory").plain
        assert memory == "75% GPU · stays loaded"


async def test_a_model_is_in_one_table_only(client, fake):
    async with running_app(client) as (app, _):
        assert app.available.get_cell("qwen3:4b", "Status").plain == "Not installed"
        fake.models.append(installed("qwen3:4b", "completion"))
        await until(lambda: "qwen3:4b" in app.table.rows)
        assert "qwen3:4b" not in app.available.rows
        fake.models.pop()
        await until(lambda: "qwen3:4b" in app.available.rows)
        assert "qwen3:4b" not in app.table.rows


async def test_nothing_is_called_missing_before_ollama_answers(client, fake):
    fake.online = False
    app = LamagerApp(client)
    async with app.run_test():
        await until(lambda: app.status.has_class("error"))
        assert not app.available.row_count
        fake.online = True
        await until(lambda: app.available.row_count)


async def test_arrows_cross_between_the_tables(client):
    async with running_app(client) as (app, pilot):
        await pilot.press("down", "down", "down")
        assert app.focused is app.available and app.available.cursor_row == 0
        await pilot.press("up")
        assert app.focused is app.table and app.table.cursor_row == 2


@pytest.mark.parametrize("key", ["enter", "escape"])
async def test_enter_offers_to_download(client, fake, key):
    async with running_app(client) as (app, pilot):
        name = app.suggestions[0].name
        app.available.focus()
        await pilot.press("enter")
        await until(lambda: isinstance(app.screen, ConfirmScreen))
        await pilot.pause()
        await pilot.press(key)
        await until(lambda: not isinstance(app.screen, ConfirmScreen))
        if key == "enter":
            await until(lambda: name in app.table.rows)
        else:
            await pilot.pause()
            assert not fake.sent_to("/api/pull")


async def test_download_shows_on_its_row(client, fake):
    fake.hang = True
    async with running_app(client) as (app, pilot):
        await start_download(app, pilot, "qwen3:4b")
        await until(lambda: app.available.get_cell("qwen3:4b", "Status").plain == "↓ 45%")
        await pilot.press("x")
        await until(
            lambda: app.available.get_cell("qwen3:4b", "Status").plain == "Not installed"
        )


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
        app.query_one(Composer).text = "again"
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
        assert panel.conversation.turns[-1].reply == "Hello"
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

        app.query_one(Composer).text = "fresh"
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
        await until(lambda: app.table.row_count == 2)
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
        assert app.query_one(Composer).text == "dulq"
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
        await until(lambda: "new:1b" in app.table.rows)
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


async def test_says_how_models_will_run(client):
    async with running_app(client, PC(vram=8 * GIB, ram=32 * GIB)) as (app, pilot):
        assert app.table.get_cell("chatty:4b", "Your PC").plain == "Fast"
        assert app.available.get_cell("qwen3-coder:30b", "Your PC").plain == "Slow"
        app.available.focus()
        await pilot.press("enter")
        await until(lambda: isinstance(app.screen, ConfirmScreen))
        assert "fit completely in your GPU" in app.screen.question


async def test_no_guess_for_ollama_on_another_computer(client):
    async with running_app(client) as (app, _):
        assert app.table.get_cell("chatty:4b", "Your PC").plain == "?"


async def test_warns_when_a_named_model_is_too_big(client):
    async with running_app(client, PC(vram=0, ram=GIB // 2)) as (app, pilot):
        await start_download(app, pilot, "new:1b")
        await until(lambda: any("not have enough" in n.message for n in app._notifications))


async def command(app, pilot, text):
    app.query_one(Composer).text = text
    await pilot.press("enter")
    await pilot.pause()


def notices(app):
    return [notification.message for notification in app._notifications]


def test_every_command_exists():
    assert all(hasattr(ChatPanel, f"command_{name}") for name in COMMANDS)


async def test_message_can_have_many_lines(client, fake):
    async with running_app(client) as (app, pilot):
        panel = await open_chat(app, pilot, "hi")
        await until(lambda: not panel.replying)
        await pilot.press("a", "ctrl+j", "b", "shift+enter", "c")
        assert app.query_one(Composer).text == "a\nb\nc"
        await pilot.press("enter")
        await until(lambda: len(fake.sent_to("/api/chat")) == 2)
        assert fake.sent_to("/api/chat")[1]["messages"][-1]["content"] == "a\nb\nc"


async def test_text_typed_during_a_reply_is_kept(client, fake):
    fake.hang = True
    async with running_app(client) as (app, pilot):
        await open_chat(app, pilot, "hi")
        await pilot.press("o", "k", "enter")
        await pilot.pause()
        assert app.query_one(Composer).text == "ok"
        assert len(fake.sent_to("/api/chat")) == 1


async def test_arrows_recall_sent_messages(client):
    async with running_app(client) as (app, pilot):
        panel = await open_chat(app, pilot, "first")
        await until(lambda: not panel.replying)
        await command(app, pilot, "second")
        await until(lambda: not panel.replying)
        composer = app.query_one(Composer)
        await pilot.press("up", "up", "up")
        assert composer.text == "first"
        await pilot.press("down")
        assert composer.text == "second"
        await pilot.press("down")
        assert composer.text == ""
        await pilot.press("n", "up")  # a new text is not replaced
        assert composer.text == "n"


async def test_retry_replaces_the_reply(client, fake):
    async with running_app(client) as (app, pilot):
        panel = await open_chat(app, pilot, "hi")
        await until(lambda: not panel.replying)
        fake.reply = ["Bye"]
        await pilot.press("ctrl+r")
        await until(lambda: len(fake.sent_to("/api/chat")) == 2 and not panel.replying)
        assert fake.sent_to("/api/chat")[1]["messages"] == [{"role": "user", "content": "hi"}]
        assert [turn.reply for turn in panel.conversation.turns] == ["Bye"]
        assert len(panel.query(TurnView)) == 1


async def test_failed_message_is_not_sent_again_with_the_next(client, fake):
    async with running_app(client) as (app, pilot):
        fake.reply = []
        panel = await open_chat(app, pilot, "hi")
        await until(lambda: not panel.replying)
        fake.reply = ["ok"]
        await command(app, pilot, "again")
        await until(lambda: len(fake.sent_to("/api/chat")) == 2)
        assert fake.sent_to("/api/chat")[1]["messages"] == [{"role": "user", "content": "again"}]


async def test_edit_takes_the_message_back(client):
    async with running_app(client) as (app, pilot):
        panel = await open_chat(app, pilot, "hi")
        await until(lambda: not panel.replying)
        await command(app, pilot, "/edit")
        await until(lambda: app.query_one(Composer).text == "hi")
        assert not panel.conversation.turns and not panel.query(TurnView)


async def test_settings_are_sent(client, fake):
    fake.models[0] = installed("chatty:4b", "completion", "thinking")
    async with running_app(client) as (app, pilot):
        panel = await open_chat(app, pilot, "hi")
        await until(lambda: not panel.replying)
        assert "think" not in fake.sent_to("/api/chat")[0]
        await command(app, pilot, "/system Be brief")
        await command(app, pilot, "/temp 0.5")
        await command(app, pilot, "/temp 9")  # refused
        await command(app, pilot, "/think off")
        await pilot.press("ctrl+n")
        await until(lambda: not panel.query(TurnView))
        await command(app, pilot, "yo")
        await until(lambda: len(fake.sent_to("/api/chat")) == 2)
        sent = fake.sent_to("/api/chat")[1]
        assert sent["messages"][0] == {"role": "system", "content": "Be brief"}
        assert sent["think"] is False and sent["options"] == {"temperature": 0.5}


async def test_thinking_and_stats_are_shown(client, fake):
    fake.thinking = "hmm"
    fake.done = {"eval_count": 20, "eval_duration": 10**9, "prompt_eval_count": 3980}
    fake.loaded.add("chatty:4b")
    async with running_app(client) as (app, pilot):
        await until(lambda: app.loaded)
        panel = await open_chat(app, pilot, "hi")
        await until(lambda: not panel.replying)
        view = panel.query_one(TurnView)
        assert view.thinking.display and view.thinking.collapsed
        await pilot.press("ctrl+t")
        assert not view.thinking.collapsed
        assert str(view.note.render()).startswith("20 tokens · 20 per second")
        assert str(panel.info.render()) == "4.0k of 4.1k context"
        assert panel.info.has_class("full")


async def test_copy_reply_and_code(client, fake):
    fake.reply = ["Look:\n```python\nprint(1)\n```\nDone"]
    async with running_app(client) as (app, pilot):
        panel = await open_chat(app, pilot, "hi")
        await until(lambda: not panel.replying)
        await pilot.press("ctrl+o")
        assert app.clipboard == fake.reply[0]
        await command(app, pilot, "/code")
        assert app.clipboard == "print(1)"


async def test_attached_files_go_with_one_message(client, fake, tmp_path):
    fake.models[0] = installed("chatty:4b", "completion", "vision")
    (tmp_path / "my notes.txt").write_text("remember")
    (tmp_path / "cat.png").write_bytes(b"png")
    async with running_app(client) as (app, pilot):
        panel = await open_chat(app, pilot, "hi")
        await until(lambda: not panel.replying)
        await command(app, pilot, f"/attach {tmp_path / 'my notes.txt'}")
        await until(lambda: len(panel.conversation.pending) == 1)
        await command(app, pilot, f"/attach {tmp_path / 'cat.png'}")
        await until(lambda: len(panel.conversation.pending) == 2)
        await command(app, pilot, "what is this")
        await until(lambda: len(fake.sent_to("/api/chat")) == 2)
        message = fake.sent_to("/api/chat")[1]["messages"][-1]
        assert message["images"] == ["cG5n"]
        assert "remember" in message["content"] and message["content"].endswith("what is this")
        assert not panel.conversation.pending and not panel.files.display


async def test_image_needs_a_vision_model(client, tmp_path):
    (tmp_path / "cat.png").write_bytes(b"png")
    async with running_app(client) as (app, pilot):
        panel = await open_chat(app, pilot, "hi")
        await command(app, pilot, f"/attach {tmp_path / 'cat.png'}")
        await until(lambda: "chatty:4b cannot see images" in notices(app))
        assert not panel.conversation.pending


async def test_save_never_replaces_a_file(client, tmp_path):
    path = tmp_path / "chat.md"
    async with running_app(client) as (app, pilot):
        panel = await open_chat(app, pilot, "hi")
        await until(lambda: not panel.replying)
        await command(app, pilot, f"/save {path}")
        await until(path.exists)
        assert "## You\n\nhi\n\n## chatty:4b\n\nHello" in path.read_text()
        path.write_text("mine")
        await command(app, pilot, f"/save {path}")
        await until(lambda: f"{path} already exists" in notices(app))
        assert path.read_text() == "mine"


async def test_commands_are_listed_and_completed(client, fake):
    async with running_app(client) as (app, pilot):
        panel = await open_chat(app, pilot, "hi")
        await until(lambda: not panel.replying)
        await pilot.press("slash", "r")
        await until(lambda: panel.command_list.display)
        await pilot.press("tab")
        assert app.query_one(Composer).text == "/retry"
        await command(app, pilot, "/nonsense")
        assert app.query_one(Composer).text == "/nonsense"  # not lost, and not sent
        assert len(fake.sent_to("/api/chat")) == 1
        await command(app, pilot, "/usr/bin is what?")  # a path is not a command
        await until(lambda: len(fake.sent_to("/api/chat")) == 2)


async def test_full_width_chat(client):
    async with running_app(client) as (app, pilot):
        await open_chat(app, pilot, "hi")
        await until(lambda: not app.chat.replying)
        await pilot.press("f2")
        assert not app.query_one("#tables").display
        await pilot.press("escape")
        await until(lambda: app.focused is app.table)
        assert app.query_one("#tables").display
