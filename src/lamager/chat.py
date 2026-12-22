"""The chat panel shown beside the model table."""

import asyncio
from datetime import datetime
from pathlib import Path
from time import monotonic

from rich.table import Table
from textual import on, work
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.message import Message
from textual.widgets import Collapsible, Markdown, Static, TextArea
from textual.widgets._collapsible import CollapsibleTitle
from textual.worker import Worker, WorkerCancelled

from lamager.client import ChatStats, Model, OllamaClient, OllamaError, RunningModel
from lamager.composer import COMMANDS, Composer, matching_commands
from lamager.conversation import Attachment, AttachmentError, Conversation, Turn

CONTEXT_WARNING = 0.8  # the part of the context in use from which to warn


def format_count(tokens: int) -> str:
    return f"{tokens / 1000:.1f}k" if tokens >= 1000 else str(tokens)


def format_stats(stats: ChatStats, seconds: float) -> str:
    parts = [f"{stats.reply_tokens} tokens"]
    if stats.tokens_per_second:
        parts.append(f"{stats.tokens_per_second:.0f} per second")
    parts.append(f"{seconds:.1f}s")
    if stats.cut_off:
        parts.append("cut off: no room left in the context")
    return " · ".join(parts)


class TurnView(Vertical):
    """One message with the reply to it."""

    DEFAULT_CSS = """
    TurnView {
        height: auto;
        margin-bottom: 1;

        .user { height: auto; padding: 0 1; background: $boost; border-left: thick $primary; }
        .files { height: auto; padding: 0 1; color: $text-muted; background: $boost; border-left: thick $primary; }
        .speaker { height: 1; margin-top: 1; color: $text-accent; text-style: bold; }
        .thinking {
            background: transparent; border: none; padding: 0;
            Contents { padding: 0 0 0 2; }
            CollapsibleTitle { padding: 0; color: $text-muted; }
            Static { color: $text-muted; }
        }
        Markdown { padding: 0; }
        .note { height: auto; color: $text-muted; }
        .note.error { color: $text-error; }
    }
    """

    def __init__(self, turn: Turn, model_name: str) -> None:
        super().__init__()
        self.turn = turn
        self.model_name = model_name
        self.answer = Markdown(turn.reply)
        self.thoughts = Static(turn.thinking, markup=False)
        self.thinking = Collapsible(self.thoughts, title="Thinking…", classes="thinking")
        self.note = Static(classes="note", markup=False)
        self.show_thinking()
        self.show_note(turn.note, error=turn.failed)

    def compose(self) -> ComposeResult:
        if self.turn.attachments:
            names = ", ".join(attachment.name for attachment in self.turn.attachments)
            yield Static(f"Attached: {names}", classes="files", markup=False)
        yield Static(self.turn.text, classes="user", markup=False)
        yield Static(self.model_name, classes="speaker", markup=False)
        yield self.thinking
        yield self.answer
        yield self.note

    def on_mount(self) -> None:
        # Tab goes between the tables and the chat, not through every reply.
        self.thinking.query_one(CollapsibleTitle).can_focus = False

    def show_thinking(self) -> None:
        self.thinking.display = bool(self.turn.thinking)
        self.thoughts.update(self.turn.thinking)
        if self.turn.thinking_seconds:
            self.thinking.title = f"Thought for {self.turn.thinking_seconds:.0f}s"

    def show_note(self, text: str, *, error: bool = False) -> None:
        self.note.update(text)
        self.note.set_class(error, "error")


class ChatPanel(Vertical):
    """A conversation with one model at a time; each model keeps its own history."""

    DEFAULT_CSS = """
    ChatPanel {
        border: round $foreground 30%;
        &:focus-within { border: round $primary; }

        #chat-head { height: 1; padding: 0 1; background: $panel; }
        #chat-title { width: 1fr; text-style: bold; }
        #chat-info { width: auto; max-width: 70%; color: $text-muted; }
        #chat-info.full { color: $text-warning; }
        #chat-warning { height: auto; padding: 0 1; color: $text-warning; }
        #chat-log { height: 1fr; padding: 1 1 0 1; }
        #chat-commands { height: auto; padding: 0 1; background: $panel; display: none; }
        #chat-files { height: auto; padding: 0 1; color: $text-accent; display: none; }
    }
    """
    BINDINGS = [
        ("escape", "stop_or_close", "Stop / close"),
        ("ctrl+n", "new_chat", "New"),
        ("ctrl+r", "retry", "Retry"),
        ("ctrl+o", "copy_reply", "Copy reply"),
        ("ctrl+t", "toggle_thinking", "Thinking"),
        ("f2", "app.toggle_wide_chat", "Full width"),
    ]

    class Closed(Message):
        """The user closed the panel."""

    def __init__(self, ollama: OllamaClient, *, id: str | None = None) -> None:
        super().__init__(id=id)
        self.ollama = ollama
        self.model: Model | None = None
        self.running: RunningModel | None = None  # the model, when it is in memory
        self.conversations: dict[str, Conversation] = {}
        self.reply_worker: Worker[None] | None = None
        # Attributes, not queried: the app updates the panel while it is closing too.
        self.chat_title = Static(id="chat-title", markup=False)
        self.info = Static(id="chat-info", markup=False)
        self.log_view = VerticalScroll(id="chat-log", can_focus=False)
        self.command_list = Static(id="chat-commands")
        self.files = Static(id="chat-files", markup=False)
        self.composer = Composer(id="chat-input")

    def compose(self) -> ComposeResult:
        with Horizontal(id="chat-head"):
            yield self.chat_title
            yield self.info
        yield Static(
            "This is a base model for autocomplete. Its chat replies may make no sense.",
            id="chat-warning",
        )
        yield self.log_view
        yield self.command_list
        yield self.files
        yield self.composer

    @property
    def conversation(self) -> Conversation:
        return self.conversations.setdefault(self.model.name, Conversation())

    @property
    def replying(self) -> bool:
        return self.reply_worker is not None and not self.reply_worker.is_finished

    async def open(self, model: Model, running: RunningModel | None = None) -> None:
        """Show the conversation with this model and focus the input."""
        self.display = True
        if self.model is None or model.name != self.model.name:
            await self.stop()
            self.model = model
            self.chat_title.update(model.name)
            self.query_one("#chat-warning").display = model.is_base
            await self.show_history()
            self.show_files()
        self.show_running(running)
        self.composer.focus()

    async def show_history(self) -> None:
        await self.log_view.remove_children()
        await self.log_view.mount_all(
            TurnView(turn, self.model.name) for turn in self.conversation.turns
        )
        self.log_view.anchor()
        self.show_info()

    def show_running(self, running: RunningModel | None) -> None:
        """Take note of whether the model is in memory, and with how much context."""
        self.running = running
        if self.model is not None:
            self.show_info()

    def show_info(self) -> None:
        chat = self.conversation
        parts = []
        if chat.system:
            parts.append("system prompt")
        if chat.temperature is not None:
            parts.append(f"temp {chat.temperature:g}")
        if chat.think is not None:
            parts.append("thinking on" if chat.think else "thinking off")
        limit = self.running.context_length if self.running else 0
        if chat.tokens and limit:
            parts.append(f"{format_count(chat.tokens)} of {format_count(limit)} context")
        elif chat.tokens:
            parts.append(f"{format_count(chat.tokens)} tokens")
        self.info.update(" · ".join(parts))
        self.info.set_class(bool(limit) and chat.tokens >= CONTEXT_WARNING * limit, "full")

    def show_files(self) -> None:
        names = ", ".join(attachment.name for attachment in self.conversation.pending)
        self.files.update(f"Attached: {names}  (/detach to drop)")
        self.files.display = bool(names)

    async def stop(self) -> None:
        """Stop the current reply, if any, and wait until it has wound down."""
        if self.replying:
            self.reply_worker.cancel()
            try:
                await self.reply_worker.wait()
            except WorkerCancelled:
                pass

    async def forget(self, model_name: str) -> None:
        """Drop the conversation with a model that no longer exists."""
        if self.model is not None and self.model.name == model_name:
            await self.stop()
            self.model = None
            self.close()
        self.conversations.pop(model_name, None)

    def close(self) -> None:
        self.display = False
        self.post_message(self.Closed())

    def tell(self, message: str, *, warning: bool = False) -> None:
        severity = "warning" if warning else "information"
        self.notify(message, severity=severity, markup=False)

    # Keys

    async def action_new_chat(self) -> None:
        """Start over with the same model and settings, forgetting what was said."""
        await self.stop()
        self.conversation.turns.clear()
        self.conversation.pending.clear()
        self.show_files()
        await self.show_history()

    async def action_stop_or_close(self) -> None:
        if self.replying:
            await self.stop()
        else:
            self.close()

    async def action_retry(self) -> None:
        """Ask the last message again, replacing the reply."""
        turn = await self.take_last_turn()
        if turn is not None:
            self.ask(Turn(turn.text, turn.attachments))

    def action_copy_reply(self) -> None:
        self.copy(self.conversation.last_reply, "reply")

    def action_toggle_thinking(self) -> None:
        """Show or hide what the model thought before its last reply."""
        views = [view for view in self.query(TurnView) if view.turn.thinking]
        if views:
            views[-1].thinking.collapsed = not views[-1].thinking.collapsed
        else:
            self.tell("No reply here came with thinking")

    async def take_last_turn(self) -> Turn | None:
        """Remove the last message and its reply from the conversation."""
        await self.stop()
        if not self.conversation.turns:
            self.tell("Nothing has been sent yet")
            return None
        turn = self.conversation.turns.pop()
        await self.query(TurnView).last().remove()
        self.show_info()
        return turn

    def copy(self, text: str, what: str) -> None:
        if text:
            self.app.copy_to_clipboard(text)
            self.tell(f"Copied the {what}")
        else:
            self.tell(f"There is no {what} to copy", warning=True)

    # The input

    @on(Composer.Scroll)
    def scroll_log(self, event: Composer.Scroll) -> None:
        if event.pages < 0:
            self.log_view.scroll_page_up()
        else:
            self.log_view.scroll_page_down()

    @on(TextArea.Changed)
    def show_commands(self) -> None:
        """List the commands that match while one is being typed."""
        names = matching_commands(self.composer.text)
        self.command_list.display = bool(names)
        if names:
            table = Table.grid(padding=(0, 2))
            for name in names:
                takes, about = COMMANDS[name]
                table.add_row(f"/{name} {takes}".replace("[", r"\["), about, style="dim")
            self.command_list.update(table)

    @on(Composer.Submitted)
    async def submitted(self, event: Composer.Submitted) -> None:
        text = event.text.strip()
        if not text:
            return
        # A space before the slash sends the text as it is.
        first, *rest = event.text.split(maxsplit=1)
        if event.text.startswith("/") and first[1:].isalpha():
            if first[1:] not in COMMANDS:
                self.tell(f"There is no command {first}. Type / to see them all.", warning=True)
                return
            self.composer.remember(text)
            self.composer.replace_text("")
            await getattr(self, f"command_{first[1:]}")(rest[0].strip() if rest else "")
            return
        if self.replying:
            self.tell("Wait for the reply, or press Esc to stop it")
            return  # the typed text stays in the input
        self.composer.remember(text)
        self.composer.replace_text("")
        attachments, self.conversation.pending = self.conversation.pending, []
        self.show_files()
        self.ask(Turn(text, attachments))

    # Commands: /name calls command_name with the rest of the text

    async def command_attach(self, argument: str) -> None:
        if not argument:
            self.tell("Which file? For example: /attach ~/notes.txt", warning=True)
            return
        model, chat = self.model, self.conversation
        try:
            path = Path(argument.strip("'\"")).expanduser()
            attachment = await asyncio.to_thread(Attachment.read, path)
        except (AttachmentError, RuntimeError, ValueError) as error:  # ~nobody, or a NUL
            self.tell(str(error), warning=True)
            return
        if attachment.is_image and "vision" not in model.capabilities:
            self.tell(f"{model.name} cannot see images", warning=True)
            return
        chat.pending.append(attachment)
        self.show_files()

    async def command_detach(self, _: str) -> None:
        self.conversation.pending.clear()
        self.show_files()

    async def command_retry(self, _: str) -> None:
        await self.action_retry()

    async def command_edit(self, _: str) -> None:
        turn = await self.take_last_turn()
        if turn is not None:
            self.conversation.pending = list(turn.attachments)
            self.show_files()
            self.composer.replace_text(turn.text)

    async def command_copy(self, _: str) -> None:
        self.action_copy_reply()

    async def command_code(self, _: str) -> None:
        self.copy(self.conversation.last_code, "code block")

    async def command_save(self, argument: str) -> None:
        if not self.conversation.turns:
            self.tell("There is nothing to save yet", warning=True)
            return
        safe_name = self.model.name.replace("/", "-").replace(":", "-")
        default = f"{safe_name}-{datetime.now():%Y-%m-%d-%H%M%S}.md"
        try:
            path = Path(argument.strip("'\"") or default).expanduser().absolute()
            with path.open("x", encoding="utf-8") as file:  # never replaces a file
                file.write(self.conversation.as_markdown(self.model.name))
        except FileExistsError:
            self.tell(f"{path} already exists", warning=True)
        except OSError as error:
            self.tell(f"Cannot save to {path}: {error.strerror}", warning=True)
        except (RuntimeError, ValueError) as error:
            self.tell(str(error), warning=True)
        else:
            self.tell(f"Saved to {path}")

    async def command_system(self, argument: str) -> None:
        if argument:
            self.conversation.system = "" if argument == "off" else argument
            self.show_info()
        self.tell(f"System prompt: {self.conversation.system or 'none'}")

    async def command_temp(self, argument: str) -> None:
        chat = self.conversation
        if argument == "off":
            chat.temperature = None
        elif argument:
            try:
                temperature = float(argument)
            except ValueError:
                temperature = -1
            if not 0 <= temperature <= 2:
                self.tell("The temperature is a number from 0 to 2", warning=True)
                return
            chat.temperature = temperature
        self.show_info()
        value = "the model's own" if chat.temperature is None else f"{chat.temperature:g}"
        self.tell(f"Temperature: {value}")

    async def command_think(self, argument: str) -> None:
        chat = self.conversation
        if "thinking" not in self.model.capabilities:
            self.tell(f"{self.model.name} is not a thinking model", warning=True)
        elif argument not in ("", "on", "off"):
            self.tell("Use /think on or /think off", warning=True)
        else:  # without an argument it switches; models think unless told not to
            chat.think = argument == "on" if argument else chat.think is False
            self.show_info()

    async def command_new(self, _: str) -> None:
        await self.action_new_chat()

    # The reply

    def ask(self, turn: Turn) -> None:
        self.conversation.turns.append(turn)
        self.reply_worker = self.reply(self.model, self.conversation, turn)

    @work
    async def reply(self, model: Model, chat: Conversation, turn: Turn) -> None:
        """Send the last turn and stream the answer into the log."""
        view = TurnView(turn, model.name)
        stream = Markdown.get_stream(view.answer)
        started = monotonic()
        state = "waiting for the model…" if self.running else "loading the model…"

        def show_waiting() -> None:
            if not turn.reply:
                view.show_note(f"{state} {monotonic() - started:.0f}s")

        timer = self.set_interval(1, show_waiting)
        thinking_since: float | None = None
        turn.note = "stopped"
        try:
            await self.log_view.mount(view)
            self.log_view.anchor()
            show_waiting()
            async for chunk in self.ollama.chat(
                model.name, chat.messages(), think=chat.think, temperature=chat.temperature
            ):
                if chunk.thinking:
                    if thinking_since is None:
                        thinking_since = monotonic()
                        state = "thinking…"
                        show_waiting()
                    turn.thinking += chunk.thinking
                    view.show_thinking()
                if chunk.text:
                    if not turn.reply:
                        view.show_note("")
                        if thinking_since is not None:
                            turn.thinking_seconds = monotonic() - thinking_since
                            view.show_thinking()
                    turn.reply += chunk.text
                    await stream.write(chunk.text)
                if chunk.stats:
                    turn.stats = chunk.stats
            if not turn.reply:
                turn.note = "the model sent an empty reply"
            elif turn.stats:
                turn.note = format_stats(turn.stats, monotonic() - started)
            else:
                turn.note = ""
        except OllamaError as error:
            turn.note = f"{error} (Ctrl+R to try again)"
            turn.failed = True
        finally:
            timer.stop()
            view.show_note(turn.note, error=turn.failed)
            if self.model is not None:
                self.show_info()
            await stream.stop()
