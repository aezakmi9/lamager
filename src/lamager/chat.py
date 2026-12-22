"""The chat panel shown beside the model table."""

from textual import on, work
from textual.app import ComposeResult
from textual.containers import Vertical, VerticalScroll
from textual.message import Message
from textual.widgets import Input, Markdown, Static
from textual.worker import Worker, WorkerCancelled

from lamager.client import Model, OllamaClient, OllamaError


class ChatPanel(Vertical):
    """A conversation with one model at a time; each model keeps its own history."""

    DEFAULT_CSS = """
    ChatPanel {
        border: round $foreground 30%;
        &:focus-within { border: round $primary; }

        #chat-title { height: 1; padding: 0 1; background: $panel; text-style: bold; }
        #chat-warning { height: auto; padding: 0 1; color: $text-warning; }
        #chat-log { height: 1fr; padding: 0 1; }
        .user { margin: 1 0; padding: 0 1; background: $boost; }
        .note { height: auto; color: $text-muted; }
        .note.error { color: $text-error; }
    }
    """
    BINDINGS = [
        ("escape", "stop_or_close", "Stop / close chat"),
        ("ctrl+n", "new_chat", "New chat"),
    ]

    class Closed(Message):
        """The user closed the panel."""

    def __init__(self, ollama: OllamaClient, *, id: str | None = None) -> None:
        super().__init__(id=id)
        self.ollama = ollama
        self.model: Model | None = None
        self.histories: dict[str, list[dict[str, str]]] = {}
        self.reply_worker: Worker[None] | None = None

    def compose(self) -> ComposeResult:
        yield Static(id="chat-title", markup=False)
        yield Static(
            "This is a base model for autocomplete. Its chat replies may make no sense.",
            id="chat-warning",
        )
        yield VerticalScroll(id="chat-log", can_focus=False)
        yield Input(placeholder="Type a message, Enter to send", id="chat-input")

    @property
    def replying(self) -> bool:
        return self.reply_worker is not None and not self.reply_worker.is_finished

    async def open(self, model: Model) -> None:
        """Show the conversation with this model and focus the input."""
        self.display = True
        if self.model is None or model.name != self.model.name:
            await self.stop()
            self.model = model
            self.query_one("#chat-title", Static).update(f"Chat: {model.name}")
            self.query_one("#chat-warning").display = model.is_base
            await self.show_history()
        self.query_one(Input).focus()

    async def show_history(self) -> None:
        log = self.query_one("#chat-log", VerticalScroll)
        await log.remove_children()
        await log.mount_all(
            Static(message["content"], classes="user", markup=False)
            if message["role"] == "user"
            else Markdown(message["content"])
            for message in self.histories.get(self.model.name, [])
        )
        log.anchor()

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
        self.histories.pop(model_name, None)

    def close(self) -> None:
        self.display = False
        self.post_message(self.Closed())

    async def action_new_chat(self) -> None:
        """Start over with the same model, forgetting what was said."""
        await self.stop()
        self.histories.pop(self.model.name, None)
        await self.show_history()

    async def action_stop_or_close(self) -> None:
        if self.replying:
            await self.stop()
        else:
            self.close()

    @on(Input.Submitted)
    def send(self, event: Input.Submitted) -> None:
        text = event.value.strip()
        if not text or self.replying:
            return  # while a reply is running, the typed text stays in the input
        event.input.clear()
        self.reply_worker = self.reply(self.model.name, text)

    @work
    async def reply(self, model_name: str, text: str) -> None:
        """Send one message and stream the answer into the log."""
        history = self.histories.setdefault(model_name, [])
        history.append({"role": "user", "content": text})

        answer = Markdown()
        note = Static("waiting for the model…", classes="note", markup=False)
        log = self.query_one("#chat-log", VerticalScroll)
        parts: list[str] = []
        stream = Markdown.get_stream(answer)
        outcome = "stopped"
        try:
            await log.mount(Static(text, classes="user", markup=False), answer, note)
            log.anchor()
            async for chunk in self.ollama.chat(model_name, history):
                if chunk.thinking:
                    note.update("thinking…")
                if chunk.text:
                    if not parts:
                        note.update("")
                    parts.append(chunk.text)
                    await stream.write(chunk.text)
            outcome = "" if parts else "the model sent an empty reply"
        except OllamaError as error:
            outcome = str(error)
            note.add_class("error")
        finally:
            note.update(outcome)
            if parts:
                history.append({"role": "assistant", "content": "".join(parts)})
            else:
                history.pop()  # an unanswered message would confuse the next turn
            await stream.stop()
