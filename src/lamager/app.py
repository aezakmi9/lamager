"""The lamager terminal interface."""

import asyncio
from collections.abc import Awaitable
from datetime import datetime

from rich.text import Text
from textual import work
from textual.app import App, ComposeResult
from textual.containers import Horizontal
from textual.widgets import DataTable, Footer, Header, Static
from textual.worker import Worker

from lamager.chat import ChatPanel
from lamager.client import Model, OllamaClient, OllamaError, PullProgress, RunningModel
from lamager.confirm import ConfirmScreen
from lamager.pull import PullScreen

REFRESH_SECONDS = 2
COLUMNS = ("", "Model", "Size", "Params", "Quant", "Capabilities", "Processor", "Unloads in")


def format_processor(model: RunningModel) -> str:
    gpu = model.gpu_percent
    if gpu == 100:
        return "GPU"
    if gpu == 0:
        return "CPU"
    return f"{gpu}% GPU / {100 - gpu}% CPU"


def format_remaining(expires_at: datetime) -> str:
    remaining = expires_at - datetime.now(expires_at.tzinfo)
    if remaining.days > 365:  # keep_alive=-1 gives a date centuries away
        return "never"
    seconds = max(0, int(remaining.total_seconds()))
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}h {minutes:02}m"
    if minutes:
        return f"{minutes}m {seconds:02}s"
    return f"{seconds}s"


def format_progress(name: str, progress: PullProgress) -> str:
    if not progress.total:
        return f"Downloading {name}: {progress.status}"
    percent = 100 * progress.completed // progress.total
    completed, total = progress.completed / 1e9, progress.total / 1e9
    return f"Downloading {name}: {percent}% ({completed:.2f} / {total:.2f} GB) · x to cancel"


def make_row(model: Model, active: RunningModel | None, activity: str | None) -> list[Text]:
    processor = activity or (format_processor(active) if active else "")
    return [
        Text("●", style="green") if active else Text("○", style="dim"),
        Text(model.name, style="bold" if active else ""),
        Text(f"{model.size / 1e9:.1f} GB", justify="right"),
        Text(model.parameters, justify="right"),
        Text(model.quantization),
        Text(", ".join(model.capabilities)),
        Text(processor, style="italic" if activity else ""),
        Text(format_remaining(active.expires_at) if active else ""),
    ]


class ModelTable(DataTable[Text]):
    # The actions live on the app; binding them here keeps them out of the chat input.
    BINDINGS = [
        ("enter", "select_cursor", "Chat"),
        ("l", "app.load_model", "Load"),
        ("u", "app.unload_model", "Unload"),
        ("d", "app.delete_model", "Delete"),
        ("p", "app.pull_model", "Download"),
        ("x", "app.cancel_pull", "Cancel download"),
    ]


class LamagerApp(App[None]):
    TITLE = "lamager"
    CSS = """
    #main { height: 1fr; }
    #models { width: 1fr; height: 1fr; }
    #chat { width: 1fr; display: none; }
    #download { height: 1; padding: 0 1; background: $primary; color: $text; display: none; }
    #status { height: 1; padding: 0 1; }
    #status.error { background: $error; color: $text; }
    """
    BINDINGS = [("q", "quit", "Quit")]

    def __init__(self, ollama: OllamaClient | None = None) -> None:
        super().__init__()
        self.ollama = ollama or OllamaClient()
        # Kept as attributes, not queried: a refresh can finish while the app is
        # closing, when these are no longer on the screen.
        self.table = ModelTable(id="models", cursor_type="row")
        self.download = Static(id="download", markup=False)
        self.pull_worker: Worker[None] | None = None
        self.status = Static("Connecting to Ollama…", id="status", markup=False)
        self.models: list[Model] = []
        self.loaded: dict[str, RunningModel] = {}
        self.activities: dict[str, str] = {}  # model name -> what we are doing to it

    def compose(self) -> ComposeResult:
        yield Header()
        with Horizontal(id="main"):
            yield self.table
            yield ChatPanel(self.ollama, id="chat")
        yield self.download
        yield self.status
        yield Footer()

    def on_mount(self) -> None:
        for column in COLUMNS:
            self.table.add_column(column, key=column)
        self.watch_ollama()

    async def on_unmount(self) -> None:
        await self.ollama.close()

    def selected_model(self) -> Model | None:
        """The model under the cursor, unless an action on it is still running."""
        position = self.table.cursor_row
        if not 0 <= position < len(self.models):
            return None
        model = self.models[position]
        if model.name in self.activities:
            self.notify(f"{model.name} is busy", severity="warning", markup=False)
            return None
        return model

    async def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
        model = self.selected_model()
        if model is None:
            return
        if not model.can_chat:
            self.notify(f"{model.name} cannot chat", severity="warning", markup=False)
            return
        await self.query_one(ChatPanel).open(model)

    def on_chat_panel_closed(self) -> None:
        self.table.focus()

    @work
    async def action_load_model(self) -> None:
        if model := self.selected_model():
            await self.perform(model, "loading…", self.ollama.load(model))

    @work
    async def action_unload_model(self) -> None:
        model = self.selected_model()
        if model is None:
            return
        if model.name not in self.loaded:
            self.notify(f"{model.name} is not loaded", markup=False)
            return
        await self.perform(model, "unloading…", self.ollama.unload(model))

    @work
    async def action_delete_model(self) -> None:
        model = self.selected_model()
        if model is None:
            return
        question = (
            f"Delete {model.name} ({model.size / 1e9:.1f} GB) from disk?\n\n"
            "This cannot be undone. Other models that share its files keep working."
        )
        if not await self.push_screen_wait(ConfirmScreen(question, "Delete")):
            return
        if await self.perform(model, "deleting…", self.delete(model)):
            await self.query_one(ChatPanel).forget(model.name)
            self.notify(f"Deleted {model.name}", markup=False)

    @property
    def pulling(self) -> bool:
        return self.pull_worker is not None and not self.pull_worker.is_finished

    @work
    async def action_pull_model(self) -> None:
        if self.pulling:
            self.notify("Another download is still running", severity="warning")
            return
        if name := await self.push_screen_wait(PullScreen()):
            self.pull_worker = self.pull(name)

    def action_cancel_pull(self) -> None:
        if self.pulling:
            self.pull_worker.cancel()
            self.notify("Download cancelled")

    @work
    async def pull(self, name: str) -> None:
        self.download.update(f"Downloading {name}: starting")
        self.download.display = True
        try:
            async for progress in self.ollama.pull(name):
                self.download.update(format_progress(name, progress))
        except OllamaError as error:
            self.notify(
                str(error), title=f"{name} not downloaded", severity="error", markup=False
            )
        else:
            self.notify(f"Downloaded {name}", markup=False)
            await self.refresh_models()
        finally:
            self.download.display = False

    async def delete(self, model: Model) -> None:
        if model.name in self.loaded:
            await self.ollama.unload(model)
        await self.ollama.delete(model.name)

    async def perform(self, model: Model, activity: str, action: Awaitable[None]) -> bool:
        """Run an action on a model, showing it in the table. Returns whether it worked."""
        self.activities[model.name] = activity
        self.show_models()
        try:
            await action
        except OllamaError as error:
            self.notify(
                str(error), title=f"{model.name} failed", severity="error", markup=False
            )
            return False
        finally:
            del self.activities[model.name]
            await self.refresh_models()
        return True

    @work
    async def watch_ollama(self) -> None:
        """Keep the table in step with Ollama until the app closes."""
        while True:
            await self.refresh_models()
            await asyncio.sleep(REFRESH_SECONDS)

    async def refresh_models(self) -> None:
        try:
            self.models, running = await asyncio.gather(
                self.ollama.models(), self.ollama.running()
            )
        except OllamaError as error:
            self.loaded = {}  # we no longer know what is loaded
            self.show_models()
            self.show_status(str(error), error=True)
            return

        self.loaded = {model.name: model for model in running}
        self.show_models()
        vram = sum(model.size_vram for model in running) / 1e9
        disk = sum(model.size for model in self.models) / 1e9
        self.show_status(
            f"{len(self.models)} installed ({disk:.1f} GB listed)"
            f" · {len(running)} running ({vram:.1f} GB VRAM)"
        )

    def show_models(self) -> None:
        table = self.table
        rows = {
            model.name: make_row(
                model, self.loaded.get(model.name), self.activities.get(model.name)
            )
            for model in self.models
        }

        if [key.value for key in table.rows] != list(rows):
            self.rebuild_table(table, rows)
            return
        for name, cells in rows.items():
            for column, cell in zip(COLUMNS, cells, strict=True):
                if table.get_cell(name, column) != cell:
                    table.update_cell(name, column, cell, update_width=True)

    def rebuild_table(self, table: DataTable, rows: dict[str, list[Text]]) -> None:
        """Replace all rows, keeping the cursor on the same model if it still exists."""
        old_names = [key.value for key in table.rows]
        position = table.cursor_row
        selected = old_names[position] if position < len(old_names) else None

        table.clear()
        for name, cells in rows.items():
            table.add_row(*cells, key=name)
        if selected in rows:
            position = table.get_row_index(selected)
        table.move_cursor(row=position)

    def show_status(self, message: str, *, error: bool = False) -> None:
        self.status.update(message)
        self.status.set_class(error, "error")
