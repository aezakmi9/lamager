"""The lamager terminal interface."""

import asyncio
from collections.abc import Awaitable
from datetime import datetime

from rich.text import Text
from textual import on, work
from textual.app import App, ComposeResult
from textual.containers import Horizontal, Vertical
from textual.widgets import DataTable, Footer, Static
from textual.worker import Worker

from lamager.catalogue import CATALOGUE, Suggestion
from lamager.chat import ChatPanel
from lamager.client import Model, OllamaClient, OllamaError, PullProgress, RunningModel
from lamager.confirm import ConfirmScreen
from lamager.hardware import PC, Fit, detect_pc, memory_needed
from lamager.pull import PullScreen

REFRESH_SECONDS = 2
INSTALLED_COLUMNS = ("Status", "Model", "Size", "Your PC", "Memory", "Params", "Quant", "Can do")
AVAILABLE_COLUMNS = ("Status", "Model", "Size", "Your PC", "Good for")
STATUS_WIDTH = 13  # the same in both tables, so that their columns line up
BAR_WIDTH = 24
CAPABILITY_WORDS = {"completion": "chat", "insert": "autocomplete", "embedding": "embeddings"}


def format_processor(model: RunningModel) -> str:
    gpu = model.gpu_percent
    if gpu == 100:
        return "GPU"
    if gpu == 0:
        return "CPU"
    return f"{gpu}% GPU"  # the rest is on the CPU


def format_remaining(expires_at: datetime) -> str:
    """How long until Ollama unloads the model by itself."""
    remaining = expires_at - datetime.now(expires_at.tzinfo)
    if remaining.days > 365:  # keep_alive=-1 gives a date centuries away
        return "stays loaded"
    seconds = max(0, int(remaining.total_seconds()))
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}h {minutes:02}m left"
    if minutes:
        return f"{minutes}m {seconds:02}s left"
    return f"{seconds}s left"


def format_size(size: int) -> str:
    return f"{size / 1e9:4.1f} GB"


def format_progress(name: str, progress: PullProgress) -> str:
    if not progress.total:
        return f"↓ {name}  {progress.status}"
    percent = 100 * progress.completed // progress.total
    filled = BAR_WIDTH * progress.completed // progress.total
    bar = "█" * filled + "░" * (BAR_WIDTH - filled)
    completed, total = progress.completed / 1e9, progress.total / 1e9
    return f"↓ {name}  {bar} {percent}%  {completed:.2f} / {total:.2f} GB  (x to cancel)"


def format_capabilities(model: Model) -> str:
    words = [
        CAPABILITY_WORDS.get(capability, capability)
        for capability in model.capabilities
        if not (model.is_base and capability == "completion")
    ]
    return ", ".join(words)


def fit_cell(pc: PC | None, size: int) -> Text:
    if pc is None:
        return Text("?", style="dim")
    fit = pc.fit(size)
    return Text(fit.label, style=fit.color)


def installed_row(
    model: Model,
    active: RunningModel | None,
    activity: str | None,
    name_width: int,
    pc: PC | None,
) -> list[Text]:
    if activity:
        status = Text(f"… {activity}", style="yellow")
    elif active:
        status = Text("● Loaded", style="bold green")
    else:
        status = Text("✓ Installed", style="green")
    memory = (
        f"{format_processor(active)} · {format_remaining(active.expires_at)}"
        if active
        else ""
    )
    return [
        status,
        Text(model.name.ljust(name_width), style="bold"),
        Text(format_size(model.size)),
        fit_cell(pc, model.size),
        Text(memory),
        Text(model.parameters),
        Text(model.quantization),
        Text(format_capabilities(model)),
    ]


def available_row(
    suggestion: Suggestion, download: str | None, name_width: int, pc: PC | None
) -> list[Text]:
    return [
        Text(f"↓ {download}", style="yellow") if download else Text("Not installed", style="dim"),
        Text(suggestion.name.ljust(name_width)),
        Text(format_size(suggestion.size)),
        fit_cell(pc, suggestion.size),
        Text(suggestion.about),
    ]


class ModelTable(DataTable[Text]):
    """One of two stacked tables; the arrow keys run on from one into the other."""

    # The actions live on the app; binding them here keeps them out of the chat input.

    def __init__(self, columns: tuple[str, ...], *, id: str) -> None:
        super().__init__(id=id, cursor_type="row", show_cursor=False)
        self.above: ModelTable | None = None
        self.below: ModelTable | None = None
        self.column_names = columns

    def add_named_columns(self) -> None:
        """Textual can only measure columns once the app is running."""
        for column in self.column_names:
            width = STATUS_WIDTH if column == "Status" else None
            self.add_column(column, key=column, width=width)

    # Only the table in use shows a cursor.
    def on_focus(self) -> None:
        self.show_cursor = True

    def on_blur(self) -> None:
        self.show_cursor = False

    def action_cursor_down(self) -> None:
        if self.cursor_row >= self.row_count - 1 and self.below and self.below.row_count:
            self.below.move_cursor(row=0)
            self.below.focus()
        else:
            super().action_cursor_down()

    def action_cursor_up(self) -> None:
        if self.cursor_row <= 0 and self.above and self.above.row_count:
            self.above.move_cursor(row=self.above.row_count - 1)
            self.above.focus()
        else:
            super().action_cursor_up()


class InstalledTable(ModelTable):
    BINDINGS = [
        ("enter", "select_cursor", "Chat"),
        ("l", "app.load_model", "Load"),
        ("u", "app.unload_model", "Unload"),
        ("d", "app.delete_model", "Delete"),
        ("p", "app.pull_model", "Download by name"),
        ("x", "app.cancel_pull", "Cancel download"),
    ]


class AvailableTable(ModelTable):
    BINDINGS = [
        ("enter", "select_cursor", "Download"),
        ("p", "app.pull_model", "Download by name"),
        ("x", "app.cancel_pull", "Cancel download"),
    ]


class LamagerApp(App[None]):
    TITLE = "lamager"
    CSS = """
    #top { height: 1; background: $panel; }
    #title { width: auto; padding: 0 2; background: $primary; color: $background; text-style: bold; }
    #status { width: 1fr; padding: 0 2; }
    #status.error { background: $error; color: $text; }
    #pc { width: auto; padding: 0 2; color: $text-muted; }
    #main { height: 1fr; }
    #tables { width: 11fr; }
    #chat { width: 9fr; display: none; }
    #download { height: 1; padding: 0 2; background: $panel; color: $text-warning; display: none; }

    ModelTable {
        padding: 0 1;
        background: $background;
        border: round $foreground 30%;
        border-title-style: bold;
        &:focus { border: round $primary; }
        scrollbar-size: 0 1;  /* the arrow keys still scroll sideways */
    }
    #installed { height: auto; min-height: 4; max-height: 60%; border-title-color: $success; }
    #available { height: 1fr; min-height: 4; border-title-color: $text-muted; }
    """
    BINDINGS = [("q", "quit", "Quit")]

    def __init__(self, ollama: OllamaClient | None = None, pc: PC | None = None) -> None:
        super().__init__()
        self.ollama = ollama or OllamaClient()
        self.pc = pc  # when None, found out after the start
        self.theme = "tokyo-night"
        # Kept as attributes, not queried: a refresh can finish while the app is
        # closing, when these are no longer on the screen.
        self.table = InstalledTable(INSTALLED_COLUMNS, id="installed")
        self.available = AvailableTable(AVAILABLE_COLUMNS, id="available")
        self.table.below, self.available.above = self.available, self.table
        self.chat = ChatPanel(self.ollama, id="chat")
        self.download = Static(id="download", markup=False)
        self.pull_worker: Worker[None] | None = None
        self.pull_name = ""
        self.pull_state = ""  # shown on the row of the model being downloaded
        self.status = Static("Connecting to Ollama…", id="status", markup=False)
        self.pc_info = Static(id="pc", markup=False)
        self.models: list[Model] = []
        self.suggestions: list[Suggestion] = []  # the catalogue without what is installed
        self.connected = False  # until then we do not know what is installed
        self.loaded: dict[str, RunningModel] = {}
        self.activities: dict[str, str] = {}  # model name -> what we are doing to it

    def compose(self) -> ComposeResult:
        with Horizontal(id="top"):
            yield Static("lamager", id="title")
            yield self.status
            yield self.pc_info
        with Horizontal(id="main"):
            with Vertical(id="tables"):
                yield self.table
                yield self.available
            yield self.chat
        yield self.download
        yield Footer()

    def on_mount(self) -> None:
        self.table.add_named_columns()
        self.available.add_named_columns()
        self.show_models()
        self.check_pc()
        self.watch_ollama()

    @work
    async def check_pc(self) -> None:
        # The memory of this computer says nothing about an Ollama on another one.
        if self.pc is None and self.ollama.is_local:
            self.pc_info.update("Checking your PC…")
            self.pc = await asyncio.to_thread(detect_pc)
            self.pc_info.update("")
        if self.pc is not None:
            self.pc_info.update(str(self.pc))
            self.show_models()

    def explain_fit(self, size: int) -> str:
        if self.pc is None:
            return ""
        needed = memory_needed(size) / 1e9
        return f"Needs about {needed:.1f} GB of memory. {self.pc.fit(size).explanation}"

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

    @on(DataTable.RowSelected, "#installed")
    async def chat_with_selected(self) -> None:
        model = self.selected_model()
        if model is None:
            return
        if not model.can_chat:
            self.notify(f"{model.name} cannot chat", severity="warning", markup=False)
            return
        await self.chat.open(model, self.loaded.get(model.name))

    @on(DataTable.RowSelected, "#available")
    @work
    async def download_selected(self, event: DataTable.RowSelected) -> None:
        # Asks first: a single mouse click is enough to select a row.
        suggestion = next(s for s in CATALOGUE if s.name == event.row_key.value)
        if self.refuse_second_pull():
            return
        question = f"Download {suggestion.name} ({suggestion.size / 1e9:.1f} GB)?"
        if advice := self.explain_fit(suggestion.size):
            question += f"\n\n{advice}"
        if await self.push_screen_wait(ConfirmScreen(question, "Download", danger=False)):
            self.start_pull(suggestion.name)

    def action_toggle_wide_chat(self) -> None:
        """Give the chat the whole window, or bring the tables back."""
        tables = self.query_one("#tables")
        tables.display = not tables.display

    def on_chat_panel_closed(self) -> None:
        self.query_one("#tables").display = True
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
            await self.chat.forget(model.name)
            self.notify(f"Deleted {model.name}", markup=False)

    @property
    def pulling(self) -> bool:
        return self.pull_worker is not None and not self.pull_worker.is_finished

    def refuse_second_pull(self) -> bool:
        if self.pulling:
            self.notify("Another download is still running", severity="warning")
        return self.pulling

    def start_pull(self, name: str) -> None:
        if not self.refuse_second_pull():
            self.pull_worker = self.pull(name)

    @work
    async def action_pull_model(self) -> None:
        if self.refuse_second_pull():
            return
        if name := await self.push_screen_wait(PullScreen()):
            self.start_pull(name)

    def action_cancel_pull(self) -> None:
        if self.pulling:
            self.pull_worker.cancel()
            self.notify("Download cancelled")

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        """Offer to cancel a download only while there is one."""
        return self.pulling if action == "cancel_pull" else True

    def show_pull(self, name: str, progress: PullProgress) -> None:
        self.pull_name = name
        percent = 100 * progress.completed // progress.total if progress.total else 0
        self.pull_state = f"{percent}%"
        self.download.update(format_progress(name, progress))
        self.show_models()

    @work
    async def pull(self, name: str) -> None:
        self.show_pull(name, PullProgress("starting"))
        self.download.display = True
        self.refresh_bindings()
        try:
            warned = any(s.name == name for s in CATALOGUE)  # its row already tells
            async for progress in self.ollama.pull(name):
                self.show_pull(name, progress)
                fit = self.pc.fit(progress.total) if self.pc else None
                if not warned and fit in (Fit.SLOW, Fit.TOO_BIG):
                    warned = True
                    self.notify(
                        f"{self.explain_fit(progress.total)} Press x to cancel.",
                        title=f"{name} is a big model",
                        severity="warning",
                        timeout=15,
                        markup=False,
                    )
        except OllamaError as error:
            self.notify(
                str(error), title=f"{name} not downloaded", severity="error", markup=False
            )
        else:
            self.notify(f"Downloaded {name}", markup=False)
            await self.refresh_models()
        finally:
            self.pull_name = ""
            self.download.display = False
            self.show_models()

    def on_worker_state_changed(self) -> None:
        self.refresh_bindings()  # a download may have ended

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

        self.connected = True
        self.loaded = {model.name: model for model in running}
        if self.chat.model is not None:
            self.chat.show_running(self.loaded.get(self.chat.model.name))
        self.show_models()
        if running:
            vram = sum(model.size_vram for model in running) / 1e9
            self.show_status(f"● {len(running)} loaded, using {vram:.1f} GB of VRAM")
        else:
            self.show_status("No model is loaded")

    def show_models(self) -> None:
        installed = {model.name for model in self.models}
        self.suggestions = (
            [s for s in CATALOGUE if s.name not in installed] if self.connected else []
        )
        names = [*installed, *(s.name for s in self.suggestions)]
        name_width = max(map(len, names), default=0)

        self.show_rows(
            self.table,
            {
                model.name: installed_row(
                    model,
                    self.loaded.get(model.name),
                    self.activities.get(model.name),
                    name_width,
                    self.pc,
                )
                for model in self.models
            },
        )
        self.show_rows(
            self.available,
            {
                s.name: available_row(
                    s,
                    self.pull_state if s.name == self.pull_name else None,
                    name_width,
                    self.pc,
                )
                for s in self.suggestions
            },
        )
        disk = sum(model.size for model in self.models) / 1e9
        self.table.border_title = f"✓ Installed: {len(self.models)} ({disk:.1f} GB)"
        self.available.border_title = f"Not installed: {len(self.suggestions)} suggestions"

    def show_rows(self, table: ModelTable, rows: dict[str, list[Text]]) -> None:
        if [key.value for key in table.rows] != list(rows):
            self.rebuild_table(table, rows)
            return
        for name, cells in rows.items():
            for column, cell in zip(table.columns, cells, strict=True):
                if table.get_cell(name, column) != cell:
                    table.update_cell(name, column, cell, update_width=True)

    def rebuild_table(self, table: ModelTable, rows: dict[str, list[Text]]) -> None:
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
