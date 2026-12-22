"""The lamager terminal interface."""

import asyncio
from datetime import datetime

from rich.text import Text
from textual import work
from textual.app import App, ComposeResult
from textual.containers import Horizontal
from textual.widgets import DataTable, Footer, Header, Static

from lamager.chat import ChatPanel
from lamager.client import Model, OllamaClient, OllamaError, RunningModel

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


def make_row(model: Model, active: RunningModel | None) -> list[Text]:
    return [
        Text("●", style="green") if active else Text("○", style="dim"),
        Text(model.name, style="bold" if active else ""),
        Text(f"{model.size / 1e9:.1f} GB", justify="right"),
        Text(model.parameters, justify="right"),
        Text(model.quantization),
        Text(", ".join(model.capabilities)),
        Text(format_processor(active) if active else ""),
        Text(format_remaining(active.expires_at) if active else ""),
    ]


class ModelTable(DataTable[Text]):
    BINDINGS = [("enter", "select_cursor", "Chat")]


class LamagerApp(App[None]):
    TITLE = "lamager"
    CSS = """
    #main { height: 1fr; }
    #models { width: 1fr; height: 1fr; }
    #chat { width: 1fr; display: none; }
    #status { height: 1; padding: 0 1; }
    #status.error { background: $error; color: $text; }
    """
    BINDINGS = [("q", "quit", "Quit")]

    def __init__(self) -> None:
        super().__init__()
        self.ollama = OllamaClient()
        self.models: list[Model] = []

    def compose(self) -> ComposeResult:
        yield Header()
        with Horizontal(id="main"):
            yield ModelTable(id="models", cursor_type="row")
            yield ChatPanel(self.ollama, id="chat")
        yield Static("Connecting to Ollama…", id="status", markup=False)
        yield Footer()

    def on_mount(self) -> None:
        table = self.query_one(DataTable)
        for column in COLUMNS:
            table.add_column(column, key=column)
        self.watch_ollama()

    async def on_unmount(self) -> None:
        await self.ollama.close()

    async def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
        model = next((m for m in self.models if m.name == event.row_key.value), None)
        if model is None:
            return
        if not model.can_chat:
            self.notify(f"{model.name} cannot chat", severity="warning", markup=False)
            return
        await self.query_one(ChatPanel).open(model)

    def on_chat_panel_closed(self) -> None:
        self.query_one(ModelTable).focus()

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
            self.show_models([])  # we no longer know what is loaded
            self.show_status(str(error), error=True)
            return

        self.show_models(running)
        vram = sum(model.size_vram for model in running) / 1e9
        disk = sum(model.size for model in self.models) / 1e9
        self.show_status(
            f"{len(self.models)} installed ({disk:.1f} GB listed)"
            f" · {len(running)} running ({vram:.1f} GB VRAM)"
        )

    def show_models(self, running: list[RunningModel]) -> None:
        table = self.query_one(DataTable)
        loaded = {model.name: model for model in running}
        rows = {model.name: make_row(model, loaded.get(model.name)) for model in self.models}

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
        status = self.query_one("#status", Static)
        status.update(message)
        status.set_class(error, "error")
