"""The box that asks which model to download."""

from textual import on
from textual.app import ComposeResult
from textual.containers import Vertical
from textual.screen import ModalScreen
from textual.widgets import Input, Static


class PullScreen(ModalScreen[str | None]):
    """Returns the name of the model to download, or None if cancelled."""

    DEFAULT_CSS = """
    PullScreen {
        align: center middle;

        #dialog { width: 60; height: auto; padding: 1 2; border: thick $primary; background: $surface; }
        Input { margin: 1 0; }
        #hint { color: $text-muted; }
    }
    """
    BINDINGS = [("escape", "cancel", "Cancel")]

    def compose(self) -> ComposeResult:
        with Vertical(id="dialog"):
            yield Static("Download which model?")
            yield Input(placeholder="qwen3:4b")
            yield Static("Names are on ollama.com/library. Enter to start, Esc to cancel.", id="hint")

    @on(Input.Submitted)
    def submitted(self, event: Input.Submitted) -> None:
        if name := event.value.strip():
            self.dismiss(name)

    def action_cancel(self) -> None:
        self.dismiss(None)
