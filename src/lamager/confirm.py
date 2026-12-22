"""A yes/no question shown on top of the app."""

from textual import on
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import Button, Static


class ConfirmScreen(ModalScreen[bool]):
    """Returns True only if the user explicitly agrees."""

    DEFAULT_CSS = """
    ConfirmScreen {
        align: center middle;

        #dialog { width: 60; height: auto; padding: 1 2; border: round $primary; background: $surface; }
        &.danger #dialog { border: round $error; }
        #buttons { height: auto; margin-top: 1; align-horizontal: right; }
        Button { margin-left: 2; }
    }
    """
    BINDINGS = [("y", "answer(True)", "Yes"), ("n,escape", "answer(False)", "No")]

    def __init__(self, question: str, yes_label: str, *, danger: bool = True) -> None:
        super().__init__(classes="danger" if danger else None)
        self.danger = danger
        self.question = question
        self.yes_label = yes_label

    def compose(self) -> ComposeResult:
        with Vertical(id="dialog"):
            yield Static(self.question, markup=False)
            with Horizontal(id="buttons"):
                yield Button("Cancel (n)", id="no")
                variant = "error" if self.danger else "primary"
                yield Button(f"{self.yes_label} (y)", id="yes", variant=variant)

    def on_mount(self) -> None:
        self.query_one("#no" if self.danger else "#yes").focus()

    @on(Button.Pressed)
    def pressed(self, event: Button.Pressed) -> None:
        self.dismiss(event.button.id == "yes")

    def action_answer(self, answer: bool) -> None:
        self.dismiss(answer)
