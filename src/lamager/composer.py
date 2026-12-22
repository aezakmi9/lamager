"""The box where chat messages are written."""

from textual import events
from textual.message import Message
from textual.widgets import TextArea

# name -> (what it takes, what it does)
COMMANDS = {
    "attach": ("<file>", "send an image or a text file with the next message"),
    "detach": ("", "drop the attached files"),
    "retry": ("", "get another answer to the last message"),
    "edit": ("", "take the last message back and change it"),
    "copy": ("", "copy the last reply"),
    "code": ("", "copy the last code block"),
    "save": ("[file]", "save the chat as Markdown"),
    "system": ("[text | off]", "tell the model how to behave"),
    "temp": ("[0-2 | off]", "low is predictable, high is creative"),
    "think": ("[on | off]", "let the model think before it answers"),
    "new": ("", "start over, forgetting this chat"),
}


def matching_commands(text: str) -> list[str]:
    """The commands that this unfinished input could become."""
    if not text.startswith("/"):
        return []
    return [name for name in COMMANDS if name.startswith(text[1:])]


class Composer(TextArea):
    """Enter sends; the box grows with the text and remembers what was sent."""

    DEFAULT_CSS = """
    Composer { height: auto; min-height: 3; max-height: 10; }
    """
    NEWLINE_KEYS = ("shift+enter", "alt+enter", "ctrl+j")

    class Submitted(Message):
        """The user wants to send the text."""

        def __init__(self, text: str) -> None:
            super().__init__()
            self.text = text

    class Scroll(Message):
        """The user wants to look through the chat without leaving the box."""

        def __init__(self, pages: int) -> None:
            super().__init__()
            self.pages = pages

    def __init__(self, *, id: str | None = None) -> None:
        super().__init__(
            id=id,
            placeholder="Type a message, or / for commands",
            highlight_cursor_line=False,
        )
        self.sent: list[str] = []
        self.recalled: int | None = None  # position in `sent` of the text shown

    def remember(self, text: str) -> None:
        if not self.sent or self.sent[-1] != text:
            self.sent.append(text)
        self.recalled = None

    def replace_text(self, text: str) -> None:
        self.load_text(text)
        self.move_cursor(self.document.end)

    def update_suggestion(self) -> None:
        matches = matching_commands(self.text) if len(self.text) > 1 else []
        self.suggestion = matches[0][len(self.text) - 1 :] if matches else ""

    async def _on_key(self, event: events.Key) -> None:
        if event.key == "enter":
            self.post_message(self.Submitted(self.text))
        elif event.key in self.NEWLINE_KEYS:
            self.insert("\n")
        elif event.key == "tab" and self.suggestion:
            self.insert(self.suggestion)
        else:
            return  # TextArea handles it
        event.stop()
        event.prevent_default()

    def action_cursor_up(self, select: bool = False) -> None:
        if select or not self._recall(-1):
            super().action_cursor_up(select)

    def action_cursor_down(self, select: bool = False) -> None:
        if select or not self._recall(1):
            super().action_cursor_down(select)

    def _recall(self, step: int) -> bool:
        """Go through the sent messages, unless the user is writing something new."""
        unchanged = self.recalled is not None and self.text == self.sent[self.recalled]
        if self.text and not unchanged:
            return False
        position = (self.recalled if unchanged else len(self.sent)) + step
        if position >= len(self.sent):
            self.recalled = None
            self.replace_text("")
        elif position >= 0:
            self.recalled = position
            self.replace_text(self.sent[position])
        return True

    def action_cursor_page_up(self) -> None:
        self.post_message(self.Scroll(-1))

    def action_cursor_page_down(self) -> None:
        self.post_message(self.Scroll(1))
