"""What was said to a model, and what goes along with it."""

import base64
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from lamager.client import ChatStats

IMAGE_TYPES = (".png", ".jpg", ".jpeg", ".webp")
MAX_IMAGE_BYTES = 20_000_000
MAX_TEXT_BYTES = 200_000  # more would not fit in the context of a local model anyway
CODE_BLOCK = re.compile(r"^ {0,3}(`{3,}|~{3,})[^\n]*\n(.*?)^ {0,3}\1", re.DOTALL | re.MULTILINE)


class AttachmentError(Exception):
    """The file cannot be sent to a model."""


@dataclass(frozen=True, slots=True)
class Attachment:
    """A file sent along with a message: an image in base64, or plain text."""

    name: str
    content: str
    is_image: bool = False

    @classmethod
    def read(cls, path: Path) -> "Attachment":
        is_image = path.suffix.lower() in IMAGE_TYPES
        limit = MAX_IMAGE_BYTES if is_image else MAX_TEXT_BYTES
        try:
            if not path.is_file():  # reading a pipe or a device could block forever
                raise AttachmentError(f"{path} is not a file")
            with path.open("rb") as file:
                data = file.read(limit + 1)
        except OSError as error:
            raise AttachmentError(f"Cannot read {path}: {error.strerror}") from error
        if len(data) > limit:
            raise AttachmentError(f"{path.name} is too big (the limit is {limit // 1000} KB)")
        if is_image:
            return cls(path.name, base64.b64encode(data).decode(), is_image=True)
        try:
            return cls(path.name, data.decode())
        except UnicodeDecodeError as error:
            raise AttachmentError(f"{path.name} is not a text file or a known image") from error

    def as_text(self) -> str:
        """The file as a Markdown code block that its own content cannot end early."""
        longest = max(map(len, re.findall("`+", self.content)), default=0)
        fence = "`" * max(3, longest + 1)
        return f"File: {self.name}\n{fence}\n{self.content.rstrip()}\n{fence}"


@dataclass(slots=True)
class Turn:
    """One message and the reply to it."""

    text: str
    attachments: list[Attachment] = field(default_factory=list)
    reply: str = ""
    thinking: str = ""
    thinking_seconds: float = 0
    stats: ChatStats | None = None
    note: str = ""  # shown under the reply: how it went
    failed: bool = False

    def user_message(self) -> dict[str, Any]:
        texts = [a.as_text() for a in self.attachments if not a.is_image]
        message: dict[str, Any] = {
            "role": "user",
            "content": "\n\n".join(filter(None, [*texts, self.text])),
        }
        if images := [a.content for a in self.attachments if a.is_image]:
            message["images"] = images
        return message


@dataclass(slots=True)
class Conversation:
    """Everything said to one model, and how it was asked to answer."""

    turns: list[Turn] = field(default_factory=list)
    pending: list[Attachment] = field(default_factory=list)  # for the next message
    system: str = ""
    temperature: float | None = None  # None leaves it to the model
    think: bool | None = None

    def messages(self) -> list[dict[str, Any]]:
        """What to send so that the model answers the last turn."""
        messages: list[dict[str, Any]] = []
        if self.system:
            messages.append({"role": "system", "content": self.system})
        for turn in self.turns[:-1]:
            if turn.reply:  # an unanswered message would confuse the model
                messages.append(turn.user_message())
                messages.append({"role": "assistant", "content": turn.reply})
        messages.extend(turn.user_message() for turn in self.turns[-1:])
        return messages

    @property
    def last_reply(self) -> str:
        return next((turn.reply for turn in reversed(self.turns) if turn.reply), "")

    @property
    def last_code(self) -> str:
        """The last code block of the last reply."""
        blocks = CODE_BLOCK.findall(self.last_reply)
        return blocks[-1][1].rstrip("\n") if blocks else ""

    @property
    def tokens(self) -> int:
        """How much of the context the conversation took at the last reply."""
        return next((t.stats.total_tokens for t in reversed(self.turns) if t.stats), 0)

    def as_markdown(self, model_name: str) -> str:
        parts = [f"# Chat with {model_name}"]
        if self.system:
            parts.append(f"**System prompt:** {self.system}")
        for turn in self.turns:
            parts.append("## You")
            parts.extend(f"*Attached: {a.name}*" for a in turn.attachments)
            parts.append(turn.text)
            parts.append(f"## {model_name}")
            parts.append(turn.reply or "*(no reply)*")
        return "\n\n".join(filter(None, parts)) + "\n"
