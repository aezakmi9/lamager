# lamager

A simple terminal manager for local [Ollama](https://ollama.com) models: see what is
installed, what is loaded right now, and chat with any of them.

![The model table with a chat open beside it](docs/screenshot.png)

## Install

You need [uv](https://docs.astral.sh/uv/) and a running Ollama.

```sh
uv tool install git+https://github.com/aezakmi9/lamager
lamager
```

Or run it from a copy of the repository:

```sh
git clone https://github.com/aezakmi9/lamager
cd lamager
uv run lamager
```

lamager connects to `127.0.0.1:11434`. Set `OLLAMA_HOST` to use another address.

## Keys

| Key | Where | Action |
|---|---|---|
| `↑` `↓` | table | Choose a model |
| `Enter` | table | Chat with the model |
| `l` | table | Load it into memory |
| `u` | table | Unload it from memory, even if another program is using it |
| `d` | table | Delete it from disk (asks first) |
| `p` | table | Download a model by name |
| `x` | table | Cancel the download |
| `q` | table | Quit |
| `Enter` | chat | Send the message |
| `Esc` | chat | Stop the reply, or close the chat |
| `Ctrl+N` | chat | Start a new chat, forgetting the current one |
| `Tab` | anywhere | Switch between the table and the chat |
| `Ctrl+Q` | anywhere | Quit |

## Good to know

- ● marks a loaded model, ○ one that is only on disk.
- Each model keeps its own conversation until you quit. Nothing is saved to disk.
- One download runs at a time. Quitting stops it.
- Embedding models cannot chat. Base models can, but they are made for autocomplete.
- The installed total adds up the listed sizes. Models that share files use less disk.
- The VRAM figure is what Ollama reports, which can be lower than the real use.

## Tests

```sh
uv run pytest
```

The tests use a fake Ollama, so they need no GPU and never touch your models.

## License

[MIT](LICENSE)
