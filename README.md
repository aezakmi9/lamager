# lamager

A simple terminal manager for local [Ollama](https://ollama.com) models: see what is
installed and what is not, what is loaded right now, and chat with any of them.

![Installed and not installed models, with a chat open beside them](docs/screenshot.png)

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
| `↑` `↓` | tables | Choose a model; the arrows cross from one table into the other |
| `Enter` | Installed | Chat with the model |
| `l` | Installed | Load it into memory |
| `u` | Installed | Unload it from memory, even if another program is using it |
| `d` | Installed | Delete it from disk (asks first) |
| `Enter` | Not installed | Download the model (asks first) |
| `p` | tables | Download any model by name |
| `x` | tables | Cancel the download |
| `q` | tables | Quit |
| `Enter` | chat | Send the message |
| `Esc` | chat | Stop the reply, or close the chat |
| `Ctrl+N` | chat | Start a new chat, forgetting the current one |
| `Tab` | anywhere | Switch between the tables and the chat |
| `Ctrl+Q` | anywhere | Quit |

## Good to know

- **✓ Installed** means the model is on disk. **● Loaded** means it is also in memory now.
- **Your PC** guesses how a model will run, from its size and your GPU memory and RAM:
  - **Fast**: fits completely in the GPU.
  - **Slower**: the CPU does a small part of the work.
  - **Slow**: the CPU does much of the work.
  - **Too big**: not enough memory.

  It assumes Ollama's default context; a longer one needs more memory. It shows **?** when
  Ollama runs on another computer, and on Windows, where the memory cannot be read.
- **Not installed** lists well-known models only, because Ollama has no API for its whole
  library. The list is in `src/lamager/catalogue.py`; `p` downloads anything else.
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
