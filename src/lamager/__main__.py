import asyncio
import sys

from lamager.client import OllamaClient, OllamaError


async def show_models() -> None:
    async with OllamaClient() as client:
        models, running = await asyncio.gather(client.models(), client.running())

    loaded = {model.name: model for model in running}
    width = max((len(model.name) for model in models), default=0)
    for model in models:
        active = loaded.get(model.name)
        print(
            "●" if active else "○",
            f"{model.name:<{width}}",
            f"{model.size / 1e9:5.1f} GB",
            f"{model.parameters:>8}",
            f"{model.quantization:<7}",
            ", ".join(model.capabilities),
            f"[{active.gpu_percent}% GPU]" if active else "",
        )
    print(f"\n{len(models)} installed, {len(running)} running")


def main() -> None:
    try:
        asyncio.run(show_models())
    except OllamaError as error:
        sys.exit(f"lamager: {error}")


if __name__ == "__main__":
    main()
