"""Guess how well a model will run on this computer.

The numbers come from loading real models of 1 to 8 GB with Ollama's default context
of 4096 tokens. They are estimates: a longer context needs more memory.
"""

import os
import platform
import subprocess
import sys
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

GIB = 2**30
CONTEXT_MEMORY = 700_000_000  # needed on top of the model file
USABLE_VRAM = 0.85  # Ollama leaves the rest of the GPU free
USABLE_RAM = 0.75  # the system and other programs need the rest
MAC_GPU_SHARE = 0.7  # Apple chips share one memory between the CPU and the GPU
SMALL_CPU_PART = 3_500_000_000  # the CPU can still handle this much at a fair speed


class Fit(Enum):
    """How a model will run: a short label, its color and an explanation."""

    FAST = ("Fast", "green", "It should fit completely in your GPU.")
    SLOWER = ("Slower", "yellow", "Your CPU will do part of the work, so it will be slower.")
    SLOW = ("Slow", "dark_orange", "Your CPU will do much of the work, so expect slow replies.")
    TOO_BIG = ("Too big", "red", "Your PC does not have enough memory for it.")

    def __init__(self, label: str, color: str, explanation: str) -> None:
        self.label = label
        self.color = color
        self.explanation = explanation


def memory_needed(model_size: int) -> int:
    return model_size + CONTEXT_MEMORY


@dataclass(frozen=True, slots=True)
class PC:
    """The memory of a computer, in bytes."""

    vram: int
    ram: int

    def fit(self, model_size: int) -> Fit:
        on_cpu = memory_needed(model_size) - self.vram * USABLE_VRAM
        if on_cpu <= 0:
            return Fit.FAST
        if on_cpu > self.ram * USABLE_RAM:
            return Fit.TOO_BIG
        return Fit.SLOWER if on_cpu <= SMALL_CPU_PART else Fit.SLOW

    def __str__(self) -> str:
        gpu = f"{self.vram / GIB:.0f} GB GPU" if self.vram else "no GPU found"
        return f"Your PC: {gpu}, {self.ram / GIB:.0f} GB RAM"


def nvidia_vram() -> int:
    # A sleeping laptop GPU takes seconds to wake up, so the timeout is generous.
    command = ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=30, check=True)
    except (OSError, subprocess.SubprocessError):
        return 0
    return sum(int(line) * 2**20 for line in result.stdout.split() if line.isdigit())


def amd_vram(drm: Path = Path("/sys/class/drm")) -> int:
    total = 0
    for path in drm.glob("card*/device/mem_info_vram_total"):
        try:
            total += int(path.read_text())
        except (OSError, ValueError):
            continue
    return total


def detect_pc() -> PC | None:
    """This computer's memory, or None where we cannot tell (such as on Windows)."""
    try:
        ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, ValueError, OSError):
        return None
    if sys.platform == "darwin" and platform.machine() == "arm64":
        vram = int(ram * MAC_GPU_SHARE)
        return PC(vram=vram, ram=ram - vram)
    return PC(vram=nvidia_vram() or amd_vram(), ram=ram)
