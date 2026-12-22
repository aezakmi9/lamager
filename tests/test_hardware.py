import subprocess

import pytest

from lamager import hardware
from lamager.client import OllamaClient
from lamager.hardware import GIB, PC, Fit

LAPTOP = PC(vram=8 * GIB, ram=32 * GIB)
NO_GPU = PC(vram=0, ram=16 * GIB)


@pytest.mark.parametrize(
    ("pc", "size", "expected"),
    [
        (LAPTOP, 5.2e9, Fit.FAST),  # qwen3:8b, measured: 100% GPU
        (LAPTOP, 6.58e9, Fit.FAST),  # gemma4:e4b, measured: fits in the GPU
        (LAPTOP, 8.2e9, Fit.SLOWER),  # gemma3:12b, measured: 76% GPU
        (LAPTOP, 18.6e9, Fit.SLOW),
        (LAPTOP, 40e9, Fit.TOO_BIG),
        (NO_GPU, 1e9, Fit.SLOWER),
        (NO_GPU, 8e9, Fit.SLOW),
        (NO_GPU, 14e9, Fit.TOO_BIG),
    ],
)
def test_fit(pc, size, expected):
    assert pc.fit(int(size)) is expected


def test_nvidia_adds_up_all_gpus(monkeypatch):
    done = subprocess.CompletedProcess([], 0, stdout="8192\n4096\n")
    monkeypatch.setattr(subprocess, "run", lambda *_, **__: done)
    assert hardware.nvidia_vram() == 12 * GIB


def test_no_nvidia(monkeypatch):
    def missing(*_, **__):
        raise FileNotFoundError

    monkeypatch.setattr(subprocess, "run", missing)
    assert hardware.nvidia_vram() == 0


def test_amd(tmp_path):
    device = tmp_path / "card1" / "device"
    device.mkdir(parents=True)
    (device / "mem_info_vram_total").write_text(f"{16 * GIB}\n")
    assert hardware.amd_vram(tmp_path) == 16 * GIB


@pytest.mark.parametrize(
    ("url", "local"), [("http://127.0.0.1:11434", True), ("http://myserver:11434", False)]
)
def test_is_local(url, local):
    assert OllamaClient(url).is_local is local
