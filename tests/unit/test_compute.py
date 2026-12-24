import shutil
import subprocess
from typing import Any

import pytest

from nexus.core import compute
from nexus.core.errors import GpuUnavailableError


def fake_smi(monkeypatch: pytest.MonkeyPatch, output: str) -> None:
    def run(*args: Any, **_: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args, 0, stdout=output)

    monkeypatch.setattr(shutil, "which", lambda _: "nvidia-smi")
    monkeypatch.setattr(subprocess, "run", run)


def test_gpu_details_are_parsed(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_smi(monkeypatch, "NVIDIA GeForce RTX 4070 Ti, 560.94, 12282, 11000\n")
    (gpu,) = compute.detect_gpus()
    assert gpu.name == "NVIDIA GeForce RTX 4070 Ti"
    assert gpu.memory_total_mib == 12282


def test_unreported_memory_does_not_crash(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_smi(monkeypatch, "Some GPU, 1.0, [N/A], [N/A]\n")
    assert compute.detect_gpus()[0].memory_total_mib == 0


def test_broken_driver_means_no_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*_: Any, **__: Any) -> None:
        raise subprocess.CalledProcessError(9, "nvidia-smi")

    monkeypatch.setattr(shutil, "which", lambda _: "nvidia-smi")
    monkeypatch.setattr(subprocess, "run", fail)
    assert compute.detect_gpus() == []


def test_device_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(compute, "detect_gpus", list)
    monkeypatch.setattr(compute, "_torch_status", lambda: ("2.9", True))
    assert compute.inspect_compute("auto").device == "cuda"
    assert compute.inspect_compute("off").device == "cpu"
    monkeypatch.setattr(compute, "_torch_status", lambda: (None, False))
    assert compute.inspect_compute("auto").device == "cpu"
    with pytest.raises(GpuUnavailableError, match="not installed"):
        compute.inspect_compute("on")
