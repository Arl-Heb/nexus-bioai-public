"""Find out what CPU, memory and GPU we have."""

import importlib.util
import os
import platform
import shutil
import subprocess  # nosec B404 - only runs nvidia-smi with constant arguments
from typing import Literal

import psutil
from pydantic import BaseModel, Field

from nexus.core.errors import GpuUnavailableError

_GPU_FIELDS = "name,driver_version,memory.total,memory.free"


class GpuInfo(BaseModel):
    name: str
    driver_version: str
    memory_total_mib: int
    memory_free_mib: int


class ComputeReport(BaseModel):
    platform: str
    processor: str
    cpu_count: int
    memory_total_bytes: int
    memory_available_bytes: int
    gpus: list[GpuInfo]
    torch_version: str | None
    torch_cuda_available: bool = Field(
        default=False, description="PyTorch is installed and reports a usable CUDA device"
    )
    device: Literal["cpu", "cuda"]
    notes: list[str]


def _positive_int(value: str) -> int:
    # nvidia-smi prints "[N/A]" for fields that a device does not report.
    return int(value) if value.isdigit() else 0


def detect_gpus() -> list[GpuInfo]:
    """Empty if nvidia-smi is missing or fails."""
    executable = shutil.which("nvidia-smi")
    if executable is None:
        return []
    try:
        result = subprocess.run(  # noqa: S603  # nosec B603 - constant arguments, no shell
            [executable, f"--query-gpu={_GPU_FIELDS}", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    rows = [[cell.strip() for cell in line.split(",")] for line in result.stdout.splitlines()]
    return [
        GpuInfo(
            name=row[0],
            driver_version=row[1],
            memory_total_mib=_positive_int(row[2]),
            memory_free_mib=_positive_int(row[3]),
        )
        for row in rows
        if len(row) == 4
    ]


def _torch_status() -> tuple[str | None, bool]:
    if importlib.util.find_spec("torch") is None:
        return None, False
    torch = importlib.import_module("torch")
    return str(torch.__version__), bool(torch.cuda.is_available())


def inspect_compute(enable_gpu: Literal["auto", "on", "off"]) -> ComputeReport:
    gpus = detect_gpus()
    torch_version, cuda = _torch_status()
    notes = []
    if enable_gpu == "off":
        notes.append("GPU use is disabled by ENABLE_GPU=off.")
    elif not cuda:
        reason = "PyTorch is not installed" if torch_version is None else "PyTorch cannot use CUDA"
        if enable_gpu == "on":
            raise GpuUnavailableError(f"ENABLE_GPU=on, but {reason}")
        notes.append(f"Using the CPU because {reason}.")
    notes.append("The current scikit-learn workflows always run on the CPU.")
    memory = psutil.virtual_memory()
    return ComputeReport(
        platform=platform.platform(),
        processor=platform.processor() or platform.machine(),
        cpu_count=os.cpu_count() or 1,
        memory_total_bytes=memory.total,
        memory_available_bytes=memory.available,
        gpus=gpus,
        torch_version=torch_version,
        torch_cuda_available=cuda,
        device="cuda" if cuda and enable_gpu != "off" else "cpu",
        notes=notes,
    )
