"""What you'd need to repeat a run."""

import os
import platform
import shutil
import subprocess  # nosec B404 - only runs git with constant arguments
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from nexus import __version__
from nexus.core.compute import detect_gpus
from nexus.experiments.models import AnalysisRun

_PACKAGES = ("biopython", "numpy", "pandas", "scipy", "scikit-learn", "skops")
_REPOSITORY = Path(__file__).resolve().parents[2]


def _git(*arguments: str) -> str | None:
    executable = shutil.which("git")
    if executable is None or not (_REPOSITORY / ".git").exists():
        return None
    try:
        result = subprocess.run(  # noqa: S603  # nosec B603 - constant arguments, no shell
            [executable, "-C", str(_REPOSITORY), *arguments],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip()


def _package_versions() -> dict[str, str]:
    versions = {}
    for name in _PACKAGES:
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = "not installed"
    return versions


@lru_cache
def _process_facts() -> dict[str, Any]:
    """Cached, since the code is already loaded."""
    changes = _git("status", "--porcelain", "--untracked-files=no")
    return {
        "code": {
            "version": __version__,
            "git_commit": _git("rev-parse", "HEAD"),
            "uncommitted_changes": bool(changes) if changes is not None else None,
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "gpus": [gpu.name for gpu in detect_gpus()],
            "device": "cpu",
            "packages": _package_versions(),
        },
    }


def collect_provenance(run: AnalysisRun) -> dict[str, Any]:
    """Call it before the work starts."""
    dataset = run.dataset_version
    return {
        "run_id": str(run.id),
        "project_id": str(run.project_id),
        "kind": run.kind,
        "config": run.config,
        "dataset": {
            "dataset_id": dataset.dataset.slug,
            "version_id": str(dataset.id),
            "version": dataset.version,
            "content_sha256": dataset.content_sha256,
            "files": [
                {"name": file.name, "role": file.role, "sha256": file.sha256}
                for file in dataset.files
            ],
        },
        **_process_facts(),
    }
