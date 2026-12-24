"""The database search without the tools: the files it writes and the errors it reports."""

import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

from nexus.core.errors import ToolUnavailableError
from nexus.datasets.sequences import ProteinSequence
from nexus.engines.proteins import search as module

SEQUENCES = [
    ProteinSequence("one", "a description", "MKV"),
    ProteinSequence("two", "", "MKW"),
]


def test_written_sequences_carry_no_description(tmp_path: Path) -> None:
    path = tmp_path / "query.fasta"
    module.write_fasta(SEQUENCES, path)
    assert path.read_bytes() == b">one\nMKV\n>two\nMKW\n"


@pytest.mark.parametrize("tool", ["blastp", "phmmer"])
def test_a_missing_tool_is_reported_clearly(tool: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(shutil, "which", lambda _: None)
    with pytest.raises(ToolUnavailableError, match="is not installed"):
        module.search(SEQUENCES, SEQUENCES, tool, 1e-3, 10, 1)  # type: ignore[arg-type]


def test_a_failing_tool_reports_its_own_last_line(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*_: Any, **__: Any) -> None:
        raise subprocess.CalledProcessError(1, "blastp", stderr="first\nBLAST engine error")

    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(subprocess, "run", fail)
    with pytest.raises(ToolUnavailableError, match="BLAST engine error"):
        module.search(SEQUENCES, SEQUENCES, "blastp", 1e-3, 10, 1)


def test_a_hanging_tool_is_stopped(monkeypatch: pytest.MonkeyPatch) -> None:
    def hang(*_: Any, **__: Any) -> None:
        raise subprocess.TimeoutExpired("blastp", module._TIMEOUT_SECONDS)

    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(subprocess, "run", hang)
    with pytest.raises(ToolUnavailableError, match="did not finish"):
        module.search(SEQUENCES, SEQUENCES, "blastp", 1e-3, 10, 1)


def test_every_core_is_requested_as_a_real_thread_count(monkeypatch: pytest.MonkeyPatch) -> None:
    """scikit-learn's n_jobs=-1 means every core, which both tools reject as a thread count."""
    seen: list[list[str]] = []

    def record(arguments: list[str], **_: Any) -> Any:
        seen.append(arguments)
        return type("Result", (), {"stdout": "", "stderr": ""})()

    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(subprocess, "run", record)
    module.search(SEQUENCES, SEQUENCES, "blastp", 1e-3, 10, -1)
    arguments = next(call for call in seen if "-num_threads" in call)
    assert int(arguments[arguments.index("-num_threads") + 1]) >= 1


def test_identifiers_never_reach_a_command_line(monkeypatch: pytest.MonkeyPatch) -> None:
    """A dataset could name a sequence anything; the tools only ever see NEXUS's own files."""
    seen: list[list[str]] = []

    def record(arguments: list[str], **_: Any) -> Any:
        seen.append(arguments)
        return type("Result", (), {"stdout": "", "stderr": ""})()

    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(subprocess, "run", record)
    hostile = [ProteinSequence("; rm -rf /", "-evalue 10", "MKV")]
    assert module.search(hostile, hostile, "blastp", 1e-3, 10, 1)[0] == []
    assert not any("rm" in argument for arguments in seen for argument in arguments)
