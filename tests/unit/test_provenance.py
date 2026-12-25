"""The fallbacks a run leans on when git or a package is not where it expects."""

import subprocess
from importlib.metadata import PackageNotFoundError

import pytest

from nexus.experiments import provenance


def test_no_git_on_the_machine_is_not_a_failed_run(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("nexus.experiments.provenance.shutil.which", lambda _: None)
    assert provenance._git("rev-parse", "HEAD") is None


def test_a_git_that_fails_is_not_a_failed_run(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*_: object, **__: object) -> None:
        raise subprocess.CalledProcessError(128, "git")

    monkeypatch.setattr("nexus.experiments.provenance.shutil.which", lambda _: "/usr/bin/git")
    monkeypatch.setattr("nexus.experiments.provenance.subprocess.run", refuse)
    assert provenance._git("rev-parse", "HEAD") is None


def test_a_package_that_is_not_installed_is_recorded_as_such(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def missing(name: str) -> str:
        if name == "scipy":
            raise PackageNotFoundError(name)
        return "1.0.0"

    monkeypatch.setattr(provenance, "version", missing)
    versions = provenance._package_versions()
    assert versions["scipy"] == "not installed"
    assert versions["numpy"] == "1.0.0"
