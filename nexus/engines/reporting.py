"""Building blocks for Markdown reports."""

import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from nexus.core.text import agree, many
from nexus.datasets.manifest import DatasetManifest

__all__ = [
    "BANNER",
    "agree",
    "bullets",
    "dataset_section",
    "escape",
    "many",
    "number",
    "reproducibility_section",
    "table",
]

_MARKDOWN_SPECIAL = re.compile(r"([\\`*_\[\]|<>&~])")
BANNER = (
    "> **Research use only.** Exploratory output that is not clinically validated. "
    "Do not use it for diagnosis or treatment."
)


def escape(value: object) -> str:
    """Escape text for Markdown, tables included."""
    if isinstance(value, list):
        value = ", ".join(map(str, value))
    return _MARKDOWN_SPECIAL.sub(r"\\\1", " ".join(str(value).split()))


def number(value: float | None, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    return f"{value:.2e}" if 0 < abs(value) < 10**-digits else f"{value:.{digits}f}"


def table(header: Sequence[str], rows: Iterable[Sequence[str]]) -> list[str]:
    lines = [header, ["---"] * len(header), *rows]
    return ["| " + " | ".join(line) + " |" for line in lines] + [""]


def bullets(items: Iterable[str]) -> list[str]:
    lines = [f"- {item}" for item in items] or ["- None"]
    return [*lines, ""]


def dataset_section(manifest: DatasetManifest, provenance: Mapping[str, Any]) -> list[str]:
    dataset = provenance["dataset"]
    return [
        "## Dataset",
        "",
        *bullets(
            [
                f"Name: {escape(manifest.name)}",
                f"Identifier: `{manifest.dataset_id}`, version {dataset['version']}",
                f"Source: {escape(manifest.source.repository)}"
                f" {escape(manifest.source.accession or '')}".rstrip(),
                f"Organism: {escape(manifest.biology.organism)}",
                f"Study design: {escape(manifest.study.design)}",
                f"Access: {manifest.access.classification}; "
                f"{escape(manifest.access.license_or_terms)}",
            ]
        ),
    ]


def reproducibility_section(provenance: Mapping[str, Any]) -> list[str]:
    code, environment = provenance["code"], provenance["environment"]
    commit = code["git_commit"] or "unknown"
    if code["uncommitted_changes"]:
        commit += " with uncommitted changes"
    packages = ", ".join(f"{name} {version}" for name, version in environment["packages"].items())
    return [
        "## Reproducibility",
        "",
        *bullets(
            [
                f"Run: `{provenance['run_id']}`",
                f"Code: NEXUS {code['version']}, commit {commit}",
                f"Python {environment['python']} on {escape(environment['platform'])}",
                f"Packages: {packages}",
                *(
                    f"Input `{file['name']}`: SHA-256 `{file['sha256']}`"
                    for file in provenance["dataset"]["files"]
                ),
            ]
        ),
        "Configuration:",
        "",
        # An empty list rendered to nothing at all, so the line read "- `covariates`: " and a
        # reader could not tell an empty setting from a broken report.
        *(
            f"- `{key}`: {escape(value) if value or value == 0 else 'none'}"
            for key, value in sorted(provenance["config"].items())
        ),
        "",
    ]
