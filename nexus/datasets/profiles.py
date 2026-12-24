"""Validate HMMER profile libraries. Only the headers are read, HMMER does the rest."""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from nexus.core.errors import InvalidInputError
from nexus.datasets.checks import DatasetCheck, examples
from nexus.datasets.manifest import DatasetManifest, FileRole

_SUFFIXES = {".hmm", ".hmm3"}
_MAGIC = "HMMER3"
_MAX_PROFILES = 100_000


class ProfileSummary(BaseModel):
    kind: Literal["profile_library"] = "profile_library"
    profile_count: int
    format_version: str
    alphabet: str
    shortest: int
    longest: int


@dataclass(frozen=True)
class Profile:
    name: str
    length: int
    accession: str = ""
    description: str = ""


ProfileCheck = DatasetCheck[list[Profile], ProfileSummary]


def _parse(text: str, check: ProfileCheck) -> tuple[list[Profile], str, str]:
    """Header lines only, up to `HMM`."""
    profiles: list[Profile] = []
    version, alphabet = "", ""
    current: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith(_MAGIC):
            version = line.split()[0]
            if current:
                current = {}
            continue
        if line == "//":
            current = {}
            continue
        key, _, value = line.partition(" ")
        value = value.strip()
        if key in {"NAME", "ACC", "DESC", "LENG", "ALPH"}:
            current[key] = value
            if key == "ALPH" and not alphabet:
                alphabet = value
        if key == "LENG" and "NAME" in current:
            try:
                length = int(value)
            except ValueError:
                check.error(
                    "unreadable_length", f"Profile {current['NAME']!r} has length {value!r}"
                )
                continue
            profiles.append(
                Profile(
                    name=current["NAME"],
                    length=length,
                    accession=current.get("ACC", ""),
                    description=current.get("DESC", ""),
                )
            )
    return profiles, version, alphabet


def check_profiles(manifest: DatasetManifest, paths: Mapping[str, Path]) -> ProfileCheck:
    check = ProfileCheck()
    name = manifest.file(FileRole.PROFILE_LIBRARY).name
    if Path(name).suffix.lower() not in _SUFFIXES:
        check.error("unsupported_format", f"{name}: use .hmm, as hmmbuild writes it")
        return check
    try:
        text = paths[name].read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        check.error("not_utf8", f"{name}: the file is not UTF-8 text")
        return check
    if not text.lstrip().startswith(_MAGIC):
        check.error(
            "not_a_profile_library",
            f"{name}: a HMMER library starts with {_MAGIC}. A library pressed into binary "
            "indexes is not this file; register the .hmm itself",
        )
        return check
    profiles, version, alphabet = _parse(text, check)
    if not profiles:
        check.error("empty_library", f"{name}: the file holds no profile with a name and a length")
        return check
    if len(profiles) > _MAX_PROFILES:
        check.error("too_many", f"{name}: more than {_MAX_PROFILES} profiles")
        return check
    names = [item.name for item in profiles]
    repeated = {item for item in names if names.count(item) > 1}
    if repeated:
        check.error(
            "duplicate_names", f"Profiles named more than once: {examples(sorted(repeated))}"
        )
    if alphabet.lower() not in {"amino", "protein"}:
        check.error(
            "not_a_protein_library",
            f"{name}: the profiles are over the {alphabet or 'unstated'} alphabet; this search "
            "compares protein sequences",
        )
    lengths = [item.length for item in profiles]
    check.summary = ProfileSummary(
        profile_count=len(profiles),
        format_version=version,
        alphabet=alphabet,
        shortest=min(lengths),
        longest=max(lengths),
    )
    if not check.errors:
        check.data = profiles
    return check


def load_profiles(
    manifest: DatasetManifest, paths: Mapping[str, Path], notices: list[str] | None = None
) -> list[Profile]:
    """Raises if unusable. Warnings go into `notices`."""
    check = check_profiles(manifest, paths)
    if check.data is None:
        raise InvalidInputError(
            "This profile library cannot be used: "
            + "; ".join(issue.message for issue in check.errors)
        )
    if notices is not None:
        notices.extend(issue.message for issue in check.issues if issue.severity == "warning")
    return check.data


def library_path(manifest: DatasetManifest, paths: Mapping[str, Path]) -> Path:
    """For HMMER, which reads the file itself."""
    return paths[manifest.file(FileRole.PROFILE_LIBRARY).name]
