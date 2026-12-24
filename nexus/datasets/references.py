"""Turn a BibTeX or RIS export into a literature dataset.

Entries need a DOI or PubMed id. Citation keys mean nothing outside one person's library.
"""

import re
import unicodedata
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from nexus.core.errors import InvalidInputError
from nexus.datasets.manifest import (
    Access,
    Biology,
    DatasetManifest,
    FileRole,
    ManifestFile,
    Modality,
    Source,
    Study,
)
from nexus.datasets.records import AUTHOR_SEPARATOR

TABLE_NAME = "records.csv"
"""The name the connectors write too, so a run takes either without knowing which."""

BIBTEX_SUFFIXES = {".bib", ".bibtex"}
RIS_SUFFIXES = {".ris", ".nbib", ".txt"}
_MAX_BYTES = 20 * 1024 * 1024
_MAX_ENTRIES = 100_000
_COLUMNS = (
    "record_id",
    "title",
    "source",
    "year",
    "journal",
    "authors",
    "author_full_names",
    "doi",
    "abstract",
    "keywords",
    "url",
)
# RIS tags, as the specification names them. A field that appears twice, as authors and
# keywords do, is collected rather than overwritten.
_RIS_SINGLE = {
    "TI": "title",
    "T1": "title",
    "BT": "title",
    "PY": "year",
    "Y1": "year",
    "DA": "year",
    "JO": "journal",
    "JF": "journal",
    "T2": "journal",
    "JA": "journal",
    "DO": "doi",
    "AB": "abstract",
    "N2": "abstract",
    "UR": "url",
    "AN": "accession",
    "ID": "key",
}
_RIS_REPEATED = {"AU": "authors", "A1": "authors", "KW": "keywords"}
# BibTeX writes an accent as a command. A name is read by people and is how co-authorship is
# grouped, so M{\"u}ller has to become Müller rather than M\"uller.
_ACCENTS = {
    "`": "\u0300",
    "'": "\u0301",
    "^": "\u0302",
    '"': "\u0308",
    "~": "\u0303",
    "=": "\u0304",
    ".": "\u0307",
    "c": "\u0327",
    "v": "\u030c",
    "u": "\u0306",
    "H": "\u030b",
}
_ACCENTED = re.compile(r"\\([`'^\"~=.cvuH])\s*\{?([A-Za-z])\}?")
_LETTERS = {
    "ss": "\u00df",
    "ae": "\u00e6",
    "AE": "\u00c6",
    "oe": "\u0153",
    "OE": "\u0152",
    "aa": "\u00e5",
    "AA": "\u00c5",
    "o": "\u00f8",
    "O": "\u00d8",
    "l": "\u0142",
    "L": "\u0141",
    "i": "i",
    "j": "j",
}
_LETTER = re.compile(r"\\(ss|ae|AE|oe|OE|aa|AA|o|O|l|L|i|j)(?![A-Za-z])")
_DOI = re.compile(r"10\.\d{4,9}/[^\s\"<>]+")
_PUBMED = re.compile(r"\b(\d{7,8})\b")


@dataclass(frozen=True)
class ImportedReferences:
    manifest: DatasetManifest
    table: pd.DataFrame
    skipped: tuple[tuple[str, str], ...] = ()
    """Each entry that was left out, as its title or key and the reason."""

    def write(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self.table.to_csv(directory / TABLE_NAME, index=False, lineterminator="\n")
        (directory / "manifest.json").write_text(
            self.manifest.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )


def _fields(entry: str) -> Iterator[tuple[str, str]]:
    """Name and value pairs, respecting braces and quotes."""
    name, value = "", ""
    depth, quoted, reading_value = 0, False, False
    for character in entry:
        if not reading_value:
            if character == "=":
                reading_value = True
            elif character == ",":
                name = ""
            else:
                name += character
            continue
        if character == "{":
            depth += 1
            if depth == 1:
                continue
        elif character == "}":
            depth -= 1
            if depth == 0:
                continue
        elif character == '"' and depth == 0:
            quoted = not quoted
            continue
        elif character == "," and depth == 0 and not quoted:
            yield name.strip().lower(), value.strip()
            name, value, reading_value = "", "", False
            continue
        value += character
    if reading_value and name.strip():
        yield name.strip().lower(), value.strip()


def read_bibtex(text: str) -> list[dict[str, object]]:
    entries = []
    for match in re.finditer(r"@(\w+)\s*\{", text):
        if match.group(1).lower() in {"comment", "preamble", "string"}:
            continue
        start = match.end()
        depth, index = 1, start
        while index < len(text) and depth:
            depth += {"{": 1, "}": -1}.get(text[index], 0)
            index += 1
        body = text[start : index - 1]
        key, _, rest = body.partition(",")
        fields: dict[str, object] = {"key": key.strip(), "kind": match.group(1).lower()}
        for name, value in _fields(rest):
            if name in {"author", "editor"}:
                fields.setdefault(
                    "authors", [part.strip() for part in re.split(r"\s+and\s+", value) if part]
                )
            elif name == "keywords":
                fields["keywords"] = [part.strip() for part in re.split(r"[;,]", value) if part]
            else:
                fields[name] = value
        entries.append(fields)
    return entries


def read_ris(text: str) -> list[dict[str, object]]:
    """Also reads nbib."""
    entries: list[dict[str, object]] = []
    current: dict[str, object] = {}
    last: str | None = None
    for line in text.splitlines():
        match = re.match(r"^([A-Z][A-Z0-9])\s{1,2}-\s?(.*)$", line)
        if match is None:
            # A wrapped line continues the field above it, as long abstracts are written.
            if last and line.strip():
                current[last] = f"{current.get(last, '')} {line.strip()}".strip()
            continue
        tag, value = match.group(1), match.group(2).strip()
        if tag == "TY":
            current, last = {"kind": value}, None
            entries.append(current)
        elif tag == "ER":
            current, last = {}, None
        elif tag in _RIS_REPEATED:
            field = _RIS_REPEATED[tag]
            collected = current.setdefault(field, [])
            if isinstance(collected, list):
                collected.append(value)
            last = None
        elif tag in _RIS_SINGLE:
            field = _RIS_SINGLE[tag]
            current.setdefault(field, value)
            last = field
        else:
            last = None
    return [entry for entry in entries if entry]


def _year(value: object) -> int | None:
    """RIS writes a date, BibTeX could be anything."""
    found = re.search(r"\b(1[89]\d{2}|20\d{2}|21\d{2})\b", str(value))
    return int(found.group(1)) if found else None


def unescape(value: str) -> str:
    """Handles accent commands too."""
    value = _ACCENTED.sub(lambda match: match.group(2) + _ACCENTS[match.group(1)], value)
    value = _LETTER.sub(lambda match: _LETTERS[match.group(1)], value)
    value = unicodedata.normalize("NFC", value)
    value = value.replace("---", "\u2014").replace("--", "\u2013")
    # Whatever command is left is dropped, but the characters it protected are kept.
    value = re.sub(r"\\[A-Za-z]+\s*", "", value)
    value = re.sub(r"\\([&%$#_{}])", r"\1", value)
    return value.replace("{", "").replace("}", "")


def _text(entry: Mapping[str, object], *names: str) -> str:
    for name in names:
        value = entry.get(name)
        if isinstance(value, str) and value.strip():
            return re.sub(r"\s+", " ", unescape(value)).strip()
    return ""


def _list(entry: Mapping[str, object], name: str) -> tuple[str, ...]:
    value = entry.get(name)
    if isinstance(value, list):
        return tuple(_text({"v": str(item)}, "v") for item in value)
    return ()


def _identify(entry: Mapping[str, object]) -> tuple[str, str, str]:
    """Record id, repository and DOI. Empty strings if there are none."""
    doi = _text(entry, "doi")
    found = _DOI.search(doi) or _DOI.search(_text(entry, "url"))
    if found:
        return found.group(0).rstrip(".,;"), "doi", found.group(0).rstrip(".,;")
    for name in ("pmid", "accession", "note", "key", "id"):
        value = _text(entry, name)
        if name == "pmid" or "pubmed" in value.lower() or "pmid" in value.lower():
            pubmed = _PUBMED.search(value)
            if pubmed:
                return pubmed.group(1), "pubmed", ""
    return "", "", ""


def _row(entry: Mapping[str, object]) -> dict[str, object] | None:
    """None if it can't be identified."""
    identifier, source, doi = _identify(entry)
    title = _text(entry, "title")
    year = _year(entry.get("year", ""))
    if not identifier or not title or year is None:
        return None
    authors = _list(entry, "authors")
    return {
        "record_id": identifier,
        "title": title,
        "source": source,
        "year": year,
        "journal": _text(entry, "journal", "booktitle"),
        "authors": AUTHOR_SEPARATOR.join(authors),
        "author_full_names": AUTHOR_SEPARATOR.join(authors),
        "doi": doi,
        "abstract": _text(entry, "abstract"),
        "keywords": AUTHOR_SEPARATOR.join(_list(entry, "keywords")),
        "url": _text(entry, "url"),
    }


def _reason(entry: Mapping[str, object]) -> str:
    identifier, _, _ = _identify(entry)
    if not identifier:
        return "no DOI or PubMed identifier, so the citation cannot be looked up"
    if not _text(entry, "title"):
        return "no title"
    return "no year that could be read"


def import_references(path: Path, dataset_id: str, name: str | None = None) -> ImportedReferences:
    suffix = path.suffix.lower()
    if suffix not in BIBTEX_SUFFIXES | RIS_SUFFIXES:
        raise InvalidInputError(
            f"{path.name}: use {', '.join(sorted(BIBTEX_SUFFIXES | RIS_SUFFIXES))}"
        )
    if path.stat().st_size > _MAX_BYTES:
        raise InvalidInputError(f"{path.name}: larger than {_MAX_BYTES // 1024 // 1024} MiB")
    text = path.read_text(encoding="utf-8", errors="replace")
    format_name = "BibTeX" if suffix in BIBTEX_SUFFIXES else "RIS"
    entries = read_bibtex(text) if suffix in BIBTEX_SUFFIXES else read_ris(text)
    if not entries:
        raise InvalidInputError(f"{path.name}: no {format_name} entry was found in the file")
    if len(entries) > _MAX_ENTRIES:
        raise InvalidInputError(f"{path.name}: more than {_MAX_ENTRIES} entries")
    rows, skipped = [], []
    for entry in entries:
        row = _row(entry)
        if row is None:
            skipped.append(
                (_text(entry, "title", "key") or "an entry with no title", _reason(entry))
            )
        else:
            rows.append(row)
    if not rows:
        raise InvalidInputError(
            f"{path.name}: none of its {len(entries)} entries carries a DOI or PubMed identifier "
            "with a title and a year, so none can be registered"
        )
    table = _deduplicate(pd.DataFrame(rows, columns=list(_COLUMNS)), skipped)
    manifest = DatasetManifest(
        dataset_id=dataset_id,
        name=name or f"References imported from {path.name}",
        description=(
            f"Bibliographic records read from the {format_name} file {path.name} on "
            f"{datetime.now(UTC).date().isoformat()}. {len(table)} of {len(entries)} entries were "
            "kept; the rest carried no identifier that can be looked up, no title or no year. "
            "The records are as the file wrote them: nothing was fetched, corrected or added, so "
            "a mistake in the export is a mistake here. The selection is whoever assembled the "
            "file, which is not a search anyone can repeat."
        ),
        source=Source(
            repository="reference_export",
            accession=path.name,
            retrieved_at=datetime.now(UTC).date(),
        ),
        access=Access(
            classification="public",
            license_or_terms=(
                "The records come from a file the user supplied. Whatever terms cover the "
                "repository they were exported from cover them here."
            ),
        ),
        biology=Biology(organism="not applicable", modality=Modality.LITERATURE),
        study=Study(design=f"Reference list from {path.name}", sample_count=len(table)),
        files=[ManifestFile(name=TABLE_NAME, role=FileRole.RECORD_TABLE)],
    )
    return ImportedReferences(manifest, table, tuple(skipped))


def _deduplicate(table: pd.DataFrame, skipped: list[tuple[str, str]]) -> pd.DataFrame:
    """Keeps the first."""
    repeated = table["record_id"].duplicated()
    for _, row in table[repeated].iterrows():
        skipped.append((str(row["title"]), f"the identifier {row['record_id']} appears twice"))
    return table[~repeated].reset_index(drop=True)


def summarise(skipped: Sequence[tuple[str, str]], limit: int = 5) -> list[str]:
    return [f"{title}: {reason}" for title, reason in skipped[:limit]]
