"""Read literature tables. Records without an identifier are refused; nobody could look them up."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from itertools import zip_longest
from pathlib import Path
from typing import Literal

import pandas as pd
from pydantic import BaseModel

from nexus.core.errors import InvalidInputError
from nexus.core.text import agree, many
from nexus.datasets.checks import DatasetCheck, examples
from nexus.datasets.manifest import DatasetManifest, FileRole

ID_COLUMN = "record_id"
TITLE_COLUMN = "title"
REQUIRED_COLUMNS = (ID_COLUMN, TITLE_COLUMN, "source", "year")
OPTIONAL_COLUMNS = (
    "journal",
    "authors",
    "author_full_names",
    "author_orcids",
    "doi",
    "abstract",
    "keywords",
    "mesh_terms",
    "mesh_major_terms",
    "url",
)
AUTHOR_SEPARATOR = "; "
_SUFFIXES = {".csv", ".tsv"}
_MAX_RECORDS = 100_000
_EARLIEST_YEAR = 1800


class RecordSummary(BaseModel):
    kind: Literal["records"] = "records"
    record_count: int
    with_abstract: int
    with_mesh_terms: int = 0
    earliest_year: int
    latest_year: int
    sources: list[str]


@dataclass(frozen=True)
class LiteratureRecord:
    record_id: str
    title: str
    source: str
    year: int
    journal: str = ""
    authors: tuple[str, ...] = ()
    # The same people with given names in full, where the repository has them.
    author_full_names: tuple[str, ...] = ()
    # An ORCID for each author in the same order, blank where there is none. Only a small share of
    # PubMed authors have one, so this adds to the names rather than replacing them.
    author_orcids: tuple[str, ...] = ()
    doi: str = ""
    abstract: str = ""
    keywords: tuple[str, ...] = ()
    # Terms a human indexer assigned from a controlled vocabulary, where the repository has them.
    mesh_terms: tuple[str, ...] = ()
    # Those of them the indexer marked as what the record is mainly about.
    mesh_major_terms: tuple[str, ...] = ()
    url: str = ""

    @property
    def people(self) -> tuple[str, ...]:
        """One handle per author, for telling them apart between records.

        An ORCID where the author gave one: two people of the same name then stay two people, and
        one person spelled two ways stays one. Otherwise the full name, because plenty of people
        share initials.
        """
        names = self.author_full_names or self.authors
        if not self.author_orcids:
            return names
        return tuple(
            f"orcid:{orcid}" if orcid else name
            for name, orcid in zip_longest(names, self.author_orcids[: len(names)], fillvalue="")
        )

    @property
    def text(self) -> str:
        """Title and abstract."""
        return f"{self.title} {self.abstract}".strip()


RecordCheck = DatasetCheck[list[LiteratureRecord], RecordSummary]


def _read(path: Path, name: str, check: RecordCheck) -> pd.DataFrame | None:
    separator = "\t" if Path(name).suffix.lower() == ".tsv" else ","
    try:
        table = pd.read_csv(path, sep=separator, dtype=str, keep_default_na=False)
    except UnicodeDecodeError:
        check.error("not_utf8", f"{name}: the file is not UTF-8 text")
        return None
    except (pd.errors.ParserError, pd.errors.EmptyDataError) as error:
        check.error("unreadable_table", f"{name}: {error}")
        return None
    missing = [column for column in REQUIRED_COLUMNS if column not in table.columns]
    if missing:
        check.error("missing_column", f"{name}: no column {' and no '.join(missing)}")
        return None
    if table.empty:
        check.error("empty_table", f"{name}: the file has no records")
        return None
    if len(table) > _MAX_RECORDS:
        check.error("too_many", f"{name}: more than {_MAX_RECORDS} records")
        return None
    return table


def _split(value: object, *, keep_blanks: bool = False) -> tuple[str, ...]:
    """Blanks are kept for a column that lines up with another, such as the ORCIDs."""
    if value is None or (isinstance(value, float) and value != value):
        return ()
    text = str(value)
    if not text.strip():
        return ()
    parts = [part.strip() for part in text.split(AUTHOR_SEPARATOR)]
    return tuple(parts) if keep_blanks else tuple(part for part in parts if part)


def _parse_rows(table: pd.DataFrame, check: RecordCheck) -> list[LiteratureRecord]:
    records, bad_years = [], []
    this_year = datetime.now(UTC).year
    for row in table.to_dict("records"):
        year_text = str(row["year"]).strip()
        try:
            year = int(year_text)
        except ValueError:
            bad_years.append(f"{row[ID_COLUMN]} ({year_text or 'empty'})")
            continue
        if not _EARLIEST_YEAR <= year <= this_year + 1:
            bad_years.append(f"{row[ID_COLUMN]} ({year})")
            continue
        records.append(
            LiteratureRecord(
                record_id=str(row[ID_COLUMN]).strip(),
                title=str(row[TITLE_COLUMN]).strip(),
                source=str(row["source"]).strip(),
                year=year,
                journal=str(row.get("journal", "")).strip(),
                authors=_split(row.get("authors", "")),
                author_full_names=_split(row.get("author_full_names", "")),
                author_orcids=_split(row.get("author_orcids", ""), keep_blanks=True),
                doi=str(row.get("doi", "")).strip(),
                abstract=str(row.get("abstract", "")).strip(),
                keywords=_split(row.get("keywords", "")),
                mesh_terms=_split(row.get("mesh_terms", "")),
                mesh_major_terms=_split(row.get("mesh_major_terms", "")),
                url=str(row.get("url", "")).strip(),
            )
        )
    if bad_years:
        check.error(
            "invalid_year",
            f"A year that is not a number between {_EARLIEST_YEAR} and next year: "
            f"{examples(bad_years)}",
        )
    return records


def _check_records(records: Sequence[LiteratureRecord], check: RecordCheck) -> None:
    identifiers = [record.record_id for record in records]
    if any(not name for name in identifiers):
        check.error(
            "missing_identifiers",
            "Some records have no identifier, so the article cannot be looked up",
        )
    repeated = sorted({name for name in identifiers if identifiers.count(name) > 1})
    if repeated:
        check.error("duplicate_identifiers", f"Repeated identifiers: {examples(repeated)}")
    untitled = [record.record_id for record in records if not record.title]
    if untitled:
        check.error("missing_titles", f"Records with no title: {examples(untitled)}")
    if any(not record.source for record in records):
        check.error(
            "missing_source",
            "Every record must name the repository it came from, so a citation can be traced",
        )

    titles = [record.title.casefold() for record in records]
    same_title = sorted({title for title in titles if titles.count(title) > 1})
    if same_title:
        check.warn(
            "duplicate_titles",
            f"{many(len(same_title), 'title')} "
            f"{agree(len(same_title), 'appears', 'appear')} more than once under different "
            "identifiers, as a "
            "preprint and its published version do",
        )
    dois = [record.doi.casefold() for record in records if record.doi]
    same_doi = sorted({doi for doi in dois if dois.count(doi) > 1})
    if same_doi:
        check.warn("duplicate_dois", f"The same DOI appears more than once: {examples(same_doi)}")
    without_abstract = sum(1 for record in records if not record.abstract)
    if without_abstract:
        check.warn(
            "missing_abstracts",
            f"{without_abstract} of {len(records)} records have no abstract, so term counts cover "
            "their titles only",
        )


def check_records(manifest: DatasetManifest, paths: Mapping[str, Path]) -> RecordCheck:
    check = RecordCheck()
    name = manifest.file(FileRole.RECORD_TABLE).name
    if Path(name).suffix.lower() not in _SUFFIXES:
        check.error("unsupported_format", f"{name}: use .csv or .tsv")
        return check
    table = _read(paths[name], name, check)
    if table is None:
        return check
    records = _parse_rows(table, check)
    if not records:
        if not check.errors:
            check.error("empty_table", f"{name}: the file has no records")
        return check
    _check_records(records, check)
    declared = manifest.study.sample_count
    if declared is not None and declared != len(table):
        check.error("sample_count", f"Manifest declares {declared} records, found {len(table)}")
    years = [record.year for record in records]
    check.summary = RecordSummary(
        record_count=len(records),
        with_abstract=sum(1 for record in records if record.abstract),
        with_mesh_terms=sum(1 for record in records if record.mesh_terms),
        earliest_year=min(years),
        latest_year=max(years),
        sources=sorted({record.source for record in records}),
    )
    if not check.errors:
        check.data = records
    return check


def load_records(
    manifest: DatasetManifest, paths: Mapping[str, Path], notices: list[str] | None = None
) -> list[LiteratureRecord]:
    """Raises if unusable. Warnings go into `notices`."""
    check = check_records(manifest, paths)
    if check.data is None:
        raise InvalidInputError(
            "The dataset failed validation", [issue.model_dump() for issue in check.errors]
        )
    if notices is not None:
        notices.extend(issue.message for issue in check.issues if issue.severity == "warning")
    return check.data
