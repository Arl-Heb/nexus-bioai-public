"""Fetch records from PubMed with E-utilities. Fails if it can't be reached, never returns an empty
corpus.

Abstracts are usually the publisher's copyright, so don't redistribute a fetched corpus.
"""

import logging
import re
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import defusedxml.ElementTree as ElementTree
import httpx2 as httpx
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from nexus.core.errors import ToolUnavailableError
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
from nexus.datasets.records import AUTHOR_SEPARATOR, OPTIONAL_COLUMNS, REQUIRED_COLUMNS

TABLE_NAME = "records.csv"
SOURCE = "PubMed"
BASE_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
# NCBI asks that a client name itself. No personal detail is sent: no email, no user name.
TOOL_NAME = "nexus-bioai"
# Without an API key NCBI allows three requests a second.
_REQUEST_INTERVAL = 0.4
_BATCH = 200
# PubMed sends 429 and the odd 5xx, often because of someone else on the same address. Wait and
# retry.
_RETRY_AFTER = (1.0, 3.0, 9.0)
_RETRIED = {429, 500, 502, 503, 504}
_YEAR = re.compile(r"\b(?:1[5-9]|20)\d{2}\b")
_COLUMNS = [*REQUIRED_COLUMNS, *OPTIONAL_COLUMNS]
LICENCE = (
    "Metadata from NCBI E-utilities, which is a public service; abstracts remain the "
    "publishers' copyrighted text, so this corpus must not be redistributed"
)

# The HTTP client logs every address it requests at INFO, and the address carries the API key.
logging.getLogger("httpx2").setLevel(logging.WARNING)


class PubMedQuery(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    dataset_id: str = "pubmed-search"
    term: str = Field(min_length=3, max_length=500, description="A PubMed query, as typed there")
    # The service returns no more than the first 9,999 matches of a search, whatever is asked for.
    max_records: int = Field(default=200, ge=1, le=9_999)
    base_url: str = Field(default=BASE_URL, description="Overridden in tests")
    api_key: str | None = Field(default=None, description="An NCBI key raises the rate limit")


@dataclass(frozen=True)
class FetchedRecords:
    manifest: DatasetManifest
    table: pd.DataFrame
    # What the repository said it had, which can be far more than was fetched.
    total_found: int
    # Records it listed in the search but that could not be turned into a row.
    skipped: int = 0
    # What the repository said about the query, such as a phrase it ignored.
    notices: tuple[str, ...] = ()

    def write(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self.table.to_csv(directory / TABLE_NAME, index=False, lineterminator="\n")
        (directory / "manifest.json").write_text(
            self.manifest.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )


def _get(client: httpx.Client, url: str, parameters: dict[str, Any]) -> httpx.Response:
    """Network failures become ToolUnavailableError."""
    try:
        response = client.get(url, params=parameters)
        for pause in _RETRY_AFTER:
            if response.status_code not in _RETRIED:
                break
            time.sleep(pause)
            response = client.get(url, params=parameters)
        response.raise_for_status()
    except httpx.HTTPStatusError as error:
        # The client's own message quotes the full address, which carries the API key, so neither
        # that message nor the exception holding it is passed on.
        raise ToolUnavailableError(
            f"PubMed could not be reached at {url}: HTTP {error.response.status_code}"
        ) from None
    except httpx.HTTPError as error:
        raise ToolUnavailableError(
            f"PubMed could not be reached at {url}: {type(error).__name__}: {error}"
        ) from error
    return response


def _notices(body: dict[str, Any]) -> tuple[str, ...]:
    """PubMed quietly ignores terms it doesn't understand. This is where it says so."""
    found: list[str] = []
    for section in ("errorlist", "warninglist"):
        for kind, messages in (body.get(section) or {}).items():
            label = "" if kind == "outputmessages" else f"{kind}: "
            found.extend(f"{label}{message}" for message in messages)
    return tuple(found)


def _identifiers(
    client: httpx.Client, query: PubMedQuery
) -> tuple[list[str], int, tuple[str, ...]]:
    common = {"db": "pubmed", "tool": TOOL_NAME, "retmode": "json"}
    if query.api_key:
        common["api_key"] = query.api_key
    response = _get(
        client,
        f"{query.base_url}/esearch.fcgi",
        {**common, "term": query.term, "retmax": str(query.max_records), "sort": "pub_date"},
    )
    try:
        body = response.json()["esearchresult"]
        # A failed search is answered with HTTP 200 and an ERROR in place of the results.
        if "ERROR" in body:
            raise ToolUnavailableError(f"PubMed refused the search: {body['ERROR']}")
        return list(body["idlist"]), int(body.get("count", 0)), _notices(body)
    except (KeyError, ValueError, TypeError) as error:
        raise ToolUnavailableError(
            f"PubMed returned a search result that could not be read: {error}"
        ) from error


def _plain(element: Any) -> str:  # noqa: ANN401 - an XML element
    """Strip markup and line wraps."""
    return " ".join("".join(element.itertext()).split())


def _text(element: Any, path: str) -> str:  # noqa: ANN401 - an XML element
    found = element.find(path)
    return _plain(found) if found is not None else ""


def _year(article: Any) -> str:  # noqa: ANN401 - an XML element
    """First year found. Medline dates look like "1998 Dec-1999 Jan" or "Spring 2019"."""
    year = _text(article, ".//JournalIssue/PubDate/Year")
    if year:
        return year
    medline = _text(article, ".//JournalIssue/PubDate/MedlineDate")
    found = _YEAR.search(medline)
    return found.group() if found else ""


def _doi(article: Any) -> str:  # noqa: ANN401 - an XML element
    """Only the record's own list, as cited papers have DOIs too. Skips invalid ones."""
    for element in article.findall("./MedlineCitation/Article/ELocationID"):
        if element.get("EIdType") == "doi" and element.get("ValidYN", "Y") == "Y":
            return (element.text or "").strip()
    for element in article.findall("./PubmedData/ArticleIdList/ArticleId"):
        if element.get("IdType") == "doi":
            return (element.text or "").strip()
    return ""


def _orcid(author: Any) -> str:  # noqa: ANN401 - an XML element
    """PubMed writes it as a bare id, with hyphens or without, or as a URL."""
    for identifier in author.findall("./Identifier"):
        if (identifier.get("Source") or "").strip().upper() != "ORCID":
            continue
        digits = re.sub(r"[^0-9X]", "", (identifier.text or "").upper())
        if len(digits) != 16:
            continue
        return "-".join(digits[index : index + 4] for index in range(0, 16, 4))
    return ""


def _authors(article: Any) -> dict[str, str]:  # noqa: ANN401 - an XML element
    """Three ways: initials, full names, and an ORCID where the author gave one. Editors are listed
    separately in books.
    """
    names, full_names, orcids = [], [], []
    for author in article.findall("./AuthorList/Author"):
        last = _text(author, "LastName")
        initials = _text(author, "Initials")
        collective = _text(author, "CollectiveName")
        if last:
            names.append(f"{last} {initials}".strip())
            given = _text(author, "ForeName") or initials
            full_names.append(f"{last}, {given}" if given else last)
        elif collective:
            names.append(collective)
            full_names.append(collective)
        else:
            continue
        orcids.append(_orcid(author))
    return {
        "authors": AUTHOR_SEPARATOR.join(names),
        "author_full_names": AUTHOR_SEPARATOR.join(full_names),
        # Left out entirely when nobody gave one, so a column of separators is not written.
        "author_orcids": AUTHOR_SEPARATOR.join(orcids) if any(orcids) else "",
    }


def _abstract(article: Any) -> str:  # noqa: ANN401 - an XML element
    parts = []
    for section in article.findall(".//Abstract/AbstractText"):
        label = section.get("Label")
        body = _plain(section)
        if body:
            parts.append(f"{label}: {body}" if label else body)
    return " ".join(parts)


def _keywords(record: Any) -> str:  # noqa: ANN401 - an XML element
    words = (_plain(keyword) for keyword in record.findall(".//Keyword"))
    return AUTHOR_SEPARATOR.join(word for word in words if word)


def _mesh(record: Any) -> dict[str, str]:  # noqa: ANN401 - an XML element
    """All headings, and the major ones. Major if the descriptor or any qualifier is marked."""
    terms, major = [], []
    for heading in record.findall(".//MeshHeading"):
        descriptor = heading.find("./DescriptorName")
        if descriptor is None:
            continue
        name = _plain(descriptor)
        if not name:
            continue
        terms.append(name)
        marked = [descriptor, *heading.findall("./QualifierName")]
        if any(item.get("MajorTopicYN") == "Y" for item in marked):
            major.append(name)
    return {
        "mesh_terms": AUTHOR_SEPARATOR.join(terms),
        "mesh_major_terms": AUTHOR_SEPARATOR.join(major),
    }


def _article_row(record: Any) -> dict[str, str]:  # noqa: ANN401 - an XML element
    article = record.find("./MedlineCitation/Article")
    return {
        "record_id": _text(record, "./MedlineCitation/PMID"),
        "title": _text(record, "./MedlineCitation/Article/ArticleTitle"),
        "year": _year(record),
        "journal": _text(record, "./MedlineCitation/Article/Journal/Title"),
        **(_authors(article) if article is not None else {}),
        "doi": _doi(record),
        "abstract": _abstract(record),
        "keywords": _keywords(record),
        **_mesh(record),
    }


def _book_row(record: Any) -> dict[str, str]:  # noqa: ANN401 - an XML element
    """Books are laid out differently. Use the chapter's date; the book's can be decades older."""
    document = record.find("./BookDocument")
    if document is None:
        return {}
    book_title = _text(document, "./Book/BookTitle")
    return {
        "record_id": _text(document, "./PMID"),
        "title": _text(document, "./ArticleTitle") or book_title,
        "year": _text(document, "./ContributionDate/Year")
        or _text(document, "./Book/PubDate/Year"),
        "journal": book_title,
        **_authors(document),
        "doi": _text(document, "./ArticleIdList/ArticleId[@IdType='doi']"),
        "abstract": _abstract(document),
        "keywords": _keywords(document),
        **_mesh(document),
    }


def _parse(xml: str) -> list[dict[str, str]]:
    """Drops records without an id, title or year."""
    try:
        root = ElementTree.fromstring(xml)
    except ElementTree.ParseError as error:
        raise ToolUnavailableError(f"PubMed returned XML that could not be parsed: {error}") from (
            error
        )
    # A failed fetch is answered with HTTP 200 too.
    refusal = _text(root, "./ERROR")
    if refusal:
        raise ToolUnavailableError(f"PubMed refused the fetch: {refusal}")
    rows = []
    for record in root:
        if record.tag == "PubmedArticle":
            row = _article_row(record)
        elif record.tag == "PubmedBookArticle":
            row = _book_row(record)
        else:
            continue
        if not (row.get("record_id") and row["title"] and row["year"]):
            continue
        url = f"https://pubmed.ncbi.nlm.nih.gov/{row['record_id']}/"
        rows.append({**row, "source": SOURCE, "url": url})
    return rows


def fetch(query: PubMedQuery, client: httpx.Client | None = None) -> FetchedRecords:
    own_client = client is None
    client = client or httpx.Client(timeout=30.0, follow_redirects=False)
    try:
        identifiers, total, notices = _identifiers(client, query)
        rows: list[dict[str, str]] = []
        for start in range(0, len(identifiers), _BATCH):
            batch = identifiers[start : start + _BATCH]
            if start:
                time.sleep(_REQUEST_INTERVAL)
            parameters = {
                "db": "pubmed",
                "tool": TOOL_NAME,
                "retmode": "xml",
                "id": ",".join(batch),
            }
            if query.api_key:
                parameters["api_key"] = query.api_key
            rows.extend(_parse(_get(client, f"{query.base_url}/efetch.fcgi", parameters).text))
    finally:
        if own_client:
            client.close()
    if not rows:
        raise ToolUnavailableError(
            f"PubMed returned no usable record for {query.term!r}. The query may match nothing, "
            "or the service may be refusing requests."
        )
    skipped = len(identifiers) - len(rows)
    # Every branch of the parser fills every column today. The guard is here so that one which
    # stops doing so writes an empty cell rather than the text "nan".
    table = pd.DataFrame(rows, columns=_COLUMNS).fillna("")
    manifest = DatasetManifest(
        dataset_id=query.dataset_id,
        name=f"PubMed records for {query.term}",
        description=(
            f"Bibliographic records returned by NCBI E-utilities for the query {query.term!r} on "
            f"{datetime.now(UTC).date().isoformat()}. {len(table)} of {total} matching records "
            f"were fetched, newest first. {skipped} more were listed by the search but left out, "
            "because the repository did not return them or they carried no identifier, title or "
            "year. Nothing else was added or removed."
            + (f" PubMed said of the query: {'; '.join(notices)}." if notices else "")
        ),
        source=Source(
            repository=SOURCE,
            accession=query.term,
            url="https://pubmed.ncbi.nlm.nih.gov/",
            retrieved_at=datetime.now(UTC).date(),
        ),
        access=Access(classification="public", license_or_terms=LICENCE),
        biology=Biology(organism="not applicable", modality=Modality.LITERATURE),
        study=Study(design=f"Literature search: {query.term}", sample_count=len(table)),
        files=[ManifestFile(name=TABLE_NAME, role=FileRole.RECORD_TABLE)],
    )
    return FetchedRecords(manifest, table, total, skipped, notices)
