"""Turn a MGnify study's taxon table into a dataset, summed to genus.

Only Bacteria and Archaea are kept, because 16S primers pick up chloroplasts and host too. Reads
with no genus stay under their deepest name. Check each study's own terms; see docs/DATA_SOURCES.md.
"""

import csv
import io
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx2 as httpx
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from nexus.connectors.geo import column_name
from nexus.core.errors import ToolUnavailableError
from nexus.datasets.manifest import (
    Access,
    Biology,
    DatasetManifest,
    FileRole,
    ManifestFile,
    Measurement,
    MetadataColumns,
    Modality,
    Orientation,
    Source,
    Study,
    ValueScale,
)

TABLE_NAME = "taxa.tsv"
METADATA_NAME = "samples.csv"
SOURCE = "MGnify"
BASE_URL = "https://www.ebi.ac.uk/metagenomics/api/v1"
WEB_URL = "https://www.ebi.ac.uk/metagenomics/studies/"
SAMPLE_COLUMN = "sample_id"
TAXON_COLUMN = "taxon_id"
LICENCE = (
    "EMBL-EBI adds no restriction of its own to contributed data and expects attribution to "
    "MGnify, but the submitters remain the owners, so this study's own terms govern: read its "
    "publication before redistributing it"
)
MAX_DOWNLOAD_BYTES = 200 * 1024 * 1024
MAX_PAGES = 100
_PAGE_SIZE = 100
_SSU_LABEL = "Taxonomic assignments SSU"
_KEPT_DOMAINS = {"sk__Bacteria", "sk__Archaea"}


class MgnifyQuery(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    dataset_id: str = "mgnify-study"
    study_id: str = Field(
        pattern=r"^MGYS\d{8}$", description="A MGnify study accession, such as MGYS00001188"
    )
    base_url: str = Field(default=BASE_URL, description="Overridden in tests")


@dataclass(frozen=True)
class FetchedStudy:
    manifest: DatasetManifest
    # Reads by genus, taxa in rows and sequencing runs in columns.
    table: pd.DataFrame
    # One row per run: its sample's accession and name, and what the submitters recorded.
    samples: list[dict[str, str]]
    # Reads placed outside the Bacteria and Archaea, or in no domain, by run.
    other_reads: dict[str, int]

    @property
    def sample_columns(self) -> list[str]:
        return list(self.samples[0]) if self.samples else []

    def write(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self.table.to_csv(
            directory / TABLE_NAME, sep="\t", index_label=TAXON_COLUMN, lineterminator="\n"
        )
        with (directory / METADATA_NAME).open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=self.sample_columns, lineterminator="\n")
            writer.writeheader()
            writer.writerows(self.samples)
        (directory / "manifest.json").write_text(
            self.manifest.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )


def _get(client: httpx.Client, url: str, params: dict[str, str] | None = None) -> httpx.Response:
    try:
        response = client.get(url, params=params)
        response.raise_for_status()
    except httpx.HTTPStatusError as error:
        raise ToolUnavailableError(
            f"MGnify could not serve {url}: HTTP {error.response.status_code}"
        ) from error
    except httpx.HTTPError as error:
        raise ToolUnavailableError(
            f"MGnify could not be reached at {url}: {type(error).__name__}: {error}"
        ) from error
    if len(response.content) > MAX_DOWNLOAD_BYTES:
        raise ToolUnavailableError(
            f"The file at {url} is {len(response.content)} bytes, more than the "
            f"{MAX_DOWNLOAD_BYTES} this connector accepts"
        )
    return response


def _json(client: httpx.Client, url: str, params: dict[str, str] | None = None) -> dict[str, Any]:
    try:
        document = _get(client, url, params).json()
    except ValueError as error:
        raise ToolUnavailableError(f"MGnify answered {url} with something not JSON") from error
    if not isinstance(document, dict) or "data" not in document:
        raise ToolUnavailableError(f"MGnify answered {url} without any data")
    return document


def _listed(client: httpx.Client, url: str) -> list[dict[str, Any]]:
    """Counts pages itself instead of following links from the server."""
    records: list[dict[str, Any]] = []
    for page in range(1, MAX_PAGES + 1):
        document = _json(client, url, {"page_size": str(_PAGE_SIZE), "page": str(page)})
        records.extend(document["data"])
        if page >= int(document.get("meta", {}).get("pagination", {}).get("pages", 1)):
            return records
    raise ToolUnavailableError(
        f"{url} lists more than {MAX_PAGES * _PAGE_SIZE} records, more than this connector accepts"
    )


def _table_version(downloads: list[dict[str, Any]], study_id: str) -> tuple[str, str]:
    """Newest pipeline's small-subunit table, and its version."""
    found = []
    for item in downloads:
        attributes = item.get("attributes", {})
        if attributes.get("description", {}).get("label") != _SSU_LABEL:
            continue
        name = str(item.get("id", ""))
        version = name.rpartition("_v")[2].removesuffix(".tsv")
        if version.replace(".", "").isdigit():
            found.append((tuple(int(part) for part in version.split(".")), name, version))
    if not found:
        raise ToolUnavailableError(
            f"MGnify has no small-subunit taxon table for {study_id}. Studies it has processed "
            "only with a pipeline older than version 4 have none."
        )
    _, name, version = max(found)
    return name, version


def genus_table(lineages: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Sum to genus, and count what wasn't bacterial or archaeal.

    Two genera with the same name in different families keep their parent's name too.
    """
    kept = [str(line).split(";", 1)[0] in _KEPT_DOMAINS for line in lineages.index]
    other = lineages[[not keep for keep in kept]].sum(axis=0)
    prokaryotes = lineages[kept]
    keys: list[tuple[str, str]] = []
    for line in prokaryotes.index:
        # A rank the reference leaves blank is served as its bare prefix, such as "k__".
        named = [part for part in str(line).split(";") if part.partition("__")[2]]
        depth = next((i for i, part in enumerate(named) if part.startswith("g__")), None)
        if depth is None:
            keys.append((named[-1], f"unclassified {named[-1].partition('__')[2]}"))
        else:
            keys.append((";".join(named[: depth + 1]), named[depth].partition("__")[2]))
    shared = {name for name, count in Counter(n for _, n in set(keys)).items() if count > 1}
    labels = []
    for key, name in keys:
        parent = key.split(";")[-2].partition("__")[2] if ";" in key else key.partition("__")[0]
        labels.append(f"{name} ({parent})" if name in shared else name)
    table = prokaryotes.groupby(labels, sort=True).sum()
    return table.loc[table.sum(axis=1) > 0], other


def _sample_row(run: str, sample: dict[str, Any]) -> dict[str, str]:
    attributes = sample["attributes"]
    row = {
        SAMPLE_COLUMN: run,
        "mgnify_sample": str(sample["id"]),
        "biosample": str(attributes.get("biosample") or ""),
        "sample_name": str(attributes.get("sample-name") or ""),
    }
    for item in attributes.get("sample-metadata") or []:
        row.setdefault(column_name(str(item["key"])), str(item["value"] or "").strip())
    return row


def fetch(query: MgnifyQuery, client: httpx.Client | None = None) -> FetchedStudy:
    own_client = client is None
    client = client or httpx.Client(timeout=120.0, follow_redirects=False)
    study_url = f"{query.base_url}/studies/{query.study_id}"
    try:
        study = _json(client, study_url)["data"]["attributes"]
        name, version = _table_version(_listed(client, f"{study_url}/downloads"), query.study_id)
        document = _get(client, f"{study_url}/pipelines/{version}/file/{name}").text
        samples = {str(item["id"]): item for item in _listed(client, f"{study_url}/samples")}
        analyses = _listed(client, f"{study_url}/analyses")
        publications = _listed(client, f"{study_url}/publications")
    finally:
        if own_client:
            client.close()

    try:
        lineages = pd.read_csv(io.StringIO(document), sep="\t", index_col=0, dtype={0: str})
        lineages = lineages.astype("int64")
    except (ValueError, pd.errors.ParserError) as error:
        raise ToolUnavailableError(f"{name} is not a table of read counts: {error}") from error
    if lineages.empty:
        raise ToolUnavailableError(f"{name} holds no taxa")
    table, other = genus_table(lineages)

    sample_of: dict[str, str] = {}
    for item in analyses:
        links = item.get("relationships", {})
        run = (links.get("run", {}).get("data") or {}).get("id")
        sample = (links.get("sample", {}).get("data") or {}).get("id")
        if run and sample:
            sample_of[str(run)] = str(sample)
    unknown = [run for run in table.columns if sample_of.get(str(run)) not in samples]
    if unknown:
        raise ToolUnavailableError(
            f"{len(unknown)} runs in {name} belong to no sample MGnify describes, for example "
            f"{', '.join(map(str, unknown[:3]))}"
        )
    rows = [_sample_row(str(run), samples[sample_of[str(run)]]) for run in table.columns]
    columns = list(dict.fromkeys(column for row in rows for column in row))
    rows = [{column: row.get(column, "") for column in columns} for row in rows]

    cited = "; ".join(
        f"{item['attributes'].get('pub-title')} doi:{item['attributes'].get('doi')}"
        for item in publications
    )
    title = str(study.get("study-name") or query.study_id)
    total = int(lineages.to_numpy().sum())
    organisms = {row.get("host", "") for row in rows} - {""}
    manifest = DatasetManifest(
        dataset_id=query.dataset_id,
        name=title[:500],
        description=(
            f"Reads by genus from {SOURCE}'s pipeline version {version} ({name}), downloaded on "
            f"{datetime.now(UTC).date().isoformat()}: {table.shape[1]} runs by {table.shape[0]} "
            f"taxa. {int(other.sum())} of {total} reads were placed outside the Bacteria and "
            "Archaea, or in no domain, and are left out. A read placed no deeper than a family or "
            "above is kept under that name, marked unclassified. "
            f"Submitted by {study.get('centre-name') or 'an unnamed centre'} as "
            f"{study.get('bioproject') or 'no BioProject'}. "
            f"{'Published as: ' + cited if cited else 'MGnify links no publication'}. "
            f"The submitters' abstract: {study.get('study-abstract') or 'none'}"
        )[:5000],
        source=Source(
            repository=SOURCE,
            accession=query.study_id,
            url=WEB_URL + query.study_id,
            retrieved_at=datetime.now(UTC).date(),
        ),
        access=Access(classification="public", license_or_terms=LICENCE),
        biology=Biology(
            organism=f"microbial community of {', '.join(sorted(organisms)) or 'an unnamed host'}"[
                :500
            ],
            modality=Modality.MICROBIOME,
        ),
        study=Study(design=title[:500], sample_count=table.shape[1]),
        measurement=Measurement(
            orientation=Orientation.FEATURES_BY_SAMPLES, value_scale=ValueScale.COUNTS
        ),
        metadata_columns=MetadataColumns(sample_id=SAMPLE_COLUMN),
        files=[
            ManifestFile(name=TABLE_NAME, role=FileRole.TAXON_TABLE),
            ManifestFile(name=METADATA_NAME, role=FileRole.SAMPLE_METADATA),
        ],
    )
    return FetchedStudy(
        manifest=manifest,
        table=table,
        samples=rows,
        other_reads={str(run): int(count) for run, count in other.items()},
    )
