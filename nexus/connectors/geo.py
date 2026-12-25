"""Turn a GEO series matrix into an expression dataset.

Sample columns are the submitter's own characteristics; nothing is inferred. NCBI adds no
restrictions but submitters might, so check each study. See docs/DATA_SOURCES.md.
"""

import csv
import gzip
import io
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import httpx2 as httpx
from pydantic import BaseModel, ConfigDict, Field

from nexus.core.errors import ToolUnavailableError
from nexus.core.text import agree, many
from nexus.datasets.features import ENTREZ_COLUMN, FEATURE_COLUMN, GENE_COLUMN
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

MATRIX_NAME = "matrix.tsv"
ANNOTATION_NAME = "features.csv"
METADATA_NAME = "samples.csv"
SOURCE = "GEO"
BASE_URL = "https://ftp.ncbi.nlm.nih.gov/geo/series"
PLATFORM_BASE_URL = "https://ftp.ncbi.nlm.nih.gov/geo/platforms"
WEB_URL = "https://www.ncbi.nlm.nih.gov/geo/"
SAMPLE_COLUMN = "sample_id"
LICENCE = (
    "NCBI places no restriction on the use or distribution of the data in its molecular databases, "
    "but submitters may claim rights NCBI cannot pass on, so this study's own terms govern: see "
    "the contributors and consent statement in this dataset's description"
)
# The compressed file, and the table once it is expanded.
MAX_DOWNLOAD_BYTES = 200 * 1024 * 1024
MAX_EXPANDED_BYTES = 2 * 1024 * 1024 * 1024
_TABLE_BEGIN = "!series_matrix_table_begin"
_PLATFORM_TABLE_BEGIN = "!platform_table_begin"
_PLATFORM_TABLE_END = "!platform_table_end"
# The column of a GEO platform annotation that names the probe, and the one that names its gene.
_ANNOTATION_ID = "ID"
_ANNOTATION_GENE = "Gene symbol"
# GEO's own column for the Entrez gene identifier, which outlasts a renamed symbol.
_ANNOTATION_ENTREZ = "Gene ID"
_TABLE_END = "!series_matrix_table_end"
_CHARACTERISTIC = "!Sample_characteristics_ch1"
_SERIES_FIELDS = (
    "title",
    "summary",
    "overall_design",
    "type",
    "contributor",
    "pubmed_id",
    "platform_id",
)
_COLUMN = re.compile(r"[^a-z0-9]+")


def range_directory(accession: str) -> str:
    """GSE121812 lives under GSE121nnn."""
    prefix, digits = accession[:3], accession[3:]
    return f"{prefix}{digits[:-3]}nnn" if len(digits) > 3 else f"{prefix}nnn"


def annotation_url(platform_id: str, base_url: str = PLATFORM_BASE_URL) -> str:
    directory = range_directory(platform_id)
    return f"{base_url}/{directory}/{platform_id}/annot/{platform_id}.annot.gz"


def matrix_url(series_id: str, base_url: str = BASE_URL, platform: str | None = None) -> str:
    stem = f"{series_id}-{platform}" if platform else series_id
    return f"{base_url}/{range_directory(series_id)}/{series_id}/matrix/{stem}_series_matrix.txt.gz"


def column_name(text: str) -> str:
    """Lower-cased and joined with underscores."""
    return _COLUMN.sub("_", text.strip().lower()).strip("_") or "characteristic"


class GeoQuery(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    dataset_id: str = "geo-series"
    series_id: str = Field(
        pattern=r"^GSE\d{1,9}$", description="A GEO series accession, such as GSE121812"
    )
    value_scale: ValueScale = Field(
        description=(
            "What the values are: counts, linear or log2. A series matrix does not state this, "
            "and it is never guessed, so whoever fetches the study has to say which it is"
        )
    )
    platform: str | None = Field(
        default=None,
        pattern=r"^GPL\d{1,9}$",
        description="Required for a series run on several platforms, which GEO splits by platform",
    )
    subject_column: str | None = Field(
        default=None,
        description=(
            "One of the submitters' own characteristic columns that identifies the subject, where "
            "they recorded one, so that a subject's samples are never split across a fold. GEO "
            "has no standard field for it, and it is never inferred"
        ),
    )
    gene_symbols: bool = Field(
        default=False,
        description=(
            "Also download the platform's own annotation and write the gene symbol and Entrez "
            "gene id of each feature, so that this study can be compared with a study on "
            "another platform"
        ),
    )
    base_url: str = Field(default=BASE_URL, description="Overridden in tests")
    platform_base_url: str = Field(default=PLATFORM_BASE_URL, description="Overridden in tests")


@dataclass(frozen=True)
class FetchedSeries:
    manifest: DatasetManifest
    # The value table as the series matrix carried it: features in rows, samples in columns.
    matrix: str
    # One row per sample: its accession, title, source and every characteristic the submitter gave.
    samples: list[dict[str, str]]
    # The series' own header lines, by field name.
    series: dict[str, list[str]]
    # Samples the header named but the value table held nothing for.
    samples_without_values: tuple[str, ...] = ()
    # Each feature of the matrix and the gene the platform says it measures, where asked for.
    annotation: tuple[tuple[str, str, str], ...] | None = None

    @property
    def sample_columns(self) -> list[str]:
        return list(self.samples[0]) if self.samples else []

    def write(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        (directory / MATRIX_NAME).write_text(self.matrix, encoding="utf-8", newline="\n")
        with (directory / METADATA_NAME).open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=self.sample_columns, lineterminator="\n")
            writer.writeheader()
            writer.writerows(self.samples)
        if self.annotation is not None:
            with (directory / ANNOTATION_NAME).open("w", encoding="utf-8", newline="") as handle:
                rows = csv.writer(handle, lineterminator="\n")
                rows.writerow([FEATURE_COLUMN, GENE_COLUMN, ENTREZ_COLUMN])
                rows.writerows(self.annotation)
        (directory / "manifest.json").write_text(
            self.manifest.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )


_NO_MATRIX = (
    "GEO has no series matrix at {url}. A series run on several platforms is served one file per "
    "platform, which needs the platform to be named."
)


def _download(client: httpx.Client, url: str, missing: str = _NO_MATRIX) -> str:
    """Refused, not truncated, when it's too big."""
    try:
        response = client.get(url)
        if response.status_code == 404:
            raise ToolUnavailableError(missing.format(url=url))
        response.raise_for_status()
    except httpx.HTTPStatusError as error:
        raise ToolUnavailableError(
            f"GEO could not be reached at {url}: HTTP {error.response.status_code}"
        ) from error
    except httpx.HTTPError as error:
        raise ToolUnavailableError(
            f"GEO could not be reached at {url}: {type(error).__name__}: {error}"
        ) from error
    body = response.content
    if len(body) > MAX_DOWNLOAD_BYTES:
        raise ToolUnavailableError(
            f"The file at {url} is {len(body)} bytes, more than the {MAX_DOWNLOAD_BYTES} this "
            "connector accepts"
        )
    try:
        with gzip.GzipFile(fileobj=io.BytesIO(body)) as handle:
            expanded = handle.read(MAX_EXPANDED_BYTES + 1)
    except (OSError, EOFError) as error:
        raise ToolUnavailableError(
            f"The file at {url} could not be expanded as gzip: {error}"
        ) from error
    if len(expanded) > MAX_EXPANDED_BYTES:
        raise ToolUnavailableError(
            f"The table at {url} expands past the {MAX_EXPANDED_BYTES} bytes this connector accepts"
        )
    return expanded.decode("utf-8", errors="replace")


def _values(line: str) -> list[str]:
    """Tab separated, each one quoted."""
    _, _, rest = line.partition("\t")
    return [value.strip().strip('"').strip() for value in rest.split("\t")] if rest else []


def _split(document: str, url: str) -> tuple[dict[str, list[list[str]]], str]:
    """Header lines by field, and the table between the markers."""
    header: dict[str, list[list[str]]] = {}
    table: list[str] = []
    in_table = False
    for line in document.splitlines():
        if line.startswith(_TABLE_BEGIN):
            in_table = True
            continue
        if line.startswith(_TABLE_END):
            in_table = False
            continue
        if in_table:
            if line.strip():
                table.append(line)
        elif line.startswith("!"):
            field = line.split("\t", 1)[0].lstrip("!")
            header.setdefault(field, []).append(_values(line))
    if not table:
        raise ToolUnavailableError(
            f"The series matrix at {url} holds no value table. A series whose samples were never "
            "given processed values has none, and GEO serves the header alone."
        )
    if len(table) < 2:
        raise ToolUnavailableError(f"The value table at {url} holds a header but no features")
    return header, "\n".join(table) + "\n"


def _drop_empty(matrix: str, url: str) -> tuple[str, list[str]]:
    """GEO lists samples measured on other platforms too, with empty columns. Drop them."""
    rows = [line.split("\t") for line in matrix.splitlines()]
    head, body = rows[0], rows[1:]
    empty = [
        index
        for index in range(1, len(head))
        if all(index >= len(row) or not row[index].strip() for row in body)
    ]
    if not empty:
        return matrix, []
    dropped = [head[index].strip().strip('"') for index in empty]
    if len(dropped) == len(head) - 1:
        raise ToolUnavailableError(f"The value table at {url} is empty for every sample")
    keep = [index for index in range(len(head)) if index not in set(empty)]
    rebuilt = ["\t".join(row[index] if index < len(row) else "" for index in keep) for row in rows]
    return "\n".join(rebuilt) + "\n", dropped


def _samples(header: dict[str, list[list[str]]], url: str) -> list[dict[str, str]]:
    """File each value under its own key, not its position. Submitters don't always use the same
    keys.
    """
    accessions = header.get("Sample_geo_accession", [[]])[0]
    if not accessions:
        raise ToolUnavailableError(f"The series matrix at {url} names no samples")
    titles = header.get("Sample_title", [[]])[0]
    sources = header.get("Sample_source_name_ch1", [[]])[0]
    rows: list[dict[str, str]] = [
        {
            SAMPLE_COLUMN: accession,
            "title": titles[index] if index < len(titles) else "",
            "source_name": sources[index] if index < len(sources) else "",
        }
        for index, accession in enumerate(accessions)
    ]
    columns: list[str] = []
    for line in header.get(_CHARACTERISTIC.lstrip("!"), []):
        for index, text in enumerate(line):
            if index >= len(rows) or not text:
                continue
            key, separator, value = text.partition(":")
            # Some submitters write a characteristic as plain text with no key at all.
            name = column_name(key) if separator else "characteristic"
            if name not in columns:
                columns.append(name)
            rows[index].setdefault(name, (value if separator else text).strip())
    for row in rows:
        for name in columns:
            row.setdefault(name, "")
    return rows


def _organism(header: dict[str, list[list[str]]]) -> str:
    found = {value for value in header.get("Sample_organism_ch1", [[]])[0] if value}
    if len(found) == 1:
        return found.pop()
    return f"various ({len(found)} organisms)" if found else "unknown"


def _first(header: dict[str, list[list[str]]], field: str) -> str:
    values = header.get(field, [[]])[0]
    return values[0] if values else ""


def _described(header: dict[str, list[list[str]]], series_id: str) -> str:
    """Includes anything it says about consent."""
    parts = [f"{series_id}: {_first(header, 'Series_title') or 'no title'}."]
    contributors = [line[0] for line in header.get("Series_contributor", []) if line]
    if contributors:
        named = ", ".join(name.replace(",,", " ").replace(",", " ") for name in contributors)
        parts.append(f"Contributed by {named}.")
    for field, label in (("Series_type", "Study type"), ("Series_platform_id", "Platform")):
        value = _first(header, field)
        if value:
            parts.append(f"{label}: {value}.")
    summary = _first(header, "Series_summary")
    if summary:
        parts.append(f"The submitters' summary: {summary}")
    consent = _first(header, "Sample_growth_protocol_ch1")
    if consent and any(word in consent.lower() for word in ("consent", "ethic", "approv")):
        parts.append(f"The submitters stated: {consent}")
    return " ".join(parts)


def _annotation(document: str, url: str) -> tuple[dict[str, tuple[str, str]], str]:
    """Probe, gene symbol, Entrez id. A probe with no symbol keeps an empty one."""
    date = ""
    rows: dict[str, tuple[str, str]] = {}
    columns: list[str] | None = None
    in_table = False
    for line in document.splitlines():
        if line.startswith(_PLATFORM_TABLE_BEGIN):
            in_table = True
            continue
        if line.startswith(_PLATFORM_TABLE_END):
            break
        if not in_table:
            if line.startswith("!Annotation_date"):
                date = line.partition("=")[2].strip()
            continue
        values = line.split("\t")
        if columns is None:
            columns = [value.strip() for value in values]
            missing = {_ANNOTATION_ID, _ANNOTATION_GENE} - set(columns)
            if missing:
                raise ToolUnavailableError(
                    f"The annotation at {url} has no {' or '.join(sorted(missing))} column, so "
                    "the gene of each feature cannot be read from it"
                )
            continue
        row = dict(zip(columns, (value.strip() for value in values), strict=False))
        probe = row.get(_ANNOTATION_ID, "")
        if probe:
            rows[probe] = (row.get(_ANNOTATION_GENE, ""), row.get(_ANNOTATION_ENTREZ, ""))
    if not rows:
        raise ToolUnavailableError(f"The annotation at {url} holds no features")
    return rows, date


def _platform_of(header: dict[str, list[list[str]]], query: GeoQuery) -> str:
    """A multi-platform series has to name one."""
    if query.platform:
        return query.platform
    named = {value for line in header.get("Series_platform_id", []) for value in line if value}
    if len(named) != 1:
        raise ToolUnavailableError(
            f"{query.series_id} names {len(named)} platforms, so the one whose annotation applies "
            "has to be given"
        )
    return named.pop()


def fetch(query: GeoQuery, client: httpx.Client | None = None) -> FetchedSeries:
    own_client = client is None
    client = client or httpx.Client(timeout=120.0, follow_redirects=False)
    url = matrix_url(query.series_id, query.base_url, query.platform)
    try:
        document = _download(client, url)
        header, matrix = _split(document, url)
        genes: dict[str, tuple[str, str]] | None = None
        annotation_date = ""
        platform_id = ""
        if query.gene_symbols:
            platform_id = _platform_of(header, query)
            annotation_at = annotation_url(platform_id, query.platform_base_url)
            genes, annotation_date = _annotation(
                _download(
                    client,
                    annotation_at,
                    "GEO publishes no gene annotation for this platform at {url}. Only platforms "
                    "GEO has annotated itself have one, so this study can be analysed by feature "
                    "but not compared with a study on another platform.",
                ),
                annotation_at,
            )
    finally:
        if own_client:
            client.close()
    matrix, without_values = _drop_empty(matrix, url)
    samples = [
        row for row in _samples(header, url) if row[SAMPLE_COLUMN] not in set(without_values)
    ]
    if not samples:
        raise ToolUnavailableError(
            f"No sample named in the header of {url} has values in its table"
        )
    columns = [name for name in samples[0] if name != SAMPLE_COLUMN]
    if query.subject_column and query.subject_column not in columns:
        raise ToolUnavailableError(
            f"{query.series_id} records no characteristic {query.subject_column!r}. The "
            f"submitters recorded: {', '.join(columns)}."
        )
    feature_count = len(matrix.splitlines()) - 1
    features = [line.partition("\t")[0].strip().strip('"') for line in matrix.splitlines()[1:]]
    pairs: tuple[tuple[str, str, str], ...] | None = None
    unannotated = 0
    if genes is not None:
        pairs = tuple((feature, *genes.get(feature, ("", ""))) for feature in features)
        unannotated = sum(1 for feature in features if feature not in genes)
    manifest = DatasetManifest(
        dataset_id=query.dataset_id,
        name=(_first(header, "Series_title") or f"{SOURCE} series {query.series_id}")[:500],
        description=(
            f"Downloaded from the {SOURCE} archive on {datetime.now(UTC).date().isoformat()} as "
            f"{Path(url).name}, and split into its value table and its sample table. The values "
            f"are as the series matrix carried them, {len(samples)} samples by {feature_count} "
            f"features, stated by whoever fetched the study to be on the {query.value_scale} "
            f"scale, which the file itself does not record. "
            + (
                f"{many(len(without_values), 'sample')} named in the header "
                f"{agree(len(without_values), 'was', 'were')} left out, because the "
                "value table held nothing for them. "
                if without_values
                else ""
            )
            + (
                f"Each feature also carries the gene symbol and Entrez gene id the "
                f"{platform_id} annotation of "
                f"{annotation_date or 'an unstated date'} gives it, read from that annotation "
                f"alone; {unannotated} of the features are not in it. "
                if pairs is not None
                else ""
            )
            + "The sample table holds the "
            f"submitters' own characteristics: {', '.join(columns)}. "
            + _described(header, query.series_id)
        )[:5000],
        source=Source(
            repository=SOURCE,
            accession=query.series_id,
            url=WEB_URL,
            retrieved_at=datetime.now(UTC).date(),
        ),
        access=Access(classification="public", license_or_terms=LICENCE),
        biology=Biology(organism=_organism(header), modality=Modality.TRANSCRIPTOMICS),
        study=Study(
            design=(_first(header, "Series_overall_design") or "not stated by the submitters")[
                :500
            ],
            sample_count=len(samples),
        ),
        measurement=Measurement(
            orientation=Orientation.FEATURES_BY_SAMPLES, value_scale=query.value_scale
        ),
        metadata_columns=MetadataColumns(sample_id=SAMPLE_COLUMN, subject_id=query.subject_column),
        files=[
            ManifestFile(name=MATRIX_NAME, role=FileRole.EXPRESSION_MATRIX),
            ManifestFile(name=METADATA_NAME, role=FileRole.SAMPLE_METADATA),
            *(
                [ManifestFile(name=ANNOTATION_NAME, role=FileRole.FEATURE_ANNOTATION)]
                if pairs is not None
                else []
            ),
        ],
    )
    return FetchedSeries(
        manifest=manifest,
        matrix=matrix,
        samples=samples,
        annotation=pairs,
        samples_without_values=tuple(without_values),
        series={
            field: [line[0] for line in header.get(f"Series_{field}", []) if line]
            for field in _SERIES_FIELDS
        },
    )
