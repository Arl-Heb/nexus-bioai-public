"""Fetch measured activities from ChEMBL.

ChEMBL is CC BY-SA 3.0: name the release, keep the ChEMBL ids, and share anything built from it
under the same licence. The manifest records all that.
"""

import statistics
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx2 as httpx
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator

from nexus.core.errors import ToolUnavailableError
from nexus.datasets.compounds import ID_COLUMN, SMILES_COLUMN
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

TABLE_NAME = "compounds.csv"
SOURCE = "ChEMBL"
BASE_URL = "https://www.ebi.ac.uk/chembl/api/data"
WEB_URL = "https://www.ebi.ac.uk/chembl/"
# Activity types that are a concentration and are therefore comparable on the pChEMBL scale.
ACTIVITY_TYPES = ("IC50", "Ki", "Kd", "EC50", "AC50", "GI50")
# The service answers up to 1,000 records a page.
_PAGE = 1_000
# ChEMBL asks for considerate use rather than naming a rate, so requests are spaced out.
_REQUEST_INTERVAL = 0.2
_RETRY_AFTER = (1.0, 3.0, 9.0)
_RETRIED = {429, 500, 502, 503, 504}
# The columns asked for, so that the service does not have to build the whole record.
_FIELDS = (
    "molecule_chembl_id",
    "canonical_smiles",
    "pchembl_value",
    "standard_value",
    "standard_units",
    "standard_type",
    "standard_relation",
    "assay_chembl_id",
    "document_chembl_id",
    "target_pref_name",
    "target_organism",
)
# Measurements further apart than this, in log units, are too inconsistent to average quietly.
_WIDE_SPREAD = 1.0
VALUE_COLUMN = "pchembl_value"
COLUMNS = (
    ID_COLUMN,
    SMILES_COLUMN,
    VALUE_COLUMN,
    "measurement_count",
    "assay_count",
    "pchembl_spread",
    "standard_type",
)


def licence_text(release: str) -> str:
    return (
        f"CC BY-SA 3.0. ChEMBL data is from {WEB_URL} - the version of ChEMBL is "
        f"{release}. Attribution and share-alike are required when this data, or work "
        "derived from it, is passed on; the ChEMBL identifiers are kept as compound identifiers."
    )


CITATION = (
    "Mendez D, Gaulton A, Bento AP, et al. ChEMBL: towards direct deposition of bioassay data. "
    "Nucleic Acids Res. 2019 47(D1):D930-D940. DOI: 10.1093/nar/gky1075"
)


class ChemblQuery(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    dataset_id: str = "chembl-activities"
    target_chembl_id: str = Field(
        pattern=r"^CHEMBL\d{1,12}$", description="A ChEMBL target, such as CHEMBL203 for EGFR"
    )
    standard_type: str = Field(
        default="IC50", description=f"One of {', '.join(ACTIVITY_TYPES)}, measured as pChEMBL"
    )
    assay_type: str | None = Field(
        default="B",
        pattern=r"^[ABFPTU]$",
        description="B is a binding assay, F functional; None takes every type",
    )
    max_records: int = Field(default=2_000, ge=1, le=50_000)
    base_url: str = Field(default=BASE_URL, description="Overridden in tests")

    @model_validator(mode="after")
    def _known_activity_type(self) -> "ChemblQuery":
        if self.standard_type not in ACTIVITY_TYPES:
            raise ValueError(f"standard_type must be one of {', '.join(ACTIVITY_TYPES)}")
        return self


@dataclass(frozen=True)
class FetchedActivities:
    manifest: DatasetManifest
    table: pd.DataFrame
    # Measurements the repository said it holds for this target and type, after its own filtering.
    total_found: int
    # Measurements fetched, before they were combined into one row per compound.
    measurements: int
    release: str
    # Measurements dropped because they carried no structure or no readable value.
    skipped: int = 0
    # Compounds whose repeated measurements disagree by more than an order of magnitude.
    inconsistent: tuple[str, ...] = ()
    notices: tuple[str, ...] = field(default_factory=tuple)

    def write(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self.table.to_csv(directory / TABLE_NAME, index=False, lineterminator="\n")
        (directory / "manifest.json").write_text(
            self.manifest.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )


def _get(client: httpx.Client, url: str, parameters: dict[str, Any]) -> dict[str, Any]:
    """Network and service failures become ToolUnavailableError."""
    try:
        response = client.get(url, params=parameters)
        for pause in _RETRY_AFTER:
            if response.status_code not in _RETRIED:
                break
            time.sleep(pause)
            response = client.get(url, params=parameters)
        response.raise_for_status()
    except httpx.HTTPStatusError as error:
        raise ToolUnavailableError(
            f"ChEMBL could not be reached at {url}: HTTP {error.response.status_code}"
        ) from error
    except httpx.HTTPError as error:
        raise ToolUnavailableError(
            f"ChEMBL could not be reached at {url}: {type(error).__name__}: {error}"
        ) from error
    try:
        body = response.json()
    except ValueError as error:
        raise ToolUnavailableError(
            f"ChEMBL returned a response at {url} that is not JSON: {error}"
        ) from error
    if not isinstance(body, dict):
        raise ToolUnavailableError(f"ChEMBL returned a response at {url} that is not a record")
    return body


def _release(client: httpx.Client, query: ChemblQuery) -> str:
    """Needed for the attribution."""
    body = _get(client, f"{query.base_url}/status.json", {})
    release = str(body.get("chembl_db_version") or "").strip()
    if not release:
        raise ToolUnavailableError(
            "ChEMBL did not say which release it is serving, and the licence requires that the "
            "release be stated, so nothing was written"
        )
    return release


def _target(client: httpx.Client, query: ChemblQuery) -> dict[str, str]:
    """Also checks that the target exists."""
    body = _get(client, f"{query.base_url}/target/{query.target_chembl_id}.json", {})
    name = str(body.get("pref_name") or "").strip()
    if not name:
        raise ToolUnavailableError(
            f"ChEMBL has no target {query.target_chembl_id}, or does not name it"
        )
    return {
        "name": name,
        "organism": str(body.get("organism") or "unknown").strip() or "unknown",
        "target_type": str(body.get("target_type") or "").strip(),
    }


def _activity_filter(query: ChemblQuery) -> dict[str, str]:
    """Leaves out bounds (">"), flagged values and suspected duplicates. None of those can be
    averaged.
    """
    parameters = {
        "target_chembl_id": query.target_chembl_id,
        "standard_type": query.standard_type,
        "standard_relation": "=",
        "standard_units": "nM",
        "pchembl_value__isnull": "false",
        "data_validity_comment__isnull": "true",
        "potential_duplicate": "0",
        "only": ",".join(_FIELDS),
    }
    if query.assay_type:
        parameters["assay_type"] = query.assay_type
    return parameters


def _rows(client: httpx.Client, query: ChemblQuery) -> tuple[list[dict[str, Any]], int, int]:
    """Page by page, up to the limit."""
    parameters = _activity_filter(query)
    url = f"{query.base_url}/activity.json"
    rows: list[dict[str, Any]] = []
    skipped = 0
    total = 0
    offset = 0
    while len(rows) < query.max_records:
        wanted = min(_PAGE, query.max_records - len(rows))
        if offset:
            time.sleep(_REQUEST_INTERVAL)
        body = _get(client, url, {**parameters, "limit": str(wanted), "offset": str(offset)})
        try:
            page = body["activities"]
            total = int(body["page_meta"]["total_count"])
        except (KeyError, TypeError, ValueError) as error:
            raise ToolUnavailableError(
                f"ChEMBL returned an activity page that could not be read: {error}"
            ) from error
        if not isinstance(page, list):
            raise ToolUnavailableError("ChEMBL returned an activity page that is not a list")
        for record in page:
            if not isinstance(record, dict):
                skipped += 1
                continue
            identifier = str(record.get("molecule_chembl_id") or "").strip()
            smiles = str(record.get("canonical_smiles") or "").strip()
            try:
                value = float(record["pchembl_value"])
            except (KeyError, TypeError, ValueError):
                skipped += 1
                continue
            # A measurement with no structure cannot be modelled, and one against an antibody or
            # a mixture arrives without a SMILES string, so it is counted and left out.
            if not identifier or not smiles:
                skipped += 1
                continue
            rows.append(
                {
                    ID_COLUMN: identifier,
                    SMILES_COLUMN: smiles,
                    VALUE_COLUMN: value,
                    "assay_chembl_id": str(record.get("assay_chembl_id") or ""),
                }
            )
        offset += len(page)
        if len(page) < wanted or offset >= total:
            break
    return rows, total, skipped


def _combine(rows: list[dict[str, Any]]) -> tuple[pd.DataFrame, tuple[str, ...]]:
    """Median per compound, with the count and spread beside it."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(row[ID_COLUMN], []).append(row)
    combined, inconsistent = [], []
    for identifier, group in grouped.items():
        values = [item[VALUE_COLUMN] for item in group]
        spread = max(values) - min(values)
        if spread > _WIDE_SPREAD:
            inconsistent.append(identifier)
        combined.append(
            {
                ID_COLUMN: identifier,
                # The structure as ChEMBL writes it. The repository keeps one structure per
                # molecule identifier, so every row of a group carries the same string.
                SMILES_COLUMN: group[0][SMILES_COLUMN],
                VALUE_COLUMN: round(statistics.median(values), 3),
                "measurement_count": len(group),
                "assay_count": len({item["assay_chembl_id"] for item in group}),
                "pchembl_spread": round(spread, 3),
            }
        )
    combined.sort(key=lambda item: str(item[ID_COLUMN]))
    return pd.DataFrame(combined), tuple(sorted(inconsistent))


def fetch(query: ChemblQuery, client: httpx.Client | None = None) -> FetchedActivities:
    own_client = client is None
    client = client or httpx.Client(timeout=60.0, follow_redirects=False)
    try:
        release = _release(client, query)
        target = _target(client, query)
        rows, total, skipped = _rows(client, query)
    finally:
        if own_client:
            client.close()
    if not rows:
        raise ToolUnavailableError(
            f"ChEMBL returned no usable {query.standard_type} measurement for "
            f"{query.target_chembl_id}. The target may have none of that type, the assay type "
            "may exclude them all, or the service may be refusing requests."
        )
    table, inconsistent = _combine(rows)
    table["standard_type"] = query.standard_type
    table = table[list(COLUMNS)]
    notices = []
    if inconsistent:
        notices.append(
            f"{len(inconsistent)} of {len(table)} compounds have measurements more than "
            f"{_WIDE_SPREAD:g} log unit apart; `pchembl_spread` says which"
        )
    if total > len(rows):
        notices.append(
            f"{len(rows)} of {total} matching measurements were fetched, in the order ChEMBL "
            "returned them; raise max_records for the rest"
        )
    description = (
        f"{query.standard_type} measurements against {target['name']} "
        f"({query.target_chembl_id}) from {SOURCE} {release}, fetched on "
        f"{datetime.now(UTC).date().isoformat()}. {len(rows)} of {total} measurements that "
        f"ChEMBL holds as an exact value in nM, with a pChEMBL value, no data validity comment "
        f"and not marked a duplicate were taken"
        + (f", from assay type {query.assay_type}" if query.assay_type else "")
        + f", and combined into {len(table)} compounds by the median of each compound's "
        f"measurements. {skipped} measurements were left out for carrying no structure or no "
        f"readable value. Nothing else was added or removed. Cite: {CITATION}"
    )
    manifest = DatasetManifest(
        dataset_id=query.dataset_id,
        name=f"{SOURCE} {query.standard_type} activities for {target['name']}",
        description=description[:2000],
        source=Source(
            repository=SOURCE,
            accession=query.target_chembl_id,
            url=WEB_URL,
            retrieved_at=datetime.now(UTC).date(),
        ),
        access=Access(classification="public", license_or_terms=licence_text(release)),
        biology=Biology(organism=target["organism"], modality=Modality.COMPOUND),
        study=Study(
            design=(
                f"{query.standard_type} against {target['name']}, as pChEMBL "
                f"(-log10 of the molar value, so larger is more potent)"
            ),
            sample_count=len(table),
        ),
        files=[ManifestFile(name=TABLE_NAME, role=FileRole.COMPOUND_TABLE)],
    )
    return FetchedActivities(
        manifest=manifest,
        table=table,
        total_found=total,
        measurements=len(rows),
        release=release,
        skipped=skipped,
        inconsistent=inconsistent,
        notices=tuple(notices),
    )
