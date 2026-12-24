"""Download mmCIF files from the PDB, byte for byte. Titles and methods are read from the same
files.

PDB data is CC0. Citing each entry by its id is polite but not required.
"""

import time
from dataclasses import dataclass
from datetime import UTC, datetime
from io import StringIO
from pathlib import Path
from typing import Any

import httpx2 as httpx
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from pydantic import BaseModel, ConfigDict, Field, model_validator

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

SOURCE = "RCSB PDB"
BASE_URL = "https://files.rcsb.org/download"
WEB_URL = "https://www.rcsb.org/"
LICENCE = (
    "CC0 1.0 Universal Public Domain Dedication, as the wwPDB policy states for the data files in "
    "the PDB archive. Attribution of the authors who determined each structure is encouraged: "
    "cite the PDB identifier together with the structure publication"
)
# The structure parser refuses a file larger than this, so there is no point writing one.
MAX_FILE_BYTES = 50 * 1024 * 1024
_REQUEST_INTERVAL = 0.2
_RETRY_AFTER = (1.0, 3.0, 9.0)
_RETRIED = {429, 500, 502, 503, 504}
_MAX_ENTRIES = 50


def file_name(entry_id: str) -> str:
    """Lower case, like the archive."""
    return f"{entry_id.lower()}.cif"


class PdbQuery(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    dataset_id: str = "pdb-structures"
    entry_ids: tuple[str, ...] = Field(
        min_length=1,
        max_length=_MAX_ENTRIES,
        description="PDB identifiers, such as 1CRN; the archive accepts either case",
    )
    base_url: str = Field(default=BASE_URL, description="Overridden in tests")
    name: str | None = Field(default=None, description="What to call the dataset")

    @model_validator(mode="after")
    def _identifiers_are_well_formed(self) -> "PdbQuery":
        for entry_id in self.entry_ids:
            # Four characters since 1971, twelve for entries deposited from July 2027.
            short = len(entry_id) == 4 and entry_id[0].isdigit() and entry_id.isalnum()
            extended = entry_id.lower().startswith("pdb_") and len(entry_id) == 12
            if not (short or extended):
                raise ValueError(
                    f"{entry_id!r} is not a PDB identifier: expected four characters such as "
                    "1CRN, or twelve such as pdb_00001crn"
                )
        if len({name.lower() for name in self.entry_ids}) != len(self.entry_ids):
            raise ValueError("the same entry is asked for twice")
        return self


@dataclass(frozen=True)
class FetchedStructures:
    manifest: DatasetManifest
    # The mmCIF text of each entry, keyed by the file name it is written as.
    documents: dict[str, str]
    # What each entry says about itself: title, method, resolution, organism.
    entries: tuple[dict[str, str], ...]

    def write(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        for name, document in self.documents.items():
            (directory / name).write_text(document, encoding="utf-8", newline="\n")
        (directory / "manifest.json").write_text(
            self.manifest.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )


def _download(client: httpx.Client, url: str) -> str:
    """Refused, not truncated, when it's too big."""
    try:
        response = client.get(url)
        for pause in _RETRY_AFTER:
            if response.status_code not in _RETRIED:
                break
            time.sleep(pause)
            response = client.get(url)
        if response.status_code == 404:
            raise ToolUnavailableError(f"The PDB archive has no entry at {url}")
        response.raise_for_status()
    except httpx.HTTPStatusError as error:
        raise ToolUnavailableError(
            f"The PDB archive could not be reached at {url}: HTTP {error.response.status_code}"
        ) from error
    except httpx.HTTPError as error:
        raise ToolUnavailableError(
            f"The PDB archive could not be reached at {url}: {type(error).__name__}: {error}"
        ) from error
    if len(response.content) > MAX_FILE_BYTES:
        raise ToolUnavailableError(
            f"The entry at {url} is {len(response.content)} bytes, more than the "
            f"{MAX_FILE_BYTES} a structure dataset accepts"
        )
    text = response.text
    if "_atom_site." not in text:
        raise ToolUnavailableError(
            f"The file at {url} holds no atom records, so it is not a structure entry"
        )
    return text


def _one(value: Any) -> str:  # noqa: ANN401 - whatever the mmCIF reader returned
    """First value of an item. A missing one is None, which must not turn into the text "None"."""
    if value is None:
        return ""
    if isinstance(value, list):
        value = value[0] if value else ""
    text = str(value).strip()
    return "" if text in {"?", ".", ""} else text


def _described(entry_id: str, document: str) -> dict[str, str]:
    """Header items only."""
    try:
        parsed = MMCIF2Dict(StringIO(document))
    except Exception as error:  # the reader raises several unrelated types
        raise ToolUnavailableError(
            f"The file for {entry_id} could not be read as mmCIF: {type(error).__name__}: {error}"
        ) from error
    return {
        "entry_id": _one(parsed.get("_entry.id")) or entry_id.upper(),
        "title": _one(parsed.get("_struct.title")),
        "method": _one(parsed.get("_exptl.method")),
        "resolution": _one(parsed.get("_refine.ls_d_res_high")),
        "organism": _one(parsed.get("_entity_src_gen.pdbx_gene_src_scientific_name"))
        or _one(parsed.get("_entity_src_nat.pdbx_organism_scientific"))
        or _one(parsed.get("_pdbx_entity_src_syn.organism_scientific")),
        "deposited": _one(parsed.get("_pdbx_database_status.recvd_initial_deposition_date")),
    }


def _organism(entries: tuple[dict[str, str], ...]) -> str:
    """The shared one, or a note that they differ."""
    found = {entry["organism"] for entry in entries if entry["organism"]}
    if len(found) == 1:
        return found.pop()
    if not found:
        return "unknown"
    return f"various ({len(found)} organisms)"


def fetch(query: PdbQuery, client: httpx.Client | None = None) -> FetchedStructures:
    own_client = client is None
    client = client or httpx.Client(timeout=60.0, follow_redirects=False)
    documents: dict[str, str] = {}
    described: list[dict[str, str]] = []
    try:
        for index, entry_id in enumerate(query.entry_ids):
            if index:
                time.sleep(_REQUEST_INTERVAL)
            name = file_name(entry_id)
            document = _download(client, f"{query.base_url}/{name}")
            documents[name] = document
            described.append(_described(entry_id, document))
    finally:
        if own_client:
            client.close()
    entries = tuple(described)
    listed = ", ".join(
        f"{entry['entry_id']}"
        + (f" ({entry['method'].lower()}" if entry["method"] else "")
        + (f", {entry['resolution']} angstrom)" if entry["resolution"] and entry["method"] else "")
        + (")" if entry["method"] and not entry["resolution"] else "")
        for entry in entries
    )
    manifest = DatasetManifest(
        dataset_id=query.dataset_id,
        name=query.name or f"{SOURCE} entries {', '.join(entry['entry_id'] for entry in entries)}",
        description=(
            f"Structure entries downloaded from the {SOURCE} archive on "
            f"{datetime.now(UTC).date().isoformat()}, as the archive serves them and unedited: "
            f"{listed}. Each entry is cited by its PDB identifier together with the publication "
            "that describes it."
        )[:5000],
        source=Source(
            repository=SOURCE,
            accession=", ".join(entry["entry_id"] for entry in entries)[:500],
            url=WEB_URL,
            retrieved_at=datetime.now(UTC).date(),
        ),
        access=Access(classification="public", license_or_terms=LICENCE),
        biology=Biology(organism=_organism(entries), modality=Modality.STRUCTURE),
        study=Study(
            design=f"Experimentally determined structures from the {SOURCE} archive",
            sample_count=len(entries),
        ),
        files=[ManifestFile(name=name, role=FileRole.STRUCTURE_MODEL) for name in documents],
    )
    return FetchedStructures(manifest=manifest, documents=documents, entries=entries)
