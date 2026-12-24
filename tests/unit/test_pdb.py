"""PDB connector against a fake archive. The files come from our own generator."""

from pathlib import Path
from typing import Any

import httpx2 as httpx
import pytest
from pydantic import ValidationError

from nexus.connectors.pdb import (
    LICENCE,
    MAX_FILE_BYTES,
    PdbQuery,
    fetch,
    file_name,
)
from nexus.core.errors import ToolUnavailableError
from nexus.datasets.manifest import FileRole, Modality
from nexus.datasets.structures import load_structures
from nexus.datasets.synthetic_structures import SyntheticStructureConfig, generate_structures

HEADER = """data_{identifier}
#
_entry.id   {identifier}
#
_struct.title
'A GENERATED TRACE THAT DESCRIBES NO REAL PROTEIN'
#
_exptl.method            'X-RAY DIFFRACTION'
#
_refine.ls_d_res_high    1.80
#
_entity_src_nat.pdbx_organism_scientific   '{organism}'
#
_pdbx_database_status.recvd_initial_deposition_date   1999-01-01
#
"""


def entry_text(identifier: str, organism: str = "Homo sapiens") -> str:
    """One generated structure, with an archive-like header in front of its atom records."""
    generated = generate_structures(SyntheticStructureConfig(families=1, members=1))
    body = next(iter(generated.documents.values()))
    # The generator writes its own data block and title; only its atom records are kept, so that
    # the header below is the only place the entry describes itself.
    atoms = body[body.index("loop_") :]
    return HEADER.format(identifier=identifier, organism=organism) + atoms


def archive(
    seen: list[httpx.Request], *, bodies: dict[str, str] | None = None, status: int = 200
) -> httpx.Client:
    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        name = request.url.path.rsplit("/", 1)[-1]
        if status != 200:
            return httpx.Response(status)
        if bodies is not None and name in bodies:
            return httpx.Response(200, text=bodies[name])
        return httpx.Response(200, text=entry_text(name.removesuffix(".cif").upper()))

    return httpx.Client(transport=httpx.MockTransport(handle))


def test_each_entry_is_downloaded_and_described_from_its_own_file() -> None:
    seen: list[httpx.Request] = []
    with archive(seen) as client:
        result = fetch(PdbQuery(entry_ids=("1CRN", "2hhb")), client)
    # The archive serves lower-case file names, whichever case was asked for.
    assert [request.url.path.rsplit("/", 1)[-1] for request in seen] == ["1crn.cif", "2hhb.cif"]
    assert sorted(result.documents) == ["1crn.cif", "2hhb.cif"]
    first = result.entries[0]
    assert first["entry_id"] == "1CRN"
    assert first["title"] == "A GENERATED TRACE THAT DESCRIBES NO REAL PROTEIN"
    assert first["method"] == "X-RAY DIFFRACTION"
    assert first["resolution"] == "1.80"
    assert first["organism"] == "Homo sapiens"
    assert first["deposited"] == "1999-01-01"


def test_the_manifest_carries_the_licence_and_names_every_entry() -> None:
    with archive([]) as client:
        manifest = fetch(PdbQuery(entry_ids=("1CRN", "2HHB")), client).manifest
    assert manifest.access.license_or_terms == LICENCE
    assert "CC0" in manifest.access.license_or_terms
    assert manifest.biology.modality is Modality.STRUCTURE
    assert manifest.biology.organism == "Homo sapiens"
    assert manifest.source.accession == "1CRN, 2HHB"
    assert manifest.study.sample_count == 2
    assert [file.role for file in manifest.files] == [FileRole.STRUCTURE_MODEL] * 2
    assert "1CRN (x-ray diffraction, 1.80 angstrom)" in manifest.description


def test_entries_from_different_organisms_are_not_claimed_to_share_one() -> None:
    bodies = {"1crn.cif": entry_text("1CRN", organism="Mus musculus")}
    with archive([], bodies=bodies) as client:
        manifest = fetch(PdbQuery(entry_ids=("1CRN", "2HHB")), client).manifest
    assert manifest.biology.organism == "various (2 organisms)"


def test_an_item_the_file_does_not_carry_reads_as_absent() -> None:
    """A missing item arrives as None and must not become the text "None"."""
    bare = entry_text("1CRN").replace("_entity_src_nat.pdbx_organism_scientific", "_unused.item")
    with archive([], bodies={"1crn.cif": bare}) as client:
        result = fetch(PdbQuery(entry_ids=("1CRN",)), client)
    assert result.entries[0]["organism"] == ""
    assert result.manifest.biology.organism == "unknown"


def test_what_was_written_can_be_registered_as_a_structure_dataset(tmp_path: Path) -> None:
    with archive([]) as client:
        result = fetch(PdbQuery(entry_ids=("1CRN", "2HHB")), client)
    result.write(tmp_path)
    chains = load_structures(result.manifest, {name: tmp_path / name for name in result.documents})
    assert len(chains) == 2
    assert (tmp_path / "1crn.cif").read_text(encoding="utf-8").startswith("data_1CRN")


def test_an_entry_the_archive_does_not_have_is_refused() -> None:
    with archive([], status=404) as client, pytest.raises(ToolUnavailableError, match="no entry"):
        fetch(PdbQuery(entry_ids=("1CRN",)), client)


def test_a_file_with_no_atom_records_is_refused() -> None:
    # The archive answers some requests with an error page carrying HTTP 200.
    with (
        archive([], bodies={"1crn.cif": "<html>Not found</html>"}) as client,
        pytest.raises(ToolUnavailableError, match="no atom records"),
    ):
        fetch(PdbQuery(entry_ids=("1CRN",)), client)


def test_a_file_larger_than_a_dataset_accepts_is_refused() -> None:
    body = entry_text("1CRN") + "#" * (MAX_FILE_BYTES + 1)
    with (
        archive([], bodies={"1crn.cif": body}) as client,
        pytest.raises(ToolUnavailableError, match="more than"),
    ):
        fetch(PdbQuery(entry_ids=("1CRN",)), client)


def test_a_server_failure_is_reported_as_the_tool_being_unavailable() -> None:
    with archive([], status=403) as client, pytest.raises(ToolUnavailableError, match="HTTP 403"):
        fetch(PdbQuery(entry_ids=("1CRN",)), client)


@pytest.mark.parametrize(
    "arguments",
    [
        {"entry_ids": ()},
        {"entry_ids": ("CRN",)},
        {"entry_ids": ("hemoglobin",)},
        {"entry_ids": ("1CRN", "1crn")},
        {"entry_ids": ("pdb_0001crn",)},
    ],
)
def test_a_query_that_cannot_be_served_is_refused_before_any_request(
    arguments: dict[str, Any],
) -> None:
    with pytest.raises(ValidationError):
        PdbQuery(**arguments)


def test_an_identifier_of_the_longer_form_is_accepted() -> None:
    # Entries deposited from July 2027 carry a twelve-character identifier.
    query = PdbQuery(entry_ids=("pdb_00001crn",))
    assert file_name(query.entry_ids[0]) == "pdb_00001crn.cif"
