"""The database search against the tools themselves, on families with known membership."""

import os
import shutil
import subprocess
from datetime import date
from pathlib import Path
from typing import Any
from uuid import UUID

import pytest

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
from nexus.datasets.sequences import load_sequences
from nexus.datasets.synthetic_proteins import (
    FASTA_NAME,
    SyntheticProteinConfig,
    SyntheticProteins,
    generate_proteins,
)
from nexus.engines.base import EngineInputs, ReferenceDataset
from nexus.engines.proteins.engine import ProteinDatabaseSearchEngine
from nexus.engines.proteins.schemas import DatabaseSearchConfig, DatabaseSearchResult
from nexus.engines.proteins.search import search, search_profiles, tool_version

pytestmark = pytest.mark.scientific
TOOLS = ["blastp", "phmmer"]
REFERENCE_ID = UUID("00000000-0000-4000-8000-000000000000")
PROVENANCE = {
    "run_id": "11111111-1111-4111-8111-111111111111",
    "dataset": {"version": 2, "files": [{"name": FASTA_NAME, "sha256": "a" * 64}]},
    "code": {"version": "0.1.0", "git_commit": None, "uncommitted_changes": False},
    "environment": {"python": "3.13.0", "platform": "linux", "packages": {"biopython": "1.89"}},
    "config": {"tool": "blastp"},
}


def require(tool: str) -> None:
    missing = [name for name in ("makeblastdb", tool) if shutil.which(name) is None]
    if not missing:
        return
    if os.environ.get("NEXUS_REQUIRE_SEARCH_TOOLS"):
        pytest.fail(f"{', '.join(missing)} not installed")
    pytest.skip(f"{', '.join(missing)} not installed; install BLAST+ and HMMER to run this test")


@pytest.fixture(scope="module")
def families() -> SyntheticProteins:
    return generate_proteins(SyntheticProteinConfig(families=5, members=4, seed=3))


def sequences(data: SyntheticProteins, directory: Path) -> Any:
    data.write(directory)
    return load_sequences(data.manifest, {FASTA_NAME: directory / FASTA_NAME})


@pytest.mark.parametrize("tool", TOOLS)
def test_search_recovers_the_known_families(
    tool: str, families: SyntheticProteins, tmp_path: Path
) -> None:
    require(tool)
    records = sequences(families, tmp_path)
    queries = records[::4]  # one member of each family
    hits, run = search(queries, records, tool, 1e-3, 50, 1)  # type: ignore[arg-type]
    assert run.tool == tool
    assert run.version != "unknown"
    by_family = families.families
    assert hits, "every query belongs to a family of four, so it must match at least itself"
    assert all(by_family[hit.target] == by_family[hit.query] for hit in hits)
    for query in queries:
        matched = {hit.target for hit in hits if hit.query == query.identifier}
        relatives = {
            name for name, family in by_family.items() if family == by_family[query.identifier]
        }
        assert matched == relatives


@pytest.mark.parametrize("tool", TOOLS)
def test_a_sequence_matches_itself_completely(
    tool: str, families: SyntheticProteins, tmp_path: Path
) -> None:
    require(tool)
    records = sequences(families, tmp_path)
    hits, _ = search(records[:1], records, tool, 1e-3, 50, 1)  # type: ignore[arg-type]
    self_hit = next(hit for hit in hits if hit.target == hit.query)
    assert self_hit.query_coverage == pytest.approx(1)
    assert self_hit.target_coverage == pytest.approx(1)
    assert self_hit.identity in (None, pytest.approx(1))
    assert self_hit.e_value < 1e-20


def test_two_cohorts_of_one_seed_are_relatives_not_copies(tmp_path: Path) -> None:
    """The demonstration searches one cohort against another, which must be a real search."""
    require("blastp")
    first = generate_proteins(SyntheticProteinConfig(families=3, members=2, seed=4))
    second = generate_proteins(
        SyntheticProteinConfig(dataset_id="second", families=3, members=2, seed=4, cohort_seed=2)
    )
    queries = sequences(first, tmp_path / "a")
    targets = sequences(second, tmp_path / "b")
    assert {item.residues for item in queries}.isdisjoint(item.residues for item in targets)
    hits, _ = search(queries, targets, "blastp", 1e-3, 50, 1)
    family = {**first.families, **second.families}
    assert {hit.query for hit in hits} == {item.identifier for item in queries}
    assert all(family[hit.target] == family[hit.query] for hit in hits)
    assert all(hit.identity is not None and hit.identity < 1 for hit in hits)


def test_unrelated_sequences_do_not_match(tmp_path: Path) -> None:
    require("blastp")
    first = generate_proteins(SyntheticProteinConfig(families=2, members=2, seed=11))
    second = generate_proteins(
        SyntheticProteinConfig(dataset_id="other", families=2, members=2, seed=12)
    )
    queries = sequences(first, tmp_path / "a")
    targets = sequences(second, tmp_path / "b")
    hits, _ = search(queries, targets, "blastp", 1e-3, 50, 1)
    assert hits == []


def test_the_reported_hits_are_capped_and_the_cap_is_named(
    families: SyntheticProteins, tmp_path: Path
) -> None:
    require("blastp")
    records = sequences(families, tmp_path)
    hits, _ = search(records[:1], records, "blastp", 1e-3, 2, 1)
    assert len(hits) == 2
    assert hits[0].e_value <= hits[1].e_value


def test_the_engine_records_what_it_searched(families: SyntheticProteins, tmp_path: Path) -> None:
    require("blastp")
    records = sequences(families, tmp_path)
    reference = ReferenceDataset(
        dataset_id="reference",
        version=2,
        content_sha256="f" * 64,
        manifest=families.manifest,
        files={FASTA_NAME: tmp_path / FASTA_NAME},
    )
    inputs = EngineInputs(
        families.manifest,
        {FASTA_NAME: tmp_path / FASTA_NAME},
        reference=reference,
    )
    config = DatabaseSearchConfig(
        reference_dataset_version_id=REFERENCE_ID,
        max_hits_per_query=1,
    )
    output = ProteinDatabaseSearchEngine().run(config, inputs)
    result = output.result
    assert isinstance(result, DatabaseSearchResult)
    assert result.query_count == len(records)
    assert result.matched_queries == len(records)
    assert result.reference.content_sha256 == "f" * 64
    assert result.reference.sequence_count == len(records)
    assert result.tool_version == tool_version("blastp")
    assert any("reached the limit" in warning for warning in result.warnings)
    report = ProteinDatabaseSearchEngine().render_report(
        result.model_dump(), families.manifest, PROVENANCE
    )
    assert "f" * 64 in report
    assert "absence of hits is not evidence of novelty" in report


def test_the_engine_refuses_to_run_without_a_reference(
    families: SyntheticProteins, tmp_path: Path
) -> None:
    families.write(tmp_path)
    config = DatabaseSearchConfig(reference_dataset_version_id=REFERENCE_ID)
    inputs = EngineInputs(families.manifest, {FASTA_NAME: tmp_path / FASTA_NAME})
    with pytest.raises(InvalidInputError, match="reference"):
        ProteinDatabaseSearchEngine().run(config, inputs)


def build_library(data: SyntheticProteins, directory: Path, *, hold_out: int = 1) -> Path:
    """One HMMER profile per family, built from that family's members but the held-out ones."""
    records = sequences(data, directory)
    by_family: dict[int, list[Any]] = {}
    for record in records:
        by_family.setdefault(data.families[record.identifier], []).append(record)
    library = directory / "families.hmm"
    with library.open("w", encoding="utf-8") as handle:
        for family, members in sorted(by_family.items()):
            stockholm = directory / f"family{family}.sto"
            lines = ["# STOCKHOLM 1.0"]
            lines += [f"{item.identifier} {item.residues}" for item in members[hold_out:]]
            stockholm.write_text("\n".join([*lines, "//", ""]), encoding="utf-8")
            built = directory / f"family{family}.hmm"
            subprocess.run(  # noqa: S603
                [
                    shutil.which("hmmbuild") or "hmmbuild",
                    "--amino",
                    "-n",
                    f"family{family}",
                    str(built),
                    str(stockholm),
                ],
                check=True,
                capture_output=True,
            )
            handle.write(built.read_text(encoding="utf-8"))
    return library


def test_a_profile_search_puts_each_held_out_member_in_its_own_family(
    families: SyntheticProteins, tmp_path: Path
) -> None:
    """The profiles are built without the queries, so a hit is recognition, not recall."""
    require("hmmscan")
    for name in ("hmmbuild", "hmmpress"):
        if shutil.which(name) is None:
            pytest.skip(f"{name} not installed")
    library = build_library(families, tmp_path)
    records = sequences(families, tmp_path)
    held_out = [record for record in records if record.identifier.endswith("-01000")]
    assert len(held_out) == len(set(families.families.values()))

    hits, run = search_profiles(held_out, library, 1e-3, 10, 1)
    assert run.tool == "hmmscan"
    assert run.version != "unknown"
    assert hits
    best: dict[str, str] = {}
    for hit in sorted(hits, key=lambda item: item.e_value, reverse=True):
        best[hit.query] = hit.target
    for query in held_out:
        family = families.families[query.identifier]
        assert best[query.identifier] == f"family{family}"
    # A profile is a model, not a sequence, so there is no identity to report.
    assert all(hit.identity is None for hit in hits)
    assert all(0 < hit.target_coverage <= 1 for hit in hits)


def profile_manifest(name: str) -> DatasetManifest:
    """A manifest for a library of family profiles, which is its own modality."""
    return DatasetManifest(
        dataset_id="families",
        name="Synthetic family profiles",
        source=Source(repository="synthetic", retrieved_at=date(2026, 12, 23)),
        access=Access(classification="synthetic", license_or_terms="synthetic data"),
        biology=Biology(modality=Modality.PROFILE, organism="synthetic"),
        study=Study(design="synthetic"),
        files=[ManifestFile(name=name, role=FileRole.PROFILE_LIBRARY)],
    )


def test_the_engine_searches_a_profile_library_and_records_it(
    families: SyntheticProteins, tmp_path: Path
) -> None:
    for name in ("hmmscan", "hmmbuild", "hmmpress"):
        if shutil.which(name) is None:
            pytest.skip(f"{name} not installed")
    library = build_library(families, tmp_path, hold_out=0)
    manifest = profile_manifest(library.name)
    inputs = EngineInputs(
        families.manifest,
        {FASTA_NAME: tmp_path / FASTA_NAME},
        reference=ReferenceDataset(
            dataset_id="families",
            version=1,
            content_sha256="e" * 64,
            manifest=manifest,
            files={library.name: library},
        ),
    )
    config = DatabaseSearchConfig(reference_dataset_version_id=REFERENCE_ID, tool="hmmscan")
    result = ProteinDatabaseSearchEngine().run(config, inputs).result
    assert isinstance(result, DatabaseSearchResult)
    assert result.tool == "hmmscan"
    # Every sequence belongs to a family the library models, so every one must be recognised.
    assert result.matched_queries == result.query_count
    assert result.reference.sequence_count == len(set(families.families.values()))
    report = ProteinDatabaseSearchEngine().render_report(
        result.model_dump(), families.manifest, PROVENANCE
    )
    assert "A profile search answers which family a query resembles" in report


def test_a_tool_and_a_reference_that_do_not_match_are_refused(
    families: SyntheticProteins, tmp_path: Path
) -> None:
    families.write(tmp_path)
    sequence_reference = ReferenceDataset(
        dataset_id="reference",
        version=2,
        content_sha256="f" * 64,
        manifest=families.manifest,
        files={FASTA_NAME: tmp_path / FASTA_NAME},
    )
    inputs = EngineInputs(
        families.manifest, {FASTA_NAME: tmp_path / FASTA_NAME}, reference=sequence_reference
    )
    config = DatabaseSearchConfig(reference_dataset_version_id=REFERENCE_ID, tool="hmmscan")
    with pytest.raises(InvalidInputError, match="profile library"):
        ProteinDatabaseSearchEngine().run(config, inputs)
