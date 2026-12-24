"""What a run's result names, read without a database."""

import csv
from pathlib import Path
from typing import Any
from uuid import uuid4

from nexus.datasets.features import MULTIPLE
from nexus.datasets.manifest import FileRole, ManifestFile
from nexus.datasets.synthetic import SyntheticDataset
from nexus.engines.base import EngineInputs
from nexus.entities.extract import PER_RUN_LIMIT, entities_in, genes_behind
from nexus.experiments.models import AnalysisRun
from nexus.experiments.worker import Worker


def test_a_biomarker_run_names_the_genes_it_found_and_not_the_ones_it_tested() -> None:
    result: dict[str, Any] = {
        "differential": {
            "features": [
                {"feature_id": "CYP1B1", "q_value": 0.001},
                {"feature_id": "AKR1B10", "q_value": 0.04},
                {"feature_id": "ACTB", "q_value": 0.8},
            ]
        },
        "candidates": [{"feature_id": "CYP1B1"}, {"feature_id": "SERPINB3"}],
    }

    found = entities_in("biomarker_discovery", result)

    named = {item.entity_id: item for item in found}
    assert set(named) == {"CYP1B1", "AKR1B10", "SERPINB3"}
    # A gene that was tested and found nothing is not a link worth following.
    assert "ACTB" not in named
    assert all(item.kind == "gene" for item in found)
    # The first role a gene had is the one kept, and the list is in the run's own order.
    assert named["CYP1B1"].role == "differs between the groups"
    assert named["SERPINB3"].role == "candidate the model kept"
    assert found[0].entity_id == "CYP1B1"


def test_each_engine_names_the_kind_of_thing_it_works_on() -> None:
    cases: list[tuple[str, dict[str, Any], str, str]] = [
        (
            "microbiome_profile",
            {"differences": [{"taxon_id": "Lactobacillus", "q_value": 0.01}]},
            "taxon",
            "Lactobacillus",
        ),
        (
            "compound_profile",
            {"descriptors": [{"compound_id": "CHEMBL25"}], "scaffolds": []},
            "compound",
            "CHEMBL25",
        ),
        (
            "protein_sequence_analysis",
            {"descriptors": [{"identifier": "P69905", "description": "Haemoglobin alpha"}]},
            "protein",
            "P69905",
        ),
        (
            "literature_profile",
            {"rising_terms": [{"term": "Helicobacter"}]},
            "term",
            "helicobacter",
        ),
        (
            "survival_analysis",
            {"features": [{"name": "CYP1B1", "q_value": 0.001}]},
            "gene",
            "CYP1B1",
        ),
    ]
    for kind, result, expected_kind, expected_id in cases:
        found = entities_in(kind, result)
        assert [(item.kind, item.entity_id) for item in found] == [(expected_kind, expected_id)]


def test_a_structure_chain_is_named_by_its_structure_as_well() -> None:
    """Chain A of one entry and chain A of another are different molecules."""
    result: dict[str, Any] = {
        "chains": [
            {"name": "2HHB alpha", "structure": "2HHB", "chain": "A"},
            {"name": "1MBN", "structure": "1MBN", "chain": "A"},
        ]
    }

    found = entities_in("protein_structure_comparison", result)

    assert [item.entity_id for item in found] == ["2HHB:A", "1MBN:A"]


def test_an_engine_whose_findings_have_no_identity_names_nothing() -> None:
    """An object in an image exists only in that image, so there is nothing to match."""
    assert entities_in("image_morphometry", {"objects": [{"label": 1, "area": 30.0}]}) == []
    assert entities_in("not_an_engine", {"differences": [{"taxon_id": "x", "q_value": 0.01}]}) == []


def test_a_result_that_is_missing_what_was_expected_is_not_an_error() -> None:
    """A result can lack a section, hold nulls, or hold the wrong shape in it."""
    assert entities_in("biomarker_discovery", {}) == []
    assert entities_in("biomarker_discovery", {"differential": None}) == []
    assert entities_in("biomarker_discovery", {"differential": {"features": "not a list"}}) == []
    assert entities_in("microbiome_profile", {"differences": [{"taxon_id": "", "q": 1}]}) == []
    assert entities_in("microbiome_profile", {"differences": [{"taxon_id": "a"}]}) == []


def test_a_run_that_names_a_table_is_cut_to_what_it_ranked_highest() -> None:
    result: dict[str, Any] = {
        "differential": {
            "features": [
                {"feature_id": f"GENE{index}", "q_value": 0.001}
                for index in range(PER_RUN_LIMIT * 2)
            ]
        }
    }

    found = entities_in("biomarker_discovery", result)

    assert len(found) == PER_RUN_LIMIT
    assert found[0].entity_id == "GENE0"


def test_a_probe_run_also_names_the_genes_its_platform_says_it_measured() -> None:
    """A probe identifier and a gene symbol are different strings, so without this a probe-level
    study and a gene-level one share nothing.
    """
    found = entities_in(
        "biomarker_discovery",
        {
            "differential": {
                "features": [
                    {"feature_id": "202436_s_at", "q_value": 0.001},
                    {"feature_id": "206561_s_at", "q_value": 0.002},
                    {"feature_id": "1552257_a_at", "q_value": 0.003},
                    {"feature_id": "AFFX-BioB-5_at", "q_value": 0.004},
                ]
            }
        },
    )

    through = genes_behind(
        found,
        {
            "202436_s_at": "CYP1B1",
            "206561_s_at": "AKR1B10 /// 1646",
            "1552257_a_at": "",
            # A probe the run never named is not indexed because it is in the annotation.
            "209498_at": "CEACAM1",
        },
    )

    named = {item.entity_id: item for item in through}
    assert set(named) == {"CYP1B1", "AKR1B10", "1646"}
    assert all(item.kind == "gene" for item in through)
    # The role says both what the run found and what it was measuring, since the gene is the
    # annotation's reading of the probe and not the run's own finding.
    assert named["CYP1B1"].role == "differs between the groups, measured as 202436_s_at"
    assert named["CYP1B1"].rank == found[0].rank


def test_a_gene_the_run_named_itself_is_not_indexed_twice() -> None:
    found = entities_in(
        "biomarker_discovery",
        {"differential": {"features": [{"feature_id": "CYP1B1", "q_value": 0.001}]}},
    )

    assert genes_behind(found, {"CYP1B1": "CYP1B1"}) == []
    assert genes_behind(found, {}) == []


def test_only_genes_are_looked_up_in_an_annotation() -> None:
    found = entities_in(
        "microbiome_profile", {"differences": [{"taxon_id": "Lactobacillus", "q_value": 0.01}]}
    )

    assert genes_behind(found, {"Lactobacillus": "LCT"}) == []


def test_the_worker_reads_the_mapping_the_dataset_carries(
    small_dataset: SyntheticDataset, tmp_path: Path
) -> None:
    annotation = tmp_path / "features.csv"
    with annotation.open("w", encoding="utf-8", newline="") as handle:
        rows = csv.writer(handle, lineterminator="\n")
        rows.writerow(["feature_id", "gene_symbol", "gene_id"])
        for index, name in enumerate(small_dataset.counts.columns):
            rows.writerow([name, f"GENE_{index}", str(1000 + index)])
    manifest = small_dataset.manifest.model_copy(
        update={
            "files": [
                *small_dataset.manifest.files,
                ManifestFile(name="features.csv", role=FileRole.FEATURE_ANNOTATION),
            ]
        }
    )
    inputs = EngineInputs(manifest=manifest, files={"features.csv": annotation})
    worker = Worker.__new__(Worker)
    probe = str(small_dataset.counts.columns[0])

    mapping = worker._gene_annotation(_run({}), manifest, inputs)

    assert mapping is not None
    # Both names the annotation gives, because a study in gene symbols and a study in Entrez ids
    # are both studies in genes.
    assert mapping[probe] == f"GENE_0{MULTIPLE}1000"
    # A run that already worked in genes has nothing to look up.
    assert worker._gene_annotation(_run({"feature_space": "gene_symbol"}), manifest, inputs) is None
    # Nor has a dataset that carries no annotation.
    assert worker._gene_annotation(_run({}), small_dataset.manifest, inputs) is None


def _run(config: dict[str, Any]) -> AnalysisRun:
    return AnalysisRun(id=uuid4(), kind="biomarker_discovery", config=config)
