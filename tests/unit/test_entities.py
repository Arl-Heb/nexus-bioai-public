"""What a run's result names, read without a database."""

from typing import Any

from nexus.entities.extract import PER_RUN_LIMIT, entities_in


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
