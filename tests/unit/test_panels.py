"""The per-engine panels: every engine has a page, and a thin result never breaks one."""

from typing import Any

import pytest

from apps.dashboard.panels import sections_for
from nexus.engines.registry import ENGINES

# One minimal result per engine, holding only what its page reads first.
RESULTS: dict[str, dict[str, Any]] = {
    "biomarker_discovery": {
        "quality": {"sample_count": 20, "subject_count": 20, "feature_count": 5, "samples": []},
        "differential": {
            "significant_features": 2,
            "false_discovery_rate": 0.05,
            "features": [
                {
                    "feature_id": "CYP1B1",
                    "log2_fold_change": 2.0,
                    "q_value": 0.001,
                    "hedges_g": 1.2,
                    "selection_frequency": 1.0,
                    "permutation_importance": 0.1,
                },
            ],
        },
        "models": [
            {
                "name": "logistic_regression",
                "held_out": {
                    "auroc": 0.93,
                    "balanced_accuracy": 0.9,
                    "calibration": [{"mean_predicted": 0.2, "observed_fraction": 0.1}],
                },
                "cross_validation": {"auroc_by_fold": [0.9, 0.95]},
            }
        ],
        "primary_model": "logistic_regression",
        "baseline": {"auroc": 0.5},
        "pca": {
            "sample_ids": ["s1"],
            "coordinates": [[1.0, 2.0]],
            "explained_variance_ratio": [0.3, 0.2],
        },
        "split": {"training_samples": ["s1"], "test_samples": []},
        "candidates": [
            {
                "feature_id": "CYP1B1",
                "q_value": 0.001,
                "selection_frequency": 1.0,
                "permutation_importance": 0.1,
                "log2_fold_change": 2.0,
                "hedges_g": 1.2,
            }
        ],
        "warnings": ["a warning"],
        "limitations": ["a limitation"],
    },
    "biomarker_external_validation": {
        "model_name": "logistic_regression",
        "training_dataset": "cohort-a",
        "internal_auroc": 0.93,
        "external": {
            "auroc": 0.52,
            "balanced_accuracy": 0.5,
            "sample_count": 120,
            "calibration": [{"mean_predicted": 0.3, "observed_fraction": 0.2}],
        },
        "shifted_features": ["GPR15"],
        "absent_selected_features": [],
        "shared_subjects": 0,
        "subgroups": [
            {
                "column": "sex",
                "value": "female",
                "sample_count": 60,
                "positive_count": 30,
                "auroc": 0.5,
                "accuracy": 0.5,
            }
        ],
        "limitations": ["a limitation"],
    },
    "microbiome_profile": {
        "separation": {"p_value": 0.03, "r_squared": 0.1, "permutations": 999},
        "sample_count": 80,
        "subject_count": 20,
        "excluded_samples": 0,
        "tested_taxa": 147,
        "taxon_count": 150,
        "analysis_unit": "subject",
        "ordination": {"coordinates": {"s1": [0.1, 0.2]}, "explained_fraction": [0.2, 0.1]},
        "diversity": [{"sample_id": "s1", "group": "case"}],
        "diversity_comparisons": [{"metric": "shannon", "difference": -0.4}],
        "factors": [
            {
                "column": "site",
                "levels": 2,
                "pseudo_f": 2.4,
                "p_value": 0.01,
                "r_squared": 0.04,
                "interaction_p_value": 0.3,
            }
        ],
        "crossed_factors": [
            {
                "first": "site",
                "second": "diet",
                "cells": 4,
                "filled_cells": 4,
                "smallest_cell": 24,
                "pseudo_f": 2.9,
                "p_value": 0.001,
                "r_squared": 0.03,
            }
        ],
        "differences": [
            {
                "taxon_id": "OTU1",
                "difference": 2.0,
                "effect_size": 1.1,
                "prevalence": 0.9,
                "p_value": 0.001,
                "q_value": 0.01,
            }
        ],
    },
    "compound_profile": {
        "compound_count": 1676,
        "lipinski_passing": 1200,
        "alerted_compounds": 20,
        "compared_pairs": 1000,
        "clusters": ["a; b"],
        "clustering": "butina",
        "standardisation": {"applied": True, "changed": 12},
        "descriptors": [
            {
                "compound_id": "CHEMBL1",
                "canonical_smiles": "CCO",
                "molecular_weight": 300.0,
                "log_p": 2.5,
                "polar_surface_area": 40.0,
                "drug_likeness": 0.7,
                "lipinski_violations": 0,
                "interference_alerts": [],
            }
        ],
        "properties": [
            {"name": "molecular_weight", "mean": 300.0, "minimum": 100.0, "maximum": 600.0}
        ],
        "scaffolds": [{"scaffold": "c1ccccc1", "compound_count": 40, "members": []}],
    },
    "compound_activity": {
        "performance": {
            "metric": "r2",
            "mean": 0.58,
            "baseline": -0.02,
            "shuffled_mean": -0.12,
            "beats_baseline": True,
            "beats_shuffled": True,
        },
        "domain": {"threshold": 0.4, "inside_count": 1582, "outside_count": 94},
        "folds": [{"fold": 1, "score": 0.6}, {"fold": 2, "score": 0.55}],
        "top_features": [{"name": "log_p", "importance": 0.4}],
    },
    "compound_activity_validation": {
        "metric": "r2",
        "internal_score": 0.58,
        "external_score": -1.15,
        "compound_count": 48,
        "scaffold_count": 6,
        "shared_scaffolds": 1,
        "domain": {"inside_count": 0, "outside_count": 48},
        "extra_metrics": {"pearson_r": 0.59},
    },
    "image_morphometry": {
        "image_count": 12,
        "object_count": 355,
        "scaled_images": 12,
        "first_group_images": 6,
        "second_group_images": 6,
        "projection": "single_plane",
        "images": [
            {
                "image": "image_000.png",
                "group": "case",
                "object_count": 22,
                "covered_fraction": 0.05,
                "mean_area": 160.0,
                "focus": 0.002,
                "signal_to_noise": 10.4,
                "saturated_fraction": 0.0,
            }
        ],
        "comparisons": [
            {
                "measure": "object_count",
                "first_mean": 35.0,
                "second_mean": 24.0,
                "difference": 11.0,
                "p_value": 0.003,
                "q_value": 0.03,
            }
        ],
    },
    "protein_sequence_analysis": {
        "sequence_count": 20,
        "compared_pairs": 190,
        "clusters": [["a", "b"]],
        "descriptors": [
            {"identifier": "a", "length": 150, "isoelectric_point": 8.9, "gravy": -0.3}
        ],
        "hits": [
            {
                "sequence_a": "a",
                "sequence_b": "b",
                "identity": 0.68,
                "coverage_a": 0.98,
                "coverage_b": 0.98,
                "bit_score": 209.0,
                "e_value": 1e-57,
            }
        ],
    },
    "protein_database_search": {
        "tool": "blastp",
        "tool_version": "2.12.0+",
        "query_count": 20,
        "matched_queries": 20,
        "reference": {"dataset_id": "reference", "version": 1, "sequence_count": 10},
        "hits": [
            {
                "query": "a",
                "target": "b",
                "identity": 0.65,
                "query_coverage": 1.0,
                "bit_score": 184.0,
                "e_value": 1e-64,
            }
        ],
    },
    "protein_structure_comparison": {
        "chain_count": 5,
        "compared_pairs": 10,
        "clusters": ["2HHB:A, 2HHB:C"],
        "chains": [
            {
                "name": "2HHB:A",
                "length": 141,
                "radius_of_gyration": 14.0,
                "end_to_end_distance": 20.0,
                "helix_fraction": 0.7,
            }
        ],
        "pairs": [
            {
                "first": "2HHB:A",
                "second": "2HHB:B",
                "aligned_residues": 139,
                "coverage": 0.98,
                "sequence_identity": 0.44,
                "rmsd": 1.7,
                "same_fold": True,
            }
        ],
    },
    "literature_profile": {
        "record_count": 143,
        "with_abstract": 140,
        "earliest_year": 1998,
        "latest_year": 2026,
        "split_year": 2015,
        "coauthor_group_count": 4,
        "largest_coauthor_group": 9,
        "duplicates": [{"reason": "same title", "records": ["1", "2"]}],
        "per_year": [{"year": 2024, "record_count": 10}],
        "journals": [{"name": "Thorax", "record_count": 8, "first_year": 2001, "last_year": 2024}],
        "authors": [{"name": "Spira A", "record_count": 12, "first_year": 2004, "last_year": 2020}],
        "rising_terms": [{"term": "epithelium", "change": 4.5}],
    },
    "survival_analysis": {
        "sample_count": 40,
        "event_count": 24,
        "censored_count": 16,
        "median_follow_up": 11.5,
        "time_unit": "months",
        "overall": {
            "name": "all samples",
            "samples": 40,
            "events": 24,
            "median_survival": 13.0,
            "steps": [
                {
                    "time": 4.0,
                    "survival": 0.9,
                    "lower": 0.8,
                    "upper": 0.97,
                    "at_risk": 40,
                    "events": 4,
                },
                {
                    "time": 13.0,
                    "survival": 0.5,
                    "lower": 0.35,
                    "upper": 0.65,
                    "at_risk": 30,
                    "events": 12,
                },
            ],
            "censored": [{"time": 20.0, "survival": 0.5}],
        },
        "curves": [
            {
                "name": "high",
                "samples": 20,
                "events": 16,
                "median_survival": 9.0,
                "steps": [
                    {
                        "time": 9.0,
                        "survival": 0.5,
                        "lower": 0.3,
                        "upper": 0.7,
                        "at_risk": 20,
                        "events": 10,
                    }
                ],
                "censored": [{"time": 18.0, "survival": 0.5}],
            },
            {
                "name": "low",
                "samples": 20,
                "events": 8,
                "median_survival": None,
                "steps": [
                    {
                        "time": 14.0,
                        "survival": 0.6,
                        "lower": 0.4,
                        "upper": 0.8,
                        "at_risk": 20,
                        "events": 8,
                    }
                ],
                "censored": [{"time": 24.0, "survival": 0.6}],
            },
        ],
        "comparison": {
            "test": "log-rank",
            "statistic": 6.1,
            "p_value": 0.013,
            "degrees": 1,
            "observed": {"high": 16, "low": 8},
            "expected": {"high": 11.2, "low": 12.8},
        },
        "covariate_effects": [
            {
                "name": "stage=II",
                "hazard_ratio": 1.8,
                "lower": 1.1,
                "upper": 2.9,
                "statistic": 2.4,
                "p_value": 0.016,
                "direction": "shorter",
                "separated": False,
            }
        ],
        "tested_features": 500,
        "features": [
            {
                "name": "SYN00051",
                "hazard_ratio": 1.4,
                "lower": 1.2,
                "upper": 1.6,
                "statistic": 5.2,
                "p_value": 2e-7,
                "q_value": 1e-4,
                "direction": "shorter",
                "separated": False,
            }
        ],
        "assumption": {
            "method": "scaled Schoenfeld residuals (Grambsch and Therneau)",
            "transform": "rank",
            "events": 24,
            "terms": [
                {
                    "name": "stage=II",
                    "correlation": -0.31,
                    "statistic": 6.4,
                    "p_value": 0.011,
                    "points": [
                        {"time": 4.0, "log_hazard": 1.2, "fitted": 0.9},
                        {"time": 13.0, "log_hazard": 0.1, "fitted": 0.3},
                    ],
                    "slope": -0.07,
                    "intercept": 1.2,
                }
            ],
            "global_statistic": 6.4,
            "global_p_value": 0.011,
            "degrees": 1,
        },
        "competing_risks": {
            "censored_value": "still event-free",
            "causes": [
                {
                    "cause": "other death",
                    "events": 9,
                    "final": 0.31,
                    "overstated_by": None,
                    "steps": [{"time": 4.0, "incidence": 0.1}, {"time": 13.0, "incidence": 0.31}],
                },
                {
                    "cause": "relapse",
                    "events": 15,
                    "final": 0.44,
                    "overstated_by": 0.62,
                    "steps": [{"time": 4.0, "incidence": 0.2}, {"time": 13.0, "incidence": 0.44}],
                },
            ],
            "event_free": 0.25,
        },
        "period_hazards": {
            "breaks": [6.0],
            "periods": [
                {
                    "name": "arm=treated",
                    "start": 0.0,
                    "end": 6.0,
                    "events": 14,
                    "hazard_ratio": 0.21,
                    "lower": 0.15,
                    "upper": 0.29,
                },
                {
                    "name": "arm=treated",
                    "start": 6.0,
                    "end": 24.0,
                    "events": 10,
                    "hazard_ratio": 3.7,
                    "lower": 0.9,
                    "upper": 15.5,
                },
            ],
            "difference_statistic": 15.2,
            "difference_p_value": 9.9e-05,
            "degrees": 1,
            "converged": True,
        },
        "adjusted_for": ["stage"],
        "methods": ["Kaplan-Meier, log-rank, Cox"],
    },
}


def test_every_registered_engine_has_a_page_of_its_own() -> None:
    """A new engine without a page would silently fall back to the generic one."""
    assert set(ENGINES) == set(RESULTS)


@pytest.mark.parametrize("kind", sorted(RESULTS))
def test_each_engine_builds_figures_from_a_result(kind: str) -> None:
    sections = sections_for(kind, RESULTS[kind])
    assert sections, kind
    figures = [figure for section in sections for figure in section.figures]
    assert figures, kind
    for figure in figures:
        assert figure.svg.startswith("<svg"), (kind, figure.title)


@pytest.mark.parametrize("kind", sorted(RESULTS))
def test_a_result_missing_everything_optional_still_renders(kind: str) -> None:
    """Results are stored JSON, so an older run may not carry every key a page reads."""
    sections = sections_for(kind, {"warnings": [], "limitations": []})
    for section in sections:
        for figure in section.figures:
            assert figure.svg.startswith("<svg")


def test_an_unknown_kind_falls_back_to_a_readable_page() -> None:
    sections = sections_for("something_new", {"sample_count": 12, "findings": [1, 2, 3]})
    assert sections
    assert "no purpose-built page" in sections[0].text


def test_an_empty_result_has_no_panels() -> None:
    assert sections_for("biomarker_discovery", {}) == []


@pytest.mark.parametrize("kind", sorted(RESULTS))
def test_warnings_and_limitations_reach_the_page(kind: str) -> None:
    result = RESULTS[kind] | {"warnings": ["careful"], "limitations": ["not clinical"]}
    titles = {section.title for section in sections_for(kind, result)}
    assert {"Warnings", "Limitations"} <= titles


def test_the_activity_page_states_whether_both_controls_were_beaten() -> None:
    beaten = sections_for("compound_activity", RESULTS["compound_activity"])
    assert "found signal" in beaten[0].text
    weaker = dict(RESULTS["compound_activity"])
    weaker["performance"] = dict(weaker["performance"], beats_shuffled=False)
    assert "has not shown signal" in sections_for("compound_activity", weaker)[0].text


def test_a_metric_is_named_the_way_a_person_writes_it() -> None:
    sections = sections_for("compound_activity", RESULTS["compound_activity"])
    assert sections[0].tiles[0].label == "Mean R\u00b2"
    assert sections[1].figures[0].title.startswith("R\u00b2 by")


def test_a_pair_without_a_tm_score_says_so_rather_than_showing_a_number() -> None:
    result = dict(RESULTS["protein_structure_comparison"])
    sections = sections_for("protein_structure_comparison", result)
    pairs = next(section for section in sections if section.title == "Pairs")
    assert "TM-score" in pairs.tables[0].columns
    assert "not measured" in pairs.tables[0].rows[0]
    with_score = dict(result)
    with_score["pairs"] = [dict(row, tm_score=0.9) for row in result["pairs"]]
    with_score["pairing"] = "structure"
    scored = sections_for("protein_structure_comparison", with_score)
    pairs_again = next(section for section in scored if section.title == "Pairs")
    assert "0.900" in pairs_again.tables[0].rows[0]


def test_a_capped_volcano_says_which_features_are_missing_from_it() -> None:
    """A genome-wide run keeps its most significant features and writes the rest to a table."""
    result = RESULTS["biomarker_discovery"]
    whole = sections_for("biomarker_discovery", result)
    volcano = next(
        figure
        for section in whole
        for figure in section.figures
        if figure.title.startswith("Difference against confidence")
    )
    assert "most significant" not in volcano.note

    capped = dict(result)
    capped["differential"] = dict(
        result["differential"], tested_features=34183, features_in_table_only=32183
    )
    sections = sections_for("biomarker_discovery", capped)
    drawn = next(
        figure
        for section in sections
        for figure in section.figures
        if figure.title.startswith("Difference against confidence")
    )
    assert "most significant of 34,183" in drawn.note
    assert "32,183" in drawn.note


def test_the_microbiome_panel_shows_both_kinds_of_grouping() -> None:
    sections = sections_for("microbiome_profile", RESULTS["microbiome_profile"])
    groupings = next(section for section in sections if section.title == "Other groupings")
    assert [table.title for table in groupings.tables] == [
        "What each further grouping adds",
        "Two factors against each other",
    ]
    assert groupings.tables[1].rows[0][0] == "site x diet"
    # A run that tested neither has no empty section.
    plain = dict(RESULTS["microbiome_profile"])
    plain["factors"] = []
    plain["crossed_factors"] = []
    assert not [
        section
        for section in sections_for("microbiome_profile", plain)
        if section.title == "Other groupings"
    ]


def test_the_imaging_panel_states_the_field_the_images_were_divided_by() -> None:
    plain = dict(RESULTS["image_morphometry"])
    assert not [
        section
        for section in sections_for("image_morphometry", plain)
        if section.title == "Illumination"
    ]

    corrected = {
        **plain,
        "flat_field": "flat.tif",
        "dark_field": "dark.tif",
        "illumination_unevenness": [1.12],
        "illumination_clipped_pixels": 0,
    }
    section = next(
        item
        for item in sections_for("image_morphometry", corrected)
        if item.title == "Illumination"
    )
    printed = [cell for row in section.tables[0].rows for cell in row]
    assert "flat.tif" in printed
    assert "dark.tif" in printed
    assert "112%" in printed


def test_the_survival_panel_shows_a_covariate_that_changed() -> None:
    result = {
        **RESULTS["survival_analysis"],
        "time_varying": {
            "effects": [
                {
                    "name": "exposed",
                    "hazard_ratio": 2.6,
                    "lower": 1.6,
                    "upper": 4.4,
                    "statistic": 3.7,
                    "p_value": 0.0002,
                }
            ],
            "rows": 751,
            "people": 300,
            "events": 231,
            "dropped_measurements": 4,
            "measurement_time_column": "measured_at",
            "converged": True,
        },
    }

    section = next(
        item
        for item in sections_for("survival_analysis", result)
        if item.title == "Covariates that changed"
    )
    assert "exposed" in [row[0] for row in section.tables[0].rows]
    assert "300 people became 751 rows" in section.tables[0].note
