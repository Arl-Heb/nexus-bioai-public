"""Figures built from a stored result: what they must carry, and that they draw."""

import base64
import json
import math
from typing import Any, cast

import pytest

from nexus.figures import figures_for, specs
from nexus.figures.specs import (
    SCHEMA,
    calibration,
    community_composition,
    confusion_matrix,
    feature_importance,
    heatmap,
    projection,
    roc_curve,
    subgroup_performance,
    volcano,
)

vlc = pytest.importorskip("vl_convert")


def metrics(**changes: Any) -> dict[str, Any]:
    points = [(0.0, 0.0, 0.95), (0.1, 0.6, 0.6), (0.3, 0.9, 0.4), (1.0, 1.0, 0.05)]
    return {
        "threshold": 0.4,
        "sample_count": 40,
        "auroc": 0.87,
        "auroc_ci95": {"low": 0.74, "high": 0.96},
        "auprc": 0.81,
        "prevalence": 0.45,
        "brier_score": 0.14,
        "distinct_thresholds": 40,
        "roc_curve": [
            {"false_positive_rate": x, "recall": y, "threshold": t} for x, y, t in points
        ],
        "precision_recall_curve": [
            {"recall": y, "precision": 1 - x / 2, "threshold": t} for x, y, t in points
        ],
        "calibration": [
            {"mean_predicted": 0.2, "observed_fraction": 0.1},
            {"mean_predicted": 0.5, "observed_fraction": 0.55},
            {"mean_predicted": 0.8, "observed_fraction": 0.9},
        ],
        **changes,
    }


def differential(count: int = 30) -> dict[str, Any]:
    return {
        "method": "Welch's t-test with Benjamini-Hochberg correction",
        "adjusted_for": [],
        "positive_units": 20,
        "negative_units": 20,
        "tested_features": count,
        "significant_features": 3,
        "false_discovery_rate": 0.05,
        "features": [
            {
                "feature_id": f"GENE{index}",
                "log2_fold_change": (index - count / 2) / 5,
                "q_value": min(1.0, 0.001 * (index + 1)),
            }
            for index in range(count)
        ],
    }


def block() -> dict[str, Any]:
    features, samples = ["A", "B", "C"], ["s1", "s2", "s3", "s4"]
    return {
        "features": features,
        "sample_ids": samples,
        "groups": ["case", "case", "control", "control"],
        "values": [[1.2, 0.8, -1.0, -1.1], [-0.4, -0.2, 0.3, 0.3], [2.6, -0.9, 0.1, -1.8]],
        "scale": "standard deviations from the feature's own mean",
        "source": "every analysed sample (4)",
        "sampled_from": None,
    }


def renders(spec: dict[str, Any]) -> int:
    """Draw the specification, and return the size of the image. Raises if Vega refuses it."""
    return len(vlc.vegalite_to_png(vl_spec=json.dumps(spec), scale=1))


@pytest.mark.parametrize(
    "figure",
    [
        roc_curve(metrics(), "a model"),
        calibration(metrics(), "a model"),
        volcano(differential(), ["GENE1", "GENE2"]),
        heatmap(block()),
    ],
    ids=["roc", "calibration", "volcano", "heatmap"],
)
def test_every_figure_draws_and_says_what_it_is(figure: Any) -> None:
    assert figure is not None
    assert figure.spec["$schema"] == SCHEMA
    assert figure.spec["title"]["text"]
    assert figure.spec["title"]["subtitle"]
    assert figure.note
    assert renders(figure.spec) > 5000


def test_the_roc_curve_marks_chance_and_the_operating_threshold() -> None:
    figure = roc_curve(metrics(), "a model")
    assert figure is not None
    layers = figure.spec["layer"]
    assert len(layers) == 3
    chance = layers[0]["data"]["values"]
    assert chance == [{"x": 0.0, "y": 0.0}, {"x": 1.0, "y": 1.0}]
    # The marked point is the one at the threshold the metrics were measured at.
    assert layers[2]["data"]["values"][0]["Threshold"] == 0.4
    assert "0.87" in figure.spec["title"]["subtitle"][0]
    assert "95% CI" in " ".join(figure.spec["title"]["subtitle"])
    titles = [figure.spec["encoding"][channel]["title"] for channel in ("x", "y")]
    assert titles == ["False positive rate (1 - specificity)", "Recall (true positive rate)"]


def test_a_curve_with_nothing_in_it_is_not_drawn() -> None:
    assert roc_curve(metrics(roc_curve=[]), "a model") is None
    assert calibration(metrics(calibration=[]), "a model") is None
    assert volcano({**differential(), "features": []}) is None
    assert heatmap({**block(), "features": []}) is None


def test_the_volcano_labels_only_significant_selected_features() -> None:
    figure = volcano(differential(count=60), ["GENE1", "GENE55"])
    assert figure is not None
    values = figure.spec["data"]["values"]
    labelled = {point["Label"] for point in values if point["Label"]}
    # GENE55's q-value is 0.056, above the rate, so a name would say it is a finding. Only
    # GENE1, at 0.002, earns one.
    assert labelled == {"GENE1"}
    assert all(point["q-value"] is not None for point in values)


def test_the_volcano_says_what_it_left_out() -> None:
    figure = volcano(differential(count=60), [], limit=10)
    assert figure is not None
    assert len(figure.spec["data"]["values"]) == 10
    assert "50 least significant features are not drawn" in " ".join(
        figure.spec["title"]["subtitle"]
    )


def test_the_heatmap_keeps_the_order_it_was_given() -> None:
    figure = heatmap(block())
    assert figure is not None
    strip, heat = figure.spec["vconcat"]
    assert heat["encoding"]["x"]["sort"] == ["s1", "s2", "s3", "s4"]
    assert heat["encoding"]["y"]["sort"] == ["A", "B", "C"]
    assert [point["Class"] for point in strip["data"]["values"]] == [
        "case",
        "case",
        "control",
        "control",
    ]
    assert len(figure.spec["data"]["values"]) == 12


def test_the_projection_needs_two_components_and_three_samples() -> None:
    pca = {
        "sample_ids": ["s1", "s2", "s3"],
        "coordinates": [[1.0, 2.0], [-1.0, 0.5], [0.2, -2.0]],
        "explained_variance_ratio": [0.4, 0.2],
        "groups": ["case", "control", "case"],
        "batches": ["b1", "b1", "b2"],
    }
    figure = projection(pca)
    assert figure is not None
    assert renders(figure.spec) > 5000
    assert figure.spec["encoding"]["x"]["title"] == "PC1 (40.0%)"
    assert {point["Class"] for point in figure.spec["data"]["values"]} == {"case", "control"}
    by_batch = projection(pca, "batches")
    assert by_batch is not None
    assert {point["Batch"] for point in by_batch.spec["data"]["values"]} == {"b1", "b2"}
    assert projection({**pca, "coordinates": [[1.0], [2.0], [3.0]]}) is None
    assert projection({**pca, "coordinates": [[1.0, 2.0]], "sample_ids": ["s1"]}) is None


def test_a_discovery_result_offers_the_figures_it_has_the_numbers_for() -> None:
    result = {
        "primary_model": "forest",
        "models": [
            {
                "name": "forest",
                "held_out": metrics(),
                "features": [{"feature_id": "GENE1"}],
            }
        ],
        "differential": differential(),
        "pca": {
            "sample_ids": ["s1", "s2", "s3"],
            "coordinates": [[1.0, 2.0], [-1.0, 0.5], [0.2, -2.0]],
            "explained_variance_ratio": [0.4, 0.2],
            "groups": ["case", "control", "case"],
            "batches": [],
        },
        "expression_block": block(),
    }
    keys = [figure.key for figure in figures_for("biomarker_discovery", result)]
    assert keys == [
        "roc_curve",
        "precision_recall_curve",
        "calibration",
        "volcano",
        "projection_by_groups",
        "projection_by_batches",
        "heatmap",
    ]
    # An unknown kind offers nothing rather than guessing.
    assert figures_for("compound_profile", result) == []


def microbiome_result() -> dict[str, Any]:
    samples = [
        {
            "sample_id": f"s{index}",
            "group": "case" if index % 2 else "control",
            "read_depth": 10_000,
            "observed_taxa": 40 + index,
            "shannon": 3.0 + index / 20,
            "simpson": 0.9,
            "evenness": 0.8,
        }
        for index in range(8)
    ]
    return {
        "groups": ["case", "control"],
        "diversity": samples,
        "diversity_comparisons": [
            {
                "metric": "shannon",
                "unit": "sample",
                "test": "Welch t-test",
                "first_mean": 3.2,
                "second_mean": 3.1,
                "difference": 0.1,
                "p_value": 0.21,
            }
        ],
        "ordination": {
            "method": "Principal coordinates on Bray-Curtis",
            "axes": ["1", "2"],
            "explained_fraction": [0.31, 0.18],
            "coordinates": {
                sample["sample_id"]: [index / 5 - 0.6, (index % 3) / 4 - 0.3]
                for index, sample in enumerate(samples)
            },
            "negative_eigenvalue_fraction": 0.07,
        },
        "separation": {
            "test": "PERMANOVA",
            "pseudo_f": 2.4,
            "r_squared": 0.18,
            "p_value": 0.03,
            "permutations": 999,
        },
        "differences": [
            {
                "taxon_id": f"OTU{index}",
                "prevalence": 0.8,
                "mean_first": 1.0,
                "mean_second": 0.2,
                "difference": 1.5 - index / 2,
                "effect_size": 0.9,
                "p_value": 0.001 * (index + 1),
                "q_value": 0.01 * (index + 1),
                "reported_contaminant": index == 2,
            }
            for index in range(6)
        ],
    }


def compound_result() -> dict[str, Any]:
    return {
        "compound_count": 3,
        "lipinski_passing": 2,
        "descriptors": [
            {
                "compound_id": f"C{index}",
                "canonical_smiles": "CCO",
                "molecular_weight": 150.0 + 200 * index,
                "log_p": 1.0 + index,
                "drug_likeness": 0.6,
                "lipinski_violations": 1 if index == 2 else 0,
            }
            for index in range(3)
        ],
    }


def literature_result() -> dict[str, Any]:
    return {
        "record_count": 30,
        "with_abstract": 25,
        "earliest_year": 2018,
        "latest_year": 2024,
        "split_year": 2021,
        "per_year": [{"year": year, "record_count": year - 2015} for year in range(2018, 2025)],
    }


def test_the_ordination_says_how_much_of_the_dissimilarity_it_holds() -> None:
    from nexus.figures.specs import ordination

    figure = ordination(microbiome_result())
    assert figure is not None
    subtitle = " ".join(figure.spec["title"]["subtitle"])
    assert "31.0%" in subtitle
    assert "PERMANOVA" in subtitle
    # The share the flat picture cannot hold is stated, not hidden.
    assert "7.0%" in subtitle
    assert renders(figure.spec) > 5000


def test_diversity_draws_every_sample_and_the_test_behind_it() -> None:
    from nexus.figures.specs import diversity

    figure = diversity(microbiome_result())
    assert figure is not None
    assert len(figure.spec["data"]["values"]) == 8
    assert "p 0.210" in " ".join(figure.spec["title"]["subtitle"])
    # The mean is drawn in its own colour, or the group colour would hide it.
    assert figure.spec["layer"][1]["encoding"]["color"] == {"value": "#333333"}
    assert renders(figure.spec) > 5000
    assert diversity({"diversity": []}) is None


def test_a_result_stored_before_a_field_existed_still_draws() -> None:
    """Seven microbiome runs from 22 and 23 December carry no `test` key, and raised KeyError.

    Figures are drawn from the stored result, so a field the schema gives a default has to be
    read with one here too.
    """
    import copy

    from nexus.figures.specs import diversity

    stored = copy.deepcopy(microbiome_result())
    for comparison in stored["diversity_comparisons"]:
        comparison.pop("test")
    figure = diversity(stored)
    assert figure is not None
    assert "Welch t-test: p 0.210" in " ".join(figure.spec["title"]["subtitle"])


def test_the_taxa_figure_marks_a_genus_seen_in_blank_controls() -> None:
    from nexus.figures.specs import differential_taxa

    figure = differential_taxa(microbiome_result())
    assert figure is not None
    statuses = {point["Taxon"]: point["Status"] for point in figure.spec["data"]["values"]}
    assert statuses["OTU2"] == "reported in blank controls"
    assert statuses["OTU0"] == "q <= 0.05"
    assert statuses["OTU5"] == "q > 0.05"
    assert renders(figure.spec) > 5000


def test_the_property_space_draws_the_rule_of_five_only_when_it_is_near() -> None:
    from nexus.figures.specs import property_space

    figure = property_space(compound_result())
    assert figure is not None
    assert len(figure.spec["layer"]) == 3, "the two limit lines are drawn beside the points"
    assert renders(figure.spec) > 5000
    small = {
        **compound_result(),
        "descriptors": [
            {**compound, "molecular_weight": 150.0, "log_p": 1.5}
            for compound in compound_result()["descriptors"]
        ],
    }
    close = property_space(small)
    assert close is not None
    assert len(close.spec["layer"]) == 1
    assert "not drawn" in " ".join(close.spec["title"]["subtitle"])


def test_the_publication_trend_marks_the_split_year() -> None:
    from nexus.figures.specs import publication_trend

    figure = publication_trend(literature_result())
    assert figure is not None
    marks = figure.spec["layer"]
    assert len(marks) == 2
    assert {point["at"] for point in marks[1]["data"]["values"]} == {2021}
    assert renders(figure.spec) > 5000


def test_each_engine_offers_its_own_figures() -> None:
    assert [figure.key for figure in figures_for("microbiome_profile", microbiome_result())] == [
        "ordination",
        "diversity_shannon",
        "diversity_observed_taxa",
        "differential_taxa",
    ]
    with_spread = {**microbiome_result(), **_spread_result(), **_screen_result()}
    offered = [figure.key for figure in figures_for("microbiome_profile", with_spread)]
    assert "group_spread" in offered
    assert "contamination_screen" in offered
    assert [figure.key for figure in figures_for("compound_profile", compound_result())] == [
        "property_space"
    ]
    with_map = {**compound_result(), **placed_result(["Cluster 1", "Cluster 1", "No neighbour"])}
    assert [figure.key for figure in figures_for("compound_profile", with_map)] == [
        "property_space",
        "distance_map",
    ]
    assert [figure.key for figure in figures_for("literature_profile", literature_result())] == [
        "publication_trend"
    ]


def imaging_result() -> dict[str, Any]:
    images = [
        {
            "image": f"i{index}.png",
            "width": 512,
            "height": 512,
            "group": "case" if index % 2 else "control",
            "threshold": 0.4,
            "object_count": 20 + index,
            "objects_per_megapixel": 80.0,
            "covered_fraction": 0.2,
            "mean_area": 120.0,
            "mean_eccentricity": 0.5,
            "mean_solidity": 0.9,
            "mean_object_intensity": 0.6,
            "focus": 10.0 * (index + 1),
            "signal_to_noise": 3.0 + index / 10,
            "saturated_fraction": 0.0,
        }
        for index in range(4)
    ]
    objects = [
        {
            "image": f"i{index % 4}.png",
            "label": index,
            "area": 100.0 + index,
            "equivalent_diameter": 11.0,
            "perimeter": 40.0,
            "eccentricity": 0.4,
            "solidity": 0.95,
            "mean_intensity": 0.7,
            "centroid_row": 10.0,
            "centroid_column": 20.0,
            "area_um2": None,
        }
        for index in range(12)
    ]
    return {
        "image_count": 4,
        "images": images,
        "objects": objects,
        "object_count": 12,
        "reported_objects": 12,
        "first_group_images": 2,
        "second_group_images": 2,
        "comparisons": [
            {
                "measure": "object_count",
                "first_mean": 20.0,
                "second_mean": 24.0,
                "difference": 4.0,
                "p_value": 0.02,
                "q_value": 0.04,
            },
            {
                "measure": "mean_area",
                "first_mean": 100.0,
                "second_mean": 104.0,
                "difference": 4.0,
                "p_value": 0.5,
                "q_value": 0.5,
            },
        ],
    }


def protein_result() -> dict[str, Any]:
    return {
        "sequence_count": 3,
        "descriptors": [
            {
                "identifier": f"P{index}",
                "description": "",
                "length": 100 + 40 * index,
                "composition": {"A": 0.2 + index / 10, "G": 0.3, "L": 0.5 - index / 10},
                "molecular_weight": 11000.0,
                "isoelectric_point": 6.5,
                "gravy": -0.2,
                "aromaticity": 0.08,
                "instability_index": 30.0,
            }
            for index in range(3)
        ],
    }


def test_imaging_figures_say_what_their_units_and_sample_are() -> None:
    from nexus.figures.specs import image_quality, measure_differences, object_sizes

    sizes = object_sizes(imaging_result())
    assert sizes is not None
    # Two groups, so each gets a panel of its own: stacked, the upper group's bars would start
    # wherever the lower group's ended and its shape would be the sum of the two.
    panel = sizes.spec["spec"]
    assert sizes.spec["facet"]["field"] == "Group"
    assert "pixels" in panel["encoding"]["x"]["title"]
    assert "No physical scale" in " ".join(sizes.spec["title"]["subtitle"])
    assert "start at zero" in sizes.note
    assert renders(sizes.spec) > 5000

    quality = image_quality(imaging_result())
    assert quality is not None
    scale = quality.spec["encoding"]["x"]["scale"]
    assert scale["type"] == "log"
    # Not niced: a log scale rounds its domain to whole powers of ten, which buries a set whose
    # focus varies in the fourth decimal inside a panel spanning a whole decade.
    assert scale["nice"] is False
    assert quality.spec["encoding"]["y"]["scale"]["padding"]
    assert renders(quality.spec) > 5000

    differences = measure_differences(imaging_result())
    assert differences is not None
    values = {point["Measure"]: point for point in differences.spec["data"]["values"]}
    assert values["object count"]["Status"] == "q <= 0.05"
    assert values["object count"]["Relative difference"] == pytest.approx(0.2)
    # The colour of "significant" is pinned to the value, not to whatever the data holds.
    assert differences.spec["encoding"]["color"]["scale"]["domain"] == [
        "q <= 0.05",
        "q > 0.05",
        "not tested",
    ]
    assert renders(differences.spec) > 5000


def _tracked_result() -> dict[str, Any]:
    """An imaging result that followed objects, with one straight path and one that wanders."""
    straight = [(10.0 + 5 * step, 10.0 + 5 * step) for step in range(6)]
    wandering = [(100.0, 100.0), (101.0, 99.0), (99.0, 101.0), (100.5, 100.5), (100.0, 99.5)]
    tracks = [
        {
            "image": "i0.png",
            "identifier": 0,
            "first_frame": 0,
            "frames": len(straight),
            "displacement_px": 35.4,
            "path_length_px": 35.4,
            "mean_step_px": 7.1,
            "straightness": 1.0,
            "mean_area_px": 120.0,
            "mean_step_um": None,
            "rows": [row for row, _ in straight],
            "columns": [column for _, column in straight],
        },
        {
            "image": "i0.png",
            "identifier": 1,
            "first_frame": 0,
            "frames": len(wandering),
            "displacement_px": 0.7,
            "path_length_px": 7.4,
            "mean_step_px": 1.9,
            "straightness": 0.09,
            "mean_area_px": 90.0,
            "mean_step_um": None,
            "rows": [row for row, _ in wandering],
            "columns": [column for _, column in wandering],
        },
        {
            "image": "i1.png",
            "identifier": 2,
            "first_frame": 1,
            "frames": 3,
            "displacement_px": 9.0,
            "path_length_px": 9.0,
            "mean_step_px": 4.5,
            "straightness": 1.0,
            "mean_area_px": 80.0,
            "mean_step_um": None,
            "rows": [5.0, 9.0, 14.0],
            "columns": [5.0, 5.0, 5.0],
        },
    ]
    return {
        **imaging_result(),
        "tracked_images": 2,
        "track_count": 3,
        "maximum_step_px": 15.0,
        "tracks": tracks,
    }


def test_the_paths_are_drawn_in_the_shape_of_the_image_they_came_from() -> None:
    from nexus.figures.specs import object_tracks

    assert object_tracks(imaging_result()) is None
    paths = object_tracks(_tracked_result())
    assert paths is not None
    # The image with the most tracks is the one drawn, and the others are counted in words.
    assert "i0.png" in paths.spec["title"]["text"]
    assert "1 other time series" in " ".join(paths.spec["title"]["subtitle"])
    assert {point["Track"] for point in paths.spec["data"]["values"]} == {"0", "1"}
    # The frame is the image's own: a square field is drawn square, over its full extent.
    assert paths.spec["width"] == paths.spec["height"]
    assert paths.spec["encoding"]["x"]["scale"]["domain"] == [0, 512]
    assert paths.spec["encoding"]["y"]["scale"] == {"domain": [0, 512], "reverse": True}
    assert renders(paths.spec) > 5000


def _growing_result() -> dict[str, object]:
    """Three objects whose areas climb, and one that holds still."""
    tracks = []
    for index, rate in enumerate((12.0, 9.0, 15.0, 0.0)):
        areas = [100.0 + rate * frame for frame in range(6)]
        tracks.append(
            {
                "image": "i0.png",
                "identifier": index,
                "first_frame": 0,
                "frames": 6,
                "displacement_px": 1.0,
                "path_length_px": 1.0,
                "mean_step_px": 0.2,
                "straightness": 1.0,
                "mean_area_px": float(sum(areas) / len(areas)),
                "area_per_frame_px": rate,
                "mean_step_um": None,
                "rows": [5.0] * 6,
                "columns": [5.0] * 6,
                "areas": areas,
                "seen_in": list(range(6)),
            }
        )
    return {
        **imaging_result(),
        "tracked_images": 1,
        "track_count": len(tracks),
        "maximum_step_px": 15.0,
        "tracks": tracks,
        "growth": {
            "tracks": 4,
            "median_area_per_frame_px": 10.5,
            "mean_area_per_frame_px": 9.0,
            "statistic": 3.1,
            "p_value": 0.013,
            "median_area_per_frame_um2": None,
        },
    }


def test_the_growth_figure_draws_each_object_rather_than_the_summary() -> None:
    from nexus.figures.specs import object_growth

    # A run that followed objects but fitted no rate has nothing to draw.
    assert object_growth(_tracked_result()) is None
    drawn = object_growth(_growing_result())
    assert drawn is not None
    assert len({point["Track"] for point in drawn.spec["data"]["values"]}) == 4
    subtitle = " ".join(drawn.spec["title"]["subtitle"])
    assert "grew by 10.50 pixels" in subtitle
    assert "p = 0.013" in subtitle
    # Frames are counted, so the axis must not offer halves of one.
    assert drawn.spec["encoding"]["x"]["axis"]["tickMinStep"] == 1
    assert renders(drawn.spec) > 5000


def test_the_growth_figure_only_diverges_where_the_objects_go_both_ways() -> None:
    """A legend showing a colour for shrinking objects, in a run that has none, is a claim."""
    from nexus.figures.specs import object_growth

    climbing = object_growth(_growing_result())
    assert climbing is not None
    assert climbing.spec["layer"][0]["encoding"]["color"]["scale"]["domain"][0] == 0.0

    result = _growing_result()
    tracks = cast(list[dict[str, object]], result["tracks"])
    for track, rate in zip(tracks, (12.0, -9.0, 15.0, 0.0), strict=True):
        track["area_per_frame_px"] = rate
    both = object_growth(result)
    assert both is not None
    assert len(both.spec["layer"][0]["encoding"]["color"]["scale"]["domain"]) == 3


def test_protein_figures_describe_the_sequences_they_drew() -> None:
    from nexus.figures.specs import composition, sequence_lengths

    lengths = sequence_lengths(protein_result())
    assert lengths is not None
    assert "From 100 to 180 residues, median 140" in " ".join(lengths.spec["title"]["subtitle"])
    assert renders(lengths.spec) > 5000

    # Every sequence the same length: one bin fills the panel and the picture is a block of
    # colour, so nothing is drawn.
    same = protein_result()
    for item in same["descriptors"]:
        item["length"] = 150
    assert sequence_lengths(same) is None

    shares = composition(protein_result())
    assert shares is not None
    assert len(shares.spec["data"]["values"]) == 9
    assert renders(shares.spec) > 5000


def test_a_run_whose_objects_share_one_position_draws_no_field_figure() -> None:
    from nexus.figures.specs import field_position

    # Every object of the fixture sits at the same place, so there is no position to read.
    assert field_position(imaging_result()) is None


def test_the_imaging_kind_offers_the_field_figures_where_it_has_them() -> None:
    result = _positioned_result(0.6)
    result["flat_field"] = "flat.tif"
    result["illumination_profile"] = [[1.0, 0.9], [0.9, 1.2]]
    assert [figure.key for figure in figures_for("image_morphometry", result)] == [
        "object_sizes",
        "image_quality",
        "measure_differences",
        "field_position",
        "illumination_field",
    ]


def test_the_imaging_and_protein_kinds_offer_their_figures() -> None:
    assert [figure.key for figure in figures_for("image_morphometry", imaging_result())] == [
        "object_sizes",
        "image_quality",
        "measure_differences",
    ]
    assert [figure.key for figure in figures_for("image_morphometry", _tracked_result())] == [
        "object_sizes",
        "image_quality",
        "measure_differences",
        "object_tracks",
    ]
    assert [figure.key for figure in figures_for("image_morphometry", _growing_result())] == [
        "object_sizes",
        "image_quality",
        "measure_differences",
        "object_tracks",
        "object_growth",
    ]
    assert [
        figure.key for figure in figures_for("protein_sequence_analysis", protein_result())
    ] == ["sequence_lengths", "composition"]
    with_map = {**protein_result(), **placed_result(["Cluster 1", "Cluster 1", "No cluster"])}
    assert [figure.key for figure in figures_for("protein_sequence_analysis", with_map)] == [
        "sequence_lengths",
        "composition",
        "distance_map",
    ]


def test_a_similarity_map_is_drawn_only_when_there_is_a_network_to_see() -> None:
    from nexus.figures.specs import similarity_map

    compounds = [f"C{index}" for index in range(8)]
    pairs = [
        {"first": compounds[index], "second": compounds[index + 1], "tanimoto": 0.8}
        for index in range(7)
    ]
    result: dict[str, Any] = {
        "compound_count": 10,
        "neighbours": pairs,
        "scaffolds": [{"scaffold": "c1ccccc1", "members": compounds[:4], "compound_count": 4}],
    }
    figure = similarity_map(result)
    assert figure is not None
    nodes = figure.spec["data"]["values"]
    assert len(nodes) == 8
    assert {node["Group"] for node in nodes} == {"scaffold 1", "no group"}
    assert all(0.0 <= node["x"] <= 1.0 for node in nodes)
    assert "2 compounds resemble nothing else" in " ".join(figure.spec["title"]["subtitle"])
    assert renders(figure.spec) > 5000
    # Three pairs is a picture of nothing, so none is offered.
    assert similarity_map({**result, "neighbours": pairs[:2]}) is None


def test_group_balance_draws_a_bar_per_batch_and_needs_two_of_them() -> None:
    from nexus.figures.specs import group_balance

    quality = {
        "batch_label_association": 0.88,
        "group_batch_counts": [
            {"batch": "B1", "group": "case", "samples": 2},
            {"batch": "B1", "group": "control", "samples": 18},
            {"batch": "B2", "group": "case", "samples": 19},
            {"batch": "B2", "group": "control", "samples": 1},
        ],
    }
    figure = group_balance(quality)
    assert figure is not None
    assert figure.spec["title"]["text"] == "The two groups across 2 batches"
    assert "Cramér's V between batch and group is 0.88" in " ".join(
        figure.spec["title"]["subtitle"]
    )
    shares = {
        (row["Batch"], row["Group"]): row["Share of the batch"]
        for row in figure.spec["data"]["values"]
    }
    assert shares[("B1", "control")] == 0.9
    assert shares[("B2", "case")] == 0.95
    # The tallest bar gets air above it, or it draws flush against the frame.
    assert figure.spec["encoding"]["y"]["scale"]["domainMax"] > 20
    assert group_balance({"group_batch_counts": []}) is None
    one = dict(quality)
    one["group_batch_counts"] = [{"batch": "B1", "group": "case", "samples": 3}]
    assert group_balance(one) is None, "one batch is not a balance"


def test_group_balance_says_when_nothing_measured_the_association() -> None:
    from nexus.figures.specs import group_balance

    figure = group_balance(
        {
            "group_batch_counts": [
                {"batch": "B1", "group": "case", "samples": 5},
                {"batch": "B2", "group": "case", "samples": 5},
            ]
        }
    )
    assert figure is not None
    assert "No association was measured" in " ".join(figure.spec["title"]["subtitle"])
    assert figure.spec["encoding"]["color"]["scale"]["domain"] == ["case"]


def test_sample_quality_orders_the_samples_and_marks_the_unusual_ones() -> None:
    from nexus.figures.specs import sample_quality

    quality: dict[str, Any] = {
        "sample_count": 4,
        "feature_count": 500,
        "missing_fraction": 0.012,
        "samples": [
            {
                "sample_id": f"s{index}",
                "missing_fraction": 0.01 * index,
                "zero_fraction": 0.1,
                "median_expression": 10.0 - index / 4,
                "outlier": index == 3,
            }
            for index in range(4)
        ],
    }
    figure = sample_quality(quality)
    assert figure is not None
    assert figure.spec["encoding"]["x"]["sort"] == {"field": "Median expression"}
    statuses = {point["Sample"]: point["Status"] for point in figure.spec["data"]["values"]}
    assert statuses == {
        "s0": "ordinary",
        "s1": "ordinary",
        "s2": "ordinary",
        "s3": "unusual profile",
    }
    subtitle = " ".join(figure.spec["title"]["subtitle"])
    assert "1.2% of all values missing" in subtitle
    assert "not a reason to drop it" in subtitle
    assert renders(figure.spec) > 5000
    assert sample_quality({"samples": []}) is None
    assert figure.spec["encoding"]["color"]["scale"]["domain"] == [
        "ordinary",
        "unusual profile",
    ]
    # A cohort with nothing unusual in it should not offer a colour for the unusual.
    ordinary: dict[str, Any] = dict(quality)
    ordinary["samples"] = [dict(sample, outlier=False) for sample in quality["samples"]]
    settled = sample_quality(ordinary)
    assert settled is not None
    scale = settled.spec["encoding"]["color"]["scale"]
    assert scale["domain"] == ["ordinary"]
    assert scale["range"] == figure.spec["encoding"]["color"]["scale"]["range"][:1]


def activity_result(**changes: Any) -> dict[str, Any]:
    predictions = [
        {
            "compound_id": f"CMP{index:03d}",
            "measured": 5.0 + index / 10,
            "predicted": 5.2 + index / 14,
            "nearest_similarity": 0.2 + (index % 5) / 10,
            "inside_domain": index % 3 == 0,
        }
        for index in range(30)
    ]
    result: dict[str, Any] = {
        "task": "regression",
        "activity_column": "pchembl_value",
        "predictions": predictions,
        "domain": {"threshold": 0.4, "median_similarity": 0.35},
        "performance": {
            "metric": "r2",
            "mean": 0.58,
            "lowest": 0.41,
            "highest": 0.70,
            "baseline": -0.02,
            "shuffled_mean": -0.12,
            "beats_baseline": True,
            "beats_shuffled": True,
        },
        "folds": [
            {"fold": index, "score": 0.4 + index / 20, "test_compounds": 40, "test_scaffolds": 9}
            for index in range(1, 4)
        ],
    }
    result.update(changes)
    return result


def test_the_activity_fit_colours_by_the_applicability_domain_and_draws() -> None:
    from nexus.figures.specs import activity_fit

    figure = activity_fit(activity_result())
    assert figure is not None
    colour = figure.spec["layer"][1]["encoding"]["color"]["scale"]
    assert colour["domain"] == ["inside the domain", "outside it"], "named, so a cohort with no"
    subtitle = " ".join(figure.spec["title"]["subtitle"])
    assert "r2 0.580 over 30 held-out compounds" in subtitle
    assert "10 sit inside the model's applicability domain" in subtitle
    assert "20 outside it" in subtitle
    # The identity line is a dataset of its own: two points, not one per compound.
    assert len(figure.spec["layer"][0]["data"]["values"]) == 2
    assert figure.spec["encoding"]["x"]["axis"]["title"] == "Measured pchembl_value"
    # Both axes carry the same quantity, so a point's distance from the line must mean the same
    # up as it does across: one domain, square panel.
    assert figure.spec["encoding"]["x"]["scale"] == figure.spec["encoding"]["y"]["scale"]
    assert figure.spec["width"] == figure.spec["height"]
    assert renders(figure.spec) > 5000
    assert activity_fit({"predictions": []}) is None


def test_the_fold_scores_put_the_two_baselines_beside_the_folds() -> None:
    from nexus.figures.specs import fold_scores

    figure = fold_scores(activity_result())
    assert figure is not None
    rows = {row["Fold"]: row for row in figure.spec["data"]["values"]}
    assert set(rows) == {"fold 1", "fold 2", "fold 3", "no features", "shuffled labels"}
    assert rows["no features"]["Kind"] == "baseline"
    assert rows["shuffled labels"]["Score"] == -0.12
    assert "this one beats both" in " ".join(figure.spec["title"]["subtitle"])
    assert renders(figure.spec) > 5000
    # Without the shuffled control the figure still draws, and says less.
    thinner = activity_result()
    thinner["performance"] = dict(thinner["performance"], shuffled_mean=None, beats_shuffled=None)
    other = fold_scores(thinner)
    assert other is not None
    assert "does not clearly beat both" in " ".join(other.spec["title"]["subtitle"])
    assert fold_scores({"folds": [], "performance": {}}) is None


def test_both_activity_kinds_now_have_figures() -> None:
    assert [figure.key for figure in figures_for("compound_activity", activity_result())] == [
        "activity_fit",
        "fold_scores",
    ]
    validation = {
        "task": "regression",
        "metric": "r2",
        "external_score": 0.31,
        "predictions": activity_result()["predictions"],
        "domain": {"threshold": 0.4},
    }
    figures = figures_for("compound_activity_validation", validation)
    assert [figure.key for figure in figures] == ["activity_fit"]
    assert "independent compound set" in figures[0].title


def test_a_comparison_draws_every_model_of_every_run_on_one_metric() -> None:
    from nexus.figures.specs import run_comparison

    comparison: dict[str, Any] = {
        "runs": [
            {
                "run_id": "11111111-1111-1111-1111-111111111111",
                "models": {
                    "logistic_regression": {"auroc": 0.91, "accuracy": 0.84},
                    "random_forest": {"auroc": 0.88, "accuracy": 0.81},
                },
            },
            {
                "run_id": "22222222-2222-2222-2222-222222222222",
                "models": {
                    "logistic_regression": {"auroc": 0.95, "accuracy": 0.88},
                    "random_forest": {"auroc": 0.93, "accuracy": 0.86},
                },
            },
        ],
        "config_differences": {"feature_count": {"a": 50, "b": 200}},
        "same_dataset_version": True,
    }
    figure = run_comparison(comparison)
    assert figure is not None
    # AUROC comes before accuracy in the headline order, and both runs report it.
    assert figure.title == "auroc across 2 runs"
    assert {row["Score"] for row in figure.spec["data"]["values"]} == {0.91, 0.88, 0.95, 0.93}
    assert {row["Run"] for row in figure.spec["data"]["values"]} == {"11111111", "22222222"}
    subtitle = " ".join(figure.spec["title"]["subtitle"])
    assert "What differs between them: feature_count" in subtitle
    assert "same dataset version" in subtitle
    assert renders(figure.spec) > 5000

    # Different dataset versions: the figure says a difference is not the configuration's alone.
    other = run_comparison(dict(comparison, same_dataset_version=False))
    assert other is not None
    assert "not the configuration's alone" in " ".join(other.spec["title"]["subtitle"])
    # One run is not a comparison, and models with nothing in common give no figure.
    assert run_comparison({"runs": comparison["runs"][:1]}) is None
    assert (
        run_comparison(
            {
                "runs": [
                    {"run_id": "a", "models": {"one": {"auroc": 0.9}}},
                    {"run_id": "b", "models": {"two": {"silhouette": 0.4}}},
                ]
            }
        )
        is None
    )


def test_a_term_network_is_labelled_and_grouped_by_what_is_rising() -> None:
    from nexus.figures.palette import CATEGORIES
    from nexus.figures.specs import term_network

    links = [
        {"first": first, "second": second, "record_count": 20 - index, "strength": 0.4}
        for index, (first, second) in enumerate(
            [
                ("hypoxia", "tumour"),
                ("hypoxia", "angiogenesis"),
                ("tumour", "angiogenesis"),
                ("sequencing", "variant"),
                ("sequencing", "transcriptome"),
                ("variant", "transcriptome"),
                ("hypoxia", "sequencing"),
            ]
        )
    ]
    figure = term_network({"term_links": links, "rising_terms": [{"term": "hypoxia"}]})
    assert figure is not None
    layers = figure.spec["layer"]
    # Lines, points and the names: a network of terms without its terms says nothing.
    assert [layer["mark"]["type"] for layer in layers] == ["rule", "circle", "text"]
    assert layers[2]["encoding"]["text"]["field"] == "Name"
    # Named, and only as many colours as there are groups in the picture.
    colour = layers[1]["encoding"]["color"]
    assert colour["scale"] == {"domain": ["rising", "steady"], "range": list(CATEGORIES)[:2]}
    assert colour["legend"]["title"] == "Over the years"
    groups = {node["Name"]: node["Group"] for node in figure.spec["data"]["values"]}
    assert groups["hypoxia"] == "rising"
    assert groups["tumour"] == "steady"
    assert "20 records" in " ".join(figure.spec["title"]["subtitle"])
    assert renders(figure.spec) > 5000
    assert term_network({"term_links": []}) is None


def test_the_literature_kind_now_draws_its_network() -> None:
    result = {
        "per_year": [{"year": 2020, "record_count": 5}, {"year": 2021, "record_count": 9}],
        "record_count": 14,
        "earliest_year": 2020,
        "latest_year": 2021,
        "with_abstract": 12,
        "term_links": [
            {"first": f"term {index}", "second": f"other {index}", "record_count": 4,
             "strength": 0.3}
            for index in range(8)
        ],
    }  # fmt: skip
    assert [figure.key for figure in figures_for("literature_profile", result)] == [
        "publication_trend",
        "term_network",
    ]


def test_the_confusion_matrix_holds_four_cells_and_their_shares() -> None:
    figure = confusion_matrix(
        metrics(
            confusion_matrix={
                "true_positive": 12,
                "false_negative": 3,
                "false_positive": 4,
                "true_negative": 11,
            }
        ),
        "random_forest",
    )
    assert figure is not None
    cells = {(row["Actual"], row["Predicted"]): row for row in figure.spec["data"]["values"]}
    assert len(cells) == 4
    assert cells[("positive", "positive")]["Samples"] == 12
    assert cells[("positive", "positive")]["Share of actual class"] == pytest.approx(12 / 15)
    assert cells[("negative", "negative")]["Share of actual class"] == pytest.approx(11 / 15)
    assert "30 held-out samples" in " ".join(figure.spec["title"]["subtitle"])
    assert renders(figure.spec) > 5000


def test_a_metrics_block_without_counts_draws_no_matrix() -> None:
    assert confusion_matrix(metrics(), "logistic") is None
    assert confusion_matrix(metrics(confusion_matrix={"true_positive": 1}), "logistic") is None


def test_importances_are_ordered_by_the_drop_they_measure() -> None:
    result = {
        "primary_model": "random_forest",
        "models": [
            {
                "name": "random_forest",
                "features": [
                    {
                        "feature_id": f"SYN{index}",
                        "native_importance": 0.1,
                        "permutation_importance": value,
                        "permutation_sd": 0.01,
                        "selection_frequency": 0.8,
                    }
                    for index, value in enumerate([0.01, 0.05, -0.02, 0.03])
                ],
            }
        ],
    }
    figure = feature_importance(result)
    assert figure is not None
    assert [row["Feature"] for row in figure.spec["data"]["values"]] == [
        "SYN1",
        "SYN3",
        "SYN0",
        "SYN2",
    ]
    assert figure.spec["encoding"]["y"]["sort"] == ["SYN1", "SYN3", "SYN0", "SYN2"]
    assert renders(figure.spec) > 5000


def test_one_measured_feature_is_not_a_ranking() -> None:
    result = {
        "primary_model": "logistic",
        "models": [
            {
                "name": "logistic",
                "features": [
                    {"feature_id": "SYN0", "permutation_importance": 0.02},
                    {"feature_id": "SYN1", "permutation_importance": None},
                ],
            }
        ],
    }
    assert feature_importance(result) is None
    assert feature_importance({"primary_model": "logistic", "models": []}) is None


def test_subgroups_are_drawn_against_chance_with_their_sizes() -> None:
    result = {
        "primary_model": "random_forest",
        "models": [
            {
                "name": "random_forest",
                "subgroups": [
                    {
                        "column": "sex",
                        "value": "female",
                        "sample_count": 18,
                        "positive_count": 9,
                        "accuracy": 0.83,
                        "recall": 0.78,
                        "specificity": 0.89,
                        "auroc": 0.91,
                    },
                    {
                        "column": "sex",
                        "value": "male",
                        "sample_count": 12,
                        "positive_count": 5,
                        "accuracy": 0.67,
                        "recall": 0.60,
                        "specificity": 0.71,
                        "auroc": 0.64,
                    },
                    {
                        "column": "site",
                        "value": "b",
                        "sample_count": 6,
                        "positive_count": 0,
                        "accuracy": None,
                        "recall": None,
                        "specificity": None,
                        "auroc": None,
                    },
                ],
            }
        ],
    }
    figure = subgroup_performance(result)
    assert figure is not None
    assert [row["Subgroup"] for row in figure.spec["data"]["values"]] == [
        "sex: female",
        "sex: male",
    ]
    assert figure.spec["encoding"]["x"]["scale"]["domain"] == [0, 1]
    chance = figure.spec["layer"][-1]
    assert chance["data"]["values"] == [{"chance": 0.5}]
    assert chance["encoding"]["y"] is None
    assert "The smallest holds 12 samples" in " ".join(figure.spec["title"]["subtitle"])
    assert renders(figure.spec) > 5000


def test_a_single_scored_subgroup_is_not_a_comparison() -> None:
    result = {
        "primary_model": "random_forest",
        "models": [
            {
                "name": "random_forest",
                "subgroups": [
                    {"column": "sex", "value": "female", "sample_count": 18, "auroc": 0.9},
                    {"column": "sex", "value": "male", "sample_count": 4, "auroc": None},
                ],
            }
        ],
    }
    assert subgroup_performance(result) is None


def test_the_discovery_kind_draws_the_three_model_figures() -> None:
    result = {
        "quality": {"samples": []},
        "differential": {"features": []},
        "pca": {"points": []},
        "primary_model": "random_forest",
        "models": [
            {
                "name": "random_forest",
                "held_out": metrics(
                    confusion_matrix={
                        "true_positive": 12,
                        "false_negative": 3,
                        "false_positive": 4,
                        "true_negative": 11,
                    }
                ),
                "features": [
                    {"feature_id": f"SYN{index}", "permutation_importance": 0.1 * index}
                    for index in range(4)
                ],
                "subgroups": [
                    {"column": "sex", "value": "female", "sample_count": 18, "auroc": 0.9},
                    {"column": "sex", "value": "male", "sample_count": 12, "auroc": 0.7},
                ],
            }
        ],
    }
    keys = [figure.key for figure in figures_for("biomarker_discovery", result)]
    assert keys[-3:] == ["confusion_matrix", "feature_importance", "subgroup_performance"]


def composition_result(groups: int = 2, samples: int = 6) -> dict[str, Any]:
    taxa = [f"OTU{index:03d}" for index in range(8)]
    names = ["control", "treated", "third"][:groups]
    return {
        "composition": {
            "taxa": taxa,
            "depth": 2210,
            "samples_shown": groups * samples,
            "samples": [
                {
                    "sample_id": f"{group}-{index}",
                    "group": group,
                    "shares": [0.05 + 0.01 * index] * 8 + [0.6 - 0.08 * index],
                }
                for group in names
                for index in range(samples)
            ],
        }
    }


def test_a_composition_stacks_each_sample_with_the_rest_in_one_band() -> None:
    figure = community_composition(composition_result())
    assert figure is not None
    rows = figure.spec["data"]["values"]
    assert len(rows) == 12 * 9
    assert rows[8]["Taxon"] == "everything else"
    colour = figure.spec["encoding"]["color"]["scale"]
    assert len(colour["domain"]) == len(colour["range"]) == 9
    assert len(set(colour["range"])) == 9
    assert figure.spec["encoding"]["y"]["stack"] == "normalize"
    assert figure.spec["encoding"]["column"]["field"] == "Group"
    assert "2210 reads per sample" in " ".join(figure.spec["title"]["subtitle"])
    assert renders(figure.spec) > 5000


def test_a_thinned_composition_says_how_many_samples_it_draws() -> None:
    result = composition_result()
    result["composition"]["samples_shown"] = 400
    figure = community_composition(result)
    assert figure is not None
    assert "12 of the cohort's 400 samples" in " ".join(figure.spec["title"]["subtitle"])


def test_a_result_without_a_composition_draws_none() -> None:
    assert community_composition({}) is None
    assert community_composition({"composition": {"taxa": [], "samples": []}}) is None


def test_the_microbiome_kind_draws_the_composition_after_the_ordination() -> None:
    result = {
        "ordination": {"coordinates": {}, "axes": [], "explained_fraction": []},
        "diversity": [],
        "differences": [],
        **composition_result(),
    }
    keys = [figure.key for figure in figures_for("microbiome_profile", result)]
    assert "community_composition" in keys


def placed_result(labels: list[str]) -> dict[str, Any]:
    angles = [index * 2 * math.pi / len(labels) for index in range(len(labels))]
    return {
        "similarity_map": {
            "method": "Classical multidimensional scaling",
            "distance": "One minus the Tanimoto similarity",
            "names": [f"C{index}" for index in range(len(labels))],
            "coordinates": [[math.cos(angle), math.sin(angle)] for angle in angles],
            "labels": labels,
            "label_name": "Cluster",
            "explained_fraction": [0.5, 0.3],
            "negative_eigenvalue_fraction": 0.04,
        }
    }


def test_a_distance_map_names_its_distance_and_what_the_page_loses() -> None:
    from nexus.figures.specs import distance_map

    figure = distance_map(placed_result(["Cluster 1", "Cluster 1", "No neighbour", "Cluster 2"]))
    assert figure is not None
    subtitle = " ".join(figure.spec["title"]["subtitle"])
    assert "One minus the Tanimoto similarity is the distance" in subtitle
    assert "4.0% of the eigenvalue total is negative" in subtitle
    assert figure.spec["encoding"]["x"]["title"] == "Axis 1 (50.0%)"
    rows = figure.spec["data"]["values"]
    assert [row["Cluster"] for row in rows] == [
        "Cluster 1",
        "Cluster 1",
        "No neighbour",
        "Cluster 2",
    ]


def test_a_map_losing_nothing_says_so_instead_of_printing_minus_zero() -> None:
    """The reports read "-0.0% of the eigenvalue total is negative" before this."""
    from nexus.figures.specs import distance_map

    result = placed_result(["Cluster 1", "Cluster 1", "Cluster 2", "Cluster 2"])
    result["similarity_map"]["negative_eigenvalue_fraction"] = 0.0
    figure = distance_map(result)
    assert figure is not None
    subtitle = " ".join(figure.spec["title"]["subtitle"])
    assert "No eigenvalue is negative, so the page holds the distances as they are." in subtitle
    assert "negative, which is the part" not in subtitle


def test_the_items_in_no_cluster_are_always_the_muted_colour() -> None:
    """Whatever order the clusters arrive in, the leftovers must not take a cluster's colour."""
    from nexus.figures import palette
    from nexus.figures.specs import distance_map

    figure = distance_map(placed_result(["No neighbour", "Cluster 10", "Cluster 9", "Cluster 9"]))
    assert figure is not None
    scale = figure.spec["encoding"]["color"]["scale"]
    assert scale["domain"] == ["Cluster 9", "Cluster 10", "No neighbour"]
    assert scale["range"][-1] == palette.MUTED
    assert palette.MUTED not in scale["range"][:-1]


def test_no_distance_map_without_two_axes() -> None:
    from nexus.figures.specs import distance_map

    assert distance_map({}) is None
    flat = placed_result(["Cluster 1", "Cluster 1", "Cluster 1"])
    flat["similarity_map"]["coordinates"] = [[0.1], [0.2], [0.3]]
    assert distance_map(flat) is None


def test_a_structure_run_is_drawn_only_once_it_has_a_map() -> None:
    """Chains paired by sequence have no TM-score, so that run has nothing to draw."""
    assert figures_for("protein_structure_comparison", {"chain_count": 3}) == []
    placed = placed_result(["Cluster 1", "Cluster 1", "Own fold"])
    placed["similarity_map"]["label_name"] = "Fold"
    figures = figures_for("protein_structure_comparison", placed)
    assert [figure.key for figure in figures] == ["distance_map"]
    scale = figures[0].spec["encoding"]["color"]["scale"]
    assert scale["domain"] == ["Cluster 1", "Own fold"]


def test_a_substitution_whose_pairs_disagree_is_drawn_in_grey() -> None:
    from nexus.figures import palette
    from nexus.figures.specs import substitution_effects

    result = {
        "matched_pairs": {
            "compared": 40,
            "cores": 9,
            "cliff_above": 1.0,
            "cliffs": [],
            "substitutions": [
                {
                    "from_group": "Cl[*:1]",
                    "to_group": "N[*:1]",
                    "pairs": 6,
                    "cores": 5,
                    "mean_change": -0.8,
                    "sd_change": 0.2,
                    "largest_change": -1.2,
                    "consistent": True,
                },
                {
                    "from_group": "F[*:1]",
                    "to_group": "O[*:1]",
                    "pairs": 4,
                    "cores": 3,
                    "mean_change": 0.1,
                    "sd_change": 0.9,
                    "largest_change": 1.4,
                    "consistent": False,
                },
            ],
        }
    }
    figure = substitution_effects(result)
    assert figure is not None
    rows = figure.spec["data"]["values"]
    assert [row["Agrees"] for row in rows] == ["pairs agree", "pairs disagree"]
    assert rows[0]["Low"] == pytest.approx(-1.0)
    assert rows[0]["High"] == pytest.approx(-0.6)
    scale = figure.spec["layer"][0]["encoding"]["color"]["scale"]
    assert scale["range"] == [palette.ACCENT, palette.MUTED]
    assert "407" not in " ".join(figure.spec["title"]["subtitle"])
    assert "40 comparisons over 9 cores" in " ".join(figure.spec["title"]["subtitle"])
    # The widest rule must not end on the frame, where it reads as one that was cut off.
    domain = figure.spec["encoding"]["x"]["scale"]["domain"]
    assert domain[0] < min(row["Low"] for row in rows)
    assert domain[1] > max(row["High"] for row in rows)
    # One substitution is not a comparison, so nothing is drawn.
    single = {"matched_pairs": {**result["matched_pairs"], "substitutions": [{}]}}
    assert substitution_effects(single) is None


def test_a_substitution_is_drawn_as_two_fragments_and_the_change_between_them() -> None:
    from nexus.figures.export import to_csv
    from nexus.figures.specs import PICTURE_PREFIX, substitution_pictures

    result = {
        "matched_pairs": {
            "compared": 40,
            "cores": 9,
            "cliff_above": 1.0,
            "cliffs": [],
            "substitutions": [
                {
                    "from_group": "Cl[*:1]",
                    "to_group": "N[*:1]",
                    "pairs": 6,
                    "cores": 5,
                    "mean_change": -0.8,
                    "sd_change": 0.2,
                    "largest_change": -1.2,
                    "consistent": True,
                },
                {
                    "from_group": "not a structure",
                    "to_group": "N[*:1]",
                    "pairs": 4,
                    "cores": 3,
                    "mean_change": 2.0,
                    "sd_change": 0.1,
                    "largest_change": 2.4,
                    "consistent": True,
                },
            ],
        }
    }
    figure = substitution_pictures(result)
    assert figure is not None
    rows = figure.spec["data"]["values"]
    # The second substitution cannot be drawn, so it is left out rather than drawn empty.
    assert {row["Substitution"] for row in rows} == {"Cl[*:1] \u2192 N[*:1]"}
    drawn = [row for row in rows if row.get("Picture")]
    assert len(drawn) == 2
    assert all(row["Picture"].startswith(PICTURE_PREFIX) for row in drawn)
    # The drawing is of the fragment, and the two sides are drawn differently.
    svg = base64.b64decode(drawn[0]["Picture"][len(PICTURE_PREFIX) :]).decode("utf-8")
    other = base64.b64decode(drawn[1]["Picture"][len(PICTURE_PREFIX) :]).decode("utf-8")
    assert svg.startswith("<?xml")
    assert "<path" in svg
    assert svg != other
    # Chlorine is drawn in RDKit's green, which is the plainest check that it is this fragment.
    assert "#00CC00" in svg
    said = [row["Said"] for row in rows if "Said" in row]
    assert said == ["-0.80 over 6 pairs"]

    # A drawing is not data, so the rows a reader can download carry the SMILES, not the image.
    written = to_csv(figure.spec).decode("utf-8")
    assert "Picture" not in written.splitlines()[0]
    assert "data:image" not in written
    assert "Cl[*:1]" in written
    assert substitution_pictures({"matched_pairs": {"substitutions": []}}) is None


def test_the_scaffolds_are_drawn_in_a_grid_ordered_by_how_many_share_them() -> None:
    from nexus.figures.specs import scaffold_pictures

    result = {
        "scaffolds": [
            {"scaffold": "c1ccccc1", "compound_count": 4, "members": ["a", "b", "c", "d"]},
            {"scaffold": "c1ccc2ccccc2c1", "compound_count": 9, "members": ["e"] * 9},
            {"scaffold": "C1CCNCC1", "compound_count": 2, "members": ["f", "g"]},
            {"scaffold": "", "compound_count": 5, "members": ["h"] * 5},
        ]
    }
    figure = scaffold_pictures(result, limit=2)
    assert figure is not None
    rows = figure.spec["data"]["values"]
    # The most common scaffold first, the one with no scaffold left out, and the limit kept.
    assert [row["Scaffold"] for row in rows] == ["c1ccc2ccccc2c1", "c1ccccc1"]
    assert [row["Compounds"] for row in rows] == [9, 4]
    assert [(row["Row"], row["Column"]) for row in rows] == [(0, 0), (0, 1)]
    assert [row["Said"] for row in rows] == ["9 compounds", "4 compounds"]
    assert "cover 13 of the set's compounds" in " ".join(figure.spec["title"]["subtitle"])
    # One scaffold is not a comparison, and a set with none is not drawn at all.
    assert scaffold_pictures({"scaffolds": result["scaffolds"][:1]}) is None
    assert scaffold_pictures({}) is None


def _tree_result() -> dict[str, Any]:
    """Two tight pairs that join late, and one compound that belongs to neither."""
    return {
        "merges": [
            {"left": "a", "right": "b", "distance": 0.2, "size": 2},
            {"left": "c", "right": "d", "distance": 0.3, "size": 2},
            {"left": "@0", "right": "@1", "distance": 0.8, "size": 4},
            {"left": "@2", "right": "e", "distance": 0.9, "size": 5},
        ],
        "clusters": ["a; b", "c; d", "e"],
        "cut_height": 0.5,
    }


def test_the_tree_is_drawn_with_a_join_at_each_merge() -> None:
    from nexus.figures.specs import cluster_tree

    figure = cluster_tree(_tree_result())
    assert figure is not None
    rows = figure.spec["data"]["values"]
    joins = [row for row in rows if row["kind"] == "join"]
    arms = [row for row in rows if row["kind"] == "arm"]
    leaves = [row for row in rows if row["kind"] == "leaf"]
    assert sorted(row["Distance"] for row in joins) == [0.2, 0.3, 0.8, 0.9]
    # Two arms a join, each reaching from where its child sits to the join's own distance.
    assert len(arms) == 2 * len(joins)
    assert {row["Compound"] for row in leaves} == {"a", "b", "c", "d", "e"}
    # A leaf starts at zero; a join's arm starts at the height of the node below it.
    assert sorted(row["Distance"] for row in arms) == [0.0] * 5 + [0.2, 0.3, 0.8]
    # The pairs sit side by side: a tree whose leaves are out of order crosses its own arms.
    positions = {row["Compound"]: row["y"] for row in leaves}
    assert abs(positions["a"] - positions["b"]) == 1
    assert abs(positions["c"] - positions["d"]) == 1


def test_the_cut_is_drawn_where_the_clusters_come_from() -> None:
    from nexus.figures.specs import cluster_tree

    figure = cluster_tree(_tree_result())
    assert figure is not None
    cut = [row for row in figure.spec["data"]["values"] if row["kind"] == "cut"]
    assert [row["Distance"] for row in cut] == [0.5]
    assert (
        "cut at 0.50" in figure.spec["title"]["subtitle"][-2] + figure.spec["title"]["subtitle"][-1]
    )

    without = _tree_result()
    without["cut_height"] = 0.0
    plain = cluster_tree(without)
    assert plain is not None
    assert not [row for row in plain.spec["data"]["values"] if row["kind"] == "cut"]


def test_a_compound_in_no_cluster_of_its_own_is_marked_as_alone() -> None:
    from nexus.figures.specs import cluster_tree

    figure = cluster_tree(_tree_result())
    assert figure is not None
    leaves = {
        row["Compound"]: row["Alone"]
        for row in figure.spec["data"]["values"]
        if row["kind"] == "leaf"
    }
    assert leaves == {"a": False, "b": False, "c": False, "d": False, "e": True}


def test_a_map_of_distances_gives_the_same_pixels_to_both_axes() -> None:
    from nexus.figures.specs import ordination, projection

    names = [f"s{n}" for n in range(6)]
    points = [[-4.0, 1.0], [4.0, -1.0], [0.0, 0.0], [2.0, 0.5], [-2.0, -0.5], [1.0, 0.2]]
    wide: dict[str, Any] = {
        "sample_ids": names,
        "coordinates": points,
        "groups": ["case"] * 3 + ["control"] * 3,
        "explained_variance_ratio": [0.4, 0.1],
    }
    for figure in (
        projection(wide),
        ordination(
            {
                "ordination": {
                    "method": "PCoA",
                    "coordinates": dict(zip(names, points, strict=True)),
                    "explained_fraction": [0.4, 0.1],
                }
            }
        ),
    ):
        assert figure is not None
        across, up = (figure.spec["encoding"][axis]["scale"]["domain"] for axis in ("x", "y"))
        units = (across[1] - across[0]) / (up[1] - up[0])
        pixels = figure.spec["width"] / figure.spec["height"]
        # Within a pixel of the panel's own height: the eye reads distance off this figure.
        assert abs(units - pixels) < 0.01


def test_the_survival_legend_is_drawn_at_the_line_s_own_strength() -> None:
    from nexus.figures.specs import survival_curves

    def curve(name: str, at: float) -> dict[str, Any]:
        return {
            "name": name,
            "samples": 10,
            "steps": [
                {"time": at, "survival": 0.6, "lower": 0.4, "upper": 0.8, "events": 1, "at_risk": 9}
            ],
        }

    figure = survival_curves({"curves": [curve("case", 1.0), curve("control", 2.0)]})
    assert figure is not None
    legend = figure.spec["encoding"]["color"]["legend"]
    # The band underneath is drawn faint; a legend that copied it would not match the lines.
    assert legend["symbolOpacity"] == 1
    assert legend["symbolType"] == "stroke"


def test_a_leaf_is_outlined_so_the_pale_grey_one_can_be_found() -> None:
    from nexus.figures.specs import cluster_tree

    figure = cluster_tree(_tree_result())
    assert figure is not None
    leaf = next(
        layer
        for layer in figure.spec["layer"]
        if layer.get("transform", [{}])[0].get("filter") == "datum.kind == 'leaf'"
    )
    assert leaf["mark"]["stroke"]
    assert leaf["mark"]["strokeWidth"] > 0


def test_nothing_is_drawn_without_a_tree() -> None:
    from nexus.figures.specs import cluster_tree

    assert cluster_tree({}) is None
    assert (
        cluster_tree({"merges": [{"left": "a", "right": "b", "distance": 0.2, "size": 2}]}) is None
    )


def test_the_leaves_are_named_until_there_are_too_many_to_name() -> None:
    from nexus.figures.specs import _TREE_LABELS, _TREE_LEAVES, cluster_tree

    def chain(leaves: int) -> dict[str, Any]:
        merges = [{"left": "c0", "right": "c1", "distance": 0.1, "size": 2}]
        for index in range(2, leaves):
            merges.append(
                {
                    "left": f"@{index - 2}",
                    "right": f"c{index}",
                    "distance": 0.1 + 0.01 * index,
                    "size": index + 1,
                }
            )
        return {"merges": merges, "clusters": [], "cut_height": 0.0}

    small = cluster_tree(chain(_TREE_LABELS))
    assert small is not None
    assert small.spec["layer"][0]["encoding"]["y"]["axis"]["labels"] is True
    large = cluster_tree(chain(_TREE_LABELS + 2))
    assert large is not None
    assert large.spec["layer"][0]["encoding"]["y"]["axis"]["labels"] is False
    assert "too many to name" in " ".join(large.spec["title"]["subtitle"])
    # Past the point where the arms are thinner than a pixel, nothing is drawn at all.
    assert cluster_tree(chain(_TREE_LEAVES + 2)) is None


def _positioned_result(fall: float) -> dict[str, Any]:
    """Objects placed across a 512 by 512 frame, dimming by ``fall`` towards the corners."""
    result = imaging_result()
    centre = 256.0
    half_diagonal = (512.0**2 + 512.0**2) ** 0.5 / 2
    objects = []
    for index, (row, column) in enumerate([(r, c) for r in (60, 256, 450) for c in (60, 256, 450)]):
        away = ((row - centre) ** 2 + (column - centre) ** 2) ** 0.5 / half_diagonal
        objects.append(
            {
                **result["objects"][0],
                "image": "i0.png",
                "label": index,
                "centroid_row": float(row),
                "centroid_column": float(column),
                "mean_intensity": 0.6 * (1.0 - fall * away),
            }
        )
    result["objects"] = objects
    result["object_count"] = len(objects)
    return result


def test_brightness_against_position_says_whether_the_field_was_even() -> None:
    from nexus.figures.specs import field_position

    uneven = field_position(_positioned_result(0.6))
    assert uneven is not None
    words = " ".join(uneven.spec["title"]["subtitle"])
    assert "No flat field was applied" in words
    assert "correlation -1.00" in words
    assert "-70.3% of the mean intensity" in words
    assert renders(uneven.spec) > 5000

    even = _positioned_result(0.0)
    even["flat_field"] = "flat.tif"
    flat = field_position(even)
    assert flat is not None
    flat_words = " ".join(flat.spec["title"]["subtitle"])
    assert "after division by the flat field flat.tif" in flat_words
    assert "+0.0% of the mean intensity" in flat_words


def test_nothing_is_drawn_against_position_without_the_frames() -> None:
    from nexus.figures.specs import field_position

    result = _positioned_result(0.6)
    result["images"] = []
    assert field_position(result) is None


def test_the_field_is_drawn_as_blocks_and_says_it_is_a_summary() -> None:
    from nexus.figures.specs import illumination_field

    assert illumination_field(imaging_result()) is None
    result = imaging_result()
    result["flat_field"] = "flat.tif"
    result["illumination_profile_channel"] = 1
    # A field bright in the middle, as an objective lights one.
    result["illumination_profile"] = [
        [
            1.4 - 0.9 * (((row - 3.5) ** 2 + (column - 3.5) ** 2) ** 0.5 / 4.95)
            for column in range(8)
        ]
        for row in range(8)
    ]

    figure = illumination_field(result)
    assert figure is not None
    words = " ".join(figure.spec["title"]["subtitle"])
    assert "averaged into 8 by 8 blocks" in words
    assert "for channel 1" in words
    assert "divided by the full field, not by these blocks" in words
    assert len(figure.spec["data"]["values"]) == 64
    assert figure.spec["encoding"]["color"]["scale"]["domain"][1] == 1.0
    assert renders(figure.spec) > 5000


def _ring(figure: object) -> list[dict[str, Any]]:
    assert figure is not None
    return list(figure.spec["data"]["values"])  # type: ignore[attr-defined]


def test_the_shares_ring_collects_the_small_slices_and_greys_the_unnamed_part() -> None:
    """Eight named taxa and a large unnamed remainder: seven slices, then one grey one."""
    result = {
        "composition": {
            "taxa": [f"T{index}" for index in range(9)],
            "depth": 1000,
            "samples_shown": 2,
            "samples": [
                {
                    "sample_id": "s1",
                    "group": "case",
                    # Nine named shares, then the rest of the reads.
                    "shares": [0.20, 0.10, 0.08, 0.06, 0.05, 0.04, 0.03, 0.02, 0.01, 0.41],
                },
                {
                    "sample_id": "s2",
                    "group": "control",
                    "shares": [0.18, 0.12, 0.08, 0.06, 0.05, 0.04, 0.03, 0.02, 0.01, 0.41],
                },
            ],
        }
    }
    figure = specs.taxon_shares(result)
    assert figure is not None
    values = _ring(figure)
    assert [item["Name"] for item in values[:7]] == [f"T{index}" for index in range(7)]
    assert values[-1]["Name"].startswith("Every other taxon")
    # Nothing is lost: the slices are the whole.
    assert sum(item["Share"] for item in values) == pytest.approx(1.0)
    # The unnamed part holds the two taxa that did not fit and the reads outside the block.
    assert values[-1]["Share"] == pytest.approx(0.41 + 0.02 + 0.01, abs=1e-9)
    # It is grey, because it is not a category to be compared with the named ones.
    assert figure.spec["encoding"]["color"]["scale"]["range"][-1] == specs.MUTED
    # Every slice above the labelling floor carries its share in writing.
    assert [item["Label"] for item in values if item["Share"] >= 0.04] == [
        f"{item['Share']:.0%}" for item in values if item["Share"] >= 0.04
    ]
    assert figure.spec["layer"][0]["mark"]["type"] == "arc"
    assert "not where the groups differ" in figure.note
    # The general warning rides on any ring that does not state its own.
    plain = specs.scaffold_shares(
        {
            "scaffolds": [
                {"scaffold": "c1ccccc1", "compound_count": 3, "members": []},
                {"scaffold": "C1CCCCC1", "compound_count": 1, "members": []},
            ]
        }
    )
    assert plain is not None
    assert "read less accurately than a length" in plain.note


def test_a_ring_needs_more_than_one_slice() -> None:
    """One category is not a composition, and nothing is drawn for it."""
    assert specs.journal_shares({"journals": [{"name": "Gut", "record_count": 12}]}) is None
    assert specs.journal_shares({"journals": []}) is None
    assert specs.scaffold_shares({"scaffolds": []}) is None


def test_the_scaffold_ring_counts_compounds_per_skeleton() -> None:
    """A set standing on two skeletons is narrower than its compound count suggests."""
    figure = specs.scaffold_shares(
        {
            "scaffolds": [
                {"scaffold": "c1ccccc1", "compound_count": 60, "members": []},
                {"scaffold": "c1ccncc1", "compound_count": 40, "members": []},
            ]
        }
    )
    assert figure is not None
    values = _ring(figure)
    assert [item["Share"] for item in values] == [0.6, 0.4]
    assert values[0]["Measured"] == 60


def test_the_rings_are_offered_with_the_results_that_hold_them() -> None:
    """A figure is offered where the numbers exist, and the ring sits after the comparison."""
    keys = [
        figure.key
        for figure in figures_for(
            "literature_profile",
            {
                "journals": [
                    {"name": "Gut", "record_count": 12},
                    {"name": "PLOS ONE", "record_count": 8},
                ],
                "records_per_year": [],
            },
        )
    ]
    assert "journal_shares" in keys


def _block_result() -> dict[str, Any]:
    features = [f"GENE{index}" for index in range(10)]
    samples = [f"S{index:02d}" for index in range(12)]
    groups = ["case"] * 6 + ["control"] * 6
    values = [[float(row + column) / 10 for column in range(12)] for row in range(10)]
    return {
        "expression_block": {
            "features": features,
            "sample_ids": samples,
            "groups": groups,
            "values": values,
            "scale": "standardised log2 expression.",
            "source": "every sample",
        },
        "differential": {
            "features": [
                {"feature_id": name, "q_value": 1e-4 * (index + 1)}
                for index, name in enumerate(reversed(features))
            ]
        },
    }


def test_the_distributions_drawn_are_the_strongest_features_with_every_sample() -> None:
    """Eight features, both groups, one point per sample, and the q-value order kept."""
    figure = specs.feature_distributions(_block_result())
    assert figure is not None
    drawn = list(figure.spec["data"]["values"])
    chosen = list(dict.fromkeys(point["Feature"] for point in drawn))
    # The differential rows are in q-value order, reversed against the block's own order.
    assert chosen == [f"GENE{index}" for index in range(9, 1, -1)]
    assert len(drawn) == 8 * 12
    assert {point["Class"] for point in drawn} == {"case", "control"}
    # The spread of the points is fixed, not random, so the picture is the same twice.
    again = specs.feature_distributions(_block_result())
    assert again is not None
    assert again.spec["data"]["values"] == drawn
    # An outlier is not drawn by the box as well as by the strip.
    box = figure.spec["spec"]["layer"][0]["mark"]
    assert box["type"] == "boxplot"
    assert box["outliers"] is False
    assert "chosen because they differ" in figure.note


def test_nothing_is_drawn_from_a_block_of_one_group_or_too_few_samples() -> None:
    """A box of three values says nothing, and one group has nothing to compare."""
    result = _block_result()
    result["expression_block"]["groups"] = ["case"] * 12
    assert specs.feature_distributions(result) is None
    small = _block_result()
    small["expression_block"]["sample_ids"] = small["expression_block"]["sample_ids"][:4]
    small["expression_block"]["groups"] = ["case", "case", "control", "control"]
    small["expression_block"]["values"] = [row[:4] for row in small["expression_block"]["values"]]
    assert specs.feature_distributions(small) is None


def test_the_volcano_writes_each_name_away_from_the_edge_it_is_nearest() -> None:
    """Alignment is a mark property: inside the encoding Vega-Lite drops it without a word."""
    figure = volcano(differential(), ["GENE1", "GENE2"])
    assert figure is not None
    text = next(layer for layer in figure.spec["layer"] if layer["mark"]["type"] == "text")
    assert "align" not in text["encoding"]
    assert text["mark"]["align"] == {"expr": "datum['log2 fold change'] > 0 ? 'right' : 'left'"}
    compiled = vlc.vegalite_to_vega(json.dumps(figure.spec))
    drawn = next(mark for mark in compiled["marks"] if mark.get("type") == "text")
    assert drawn["encode"]["update"]["align"] == {
        "signal": "datum['log2 fold change'] > 0 ? 'right' : 'left'"
    }


def test_a_group_keeps_its_colour_between_figures_of_one_report() -> None:
    """Without a named domain the colours go out in whatever order the rows arrived in."""
    from nexus.figures.specs import diversity, ordination

    places = {f"s{n}": [float(n), float(-n)] for n in range(6)}
    rows = [
        {"sample_id": name, "group": "control" if index % 2 else "case", "shannon": 2.0 + index}
        for index, name in enumerate(places)
    ]
    spread = ordination(
        {"ordination": {"method": "PCoA", "coordinates": places}, "diversity": rows}
    )
    spots = diversity({"diversity": rows})
    assert spread is not None
    assert spots is not None
    for figure in (spread, spots):
        assert figure.spec["encoding"]["color"]["scale"]["domain"] == ["case", "control"]


def test_the_metric_is_named_the_way_a_person_writes_it() -> None:
    from nexus.figures.specs import diversity

    rows = [
        {"sample_id": f"s{n}", "group": "case" if n % 2 else "control", "observed_taxa": 90 + n}
        for n in range(6)
    ]
    figure = diversity({"diversity": rows}, metric="observed_taxa")
    assert figure is not None
    # "Observed_taxa diversity by group" was the result field's own name, underscore and all.
    assert figure.spec["title"]["text"] == "Observed taxa diversity by group"
    assert figure.spec["encoding"]["y"]["title"] == "Observed taxa index"
    assert figure.spec["encoding"]["y"]["scale"]["padding"]


def test_a_figure_with_a_diagonal_is_drawn_square() -> None:
    """A line of perfect agreement is only at 45 degrees when the panel is."""
    for figure in (roc_curve(metrics(), "a model"), calibration(metrics(), "a model")):
        assert figure is not None
        assert figure.spec["width"] == figure.spec["height"]


def test_the_false_discovery_line_runs_the_width_of_the_panel() -> None:
    figure = volcano(differential(count=60), ["GENE1"])
    assert figure is not None
    line = next(layer for layer in figure.spec["layer"] if layer["mark"]["type"] == "rule")
    assert line["encoding"]["x"] == {"value": 0}
    assert line["encoding"]["x2"] == {"value": "width"}


def test_two_names_at_the_same_height_are_written_one_above_and_one_below() -> None:
    figure = volcano(differential(count=60), ["GENE1", "GENE2", "GENE3"])
    assert figure is not None
    placed = {
        point["Label"]: point["Under"] for point in figure.spec["data"]["values"] if point["Label"]
    }
    assert len(placed) > 1
    assert set(placed.values()) == {False, True}
    text = next(layer for layer in figure.spec["layer"] if layer["mark"]["type"] == "text")
    assert text["mark"]["dy"] == {"expr": "datum.Under ? 14 : -9"}


def test_the_study_grid_keeps_a_column_for_a_run_that_agreed_with_nobody() -> None:
    """The gaps are the finding: a run naming nothing in common still gets its column."""
    shared = [
        {
            "label": "CYP1B1",
            "kind": "gene",
            "named_by": [
                {"run_id": "aaaaaaaa-0000", "run_kind": "biomarker_discovery", "role": "differs"},
                {"run_id": "bbbbbbbb-0000", "run_kind": "literature_profile", "role": "rising"},
            ],
        },
        {
            "label": "AKR1B10",
            "kind": "gene",
            "named_by": [
                {"run_id": "aaaaaaaa-0000", "run_kind": "biomarker_discovery", "role": "differs"}
            ],
        },
    ]
    figure = specs.shared_findings(
        shared,
        runs=[
            {"run_id": "aaaaaaaa-0000", "run_kind": "biomarker_discovery"},
            {"run_id": "bbbbbbbb-0000", "run_kind": "literature_profile"},
            {"run_id": "cccccccc-0000", "run_kind": "compound_profile"},
        ],
    )
    assert figure is not None
    columns = figure.spec["encoding"]["x"]["sort"]
    assert columns == [
        "biomarker_discovery aaaaaaaa",
        "literature_profile bbbbbbbb",
        "compound_profile cccccccc",
    ], "the third run named nothing in common and still has a column"
    # The most corroborated row comes first, and the thinner one still appears.
    assert figure.spec["encoding"]["y"]["sort"] == ["CYP1B1", "AKR1B10"]
    cells = figure.spec["data"]["values"]
    assert len(cells) == 3, "a cell is drawn only where a run named the thing"
    assert {cell["Run"] for cell in cells if cell["Named"] == "AKR1B10"} == {
        "biomarker_discovery aaaaaaaa"
    }
    # Nothing in the figure claims the runs' numbers were compared.
    assert "numbers are never compared" in figure.spec["description"]


def test_the_study_grid_is_nothing_when_no_finding_is_shared() -> None:
    assert specs.shared_findings([]) is None
    assert specs.shared_findings([{"label": "", "kind": "gene", "named_by": []}]) is None


def test_the_sampling_fraction_figure_spreads_each_group_over_its_own_band() -> None:
    result = {
        "sampling_fraction_by_sample": {f"s{index:02d}": 0.1 * index for index in range(8)},
        "sampling_fraction_spread": 0.7,
        "diversity": [
            {"sample_id": f"s{index:02d}", "group": "case" if index < 4 else "control"}
            for index in range(8)
        ],
    }
    figure = specs.sampling_fraction(result)
    assert figure is not None
    places: dict[str, list[str]] = {row["Group"]: [] for row in figure.spec["data"]["values"]}
    for row in figure.spec["data"]["values"]:
        places[row["Group"]].append(row["Place"])
    # Both groups use the same offsets, so neither sits off to one side of its own column.
    assert places["case"] == places["control"]
    # The line at zero spans the chart rather than one group's column.
    rule = next(layer for layer in figure.spec["layer"] if layer["mark"]["type"] == "rule")
    assert rule["encoding"]["x2"] == {"value": "width"}


def test_the_sampling_fraction_figure_needs_more_than_a_handful() -> None:
    assert specs.sampling_fraction({"sampling_fraction_by_sample": {"a": 0.1, "b": 0.2}}) is None
    assert specs.sampling_fraction({}) is None


def test_diversity_spreads_each_group_over_its_own_band() -> None:
    result = {
        "diversity": [
            {
                "sample_id": f"s{index:02d}",
                "group": "case" if index < 5 else "control",
                "shannon": 3.0 + 0.01 * index,
            }
            for index in range(10)
        ]
    }
    figure = specs.diversity(result)
    assert figure is not None
    by_group: dict[str, list[str]] = {}
    for row in figure.spec["data"]["values"]:
        by_group.setdefault(row["Group"], []).append(row["Place"])
    assert by_group["case"] == by_group["control"]


def _spread_result(count: int = 12, *, held: bool = False) -> dict[str, Any]:
    return {
        "dispersion": {
            "test": "PERMDISP on distances to each group's centre, over the real axes",
            "pseudo_f": 1.2,
            "p_value": 0.31,
            "permutations": 199,
            "group_spread": {"case": 0.26, "control": 0.25},
            "adjusted_for": ["batch"] if held else [],
            "cell_centres": held,
            "samples": [
                {
                    "sample_id": f"s{index}",
                    "group": "case" if index % 2 else "control",
                    "distance": 0.2 + index / 100,
                    "level": ("first" if index % 3 else "second") if held else None,
                }
                for index in range(count)
            ],
        }
    }


def test_the_spread_figure_draws_every_sample_and_marks_each_group_mean() -> None:
    figure = specs.group_spread(_spread_result())
    assert figure is not None
    assert len(figure.spec["data"]["values"]) == 12
    marks = [layer["mark"]["type"] for layer in figure.spec["layer"]]
    assert marks == ["point", "tick"]
    assert figure.spec["layer"][1]["encoding"]["y"]["aggregate"] == "mean"
    # Nothing is held still, so the colour would only repeat the x axis.
    assert figure.spec["encoding"]["color"]["field"] == "Group"
    assert figure.spec["encoding"]["color"]["legend"] is None
    assert renders(figure.spec) > 5000


def test_the_spread_figure_colours_by_the_covariate_that_was_held_still() -> None:
    figure = specs.group_spread(_spread_result(held=True))
    assert figure is not None
    assert figure.spec["encoding"]["color"]["field"] == "Level"
    assert figure.spec["encoding"]["color"]["title"] == "batch"
    assert "its own group and covariate level" in figure.spec["title"]["subtitle"][0]
    assert "drawn within the covariate" in figure.note
    assert renders(figure.spec) > 5000


def test_a_handful_of_samples_is_not_drawn_as_a_spread() -> None:
    assert specs.group_spread(_spread_result(5)) is None
    assert specs.group_spread({}) is None


def _screen_result(count: int = 20, flagged: int = 3) -> dict[str, Any]:
    return {
        "contamination_screen": [
            {
                "taxon_id": f"OTU{index:03d}",
                "sample_share": 0.001 * (index + 1),
                # The flagged ones hold a larger share of a blank; the rest are in none at all,
                # which is the zero the figure has to place on a logarithmic axis.
                "blank_share": 0.2 if index < flagged else 0.0,
                "share_ratio": 20.0 if index < flagged else 0.001,
                "prevalence_score": 0.001 if index < flagged else 1.0,
                "suspect": index < flagged,
            }
            for index in range(count)
        ]
    }


def test_the_contamination_figure_draws_every_taxon_and_floors_the_absent_ones() -> None:
    figure = specs.contamination_screen(_screen_result())
    assert figure is not None
    values = figure.spec["data"]["values"]
    assert len(values) == 20
    assert sum(1 for value in values if value["Called"] == "Suspected") == 3
    absent = [value for value in values if value["Taxon"] == "OTU019"]
    assert absent[0]["In blanks"] == 1e-6, "a zero cannot be drawn on a log axis"
    assert "3 of them flagged" in figure.spec["title"]["subtitle"][0]
    assert "floor of 1e-06" in figure.note
    # One line a decade: a log axis draws a gridline at every minor tick otherwise.
    assert figure.spec["encoding"]["x"]["axis"]["values"][0] == pytest.approx(1e-6)
    equal = figure.spec["layer"][0]["data"]["values"]
    assert equal[0]["In samples"] == equal[0]["In blanks"]


def test_the_contamination_figure_is_not_drawn_without_a_screen() -> None:
    assert specs.contamination_screen({}) is None
    assert specs.contamination_screen(_screen_result(count=4)) is None
