"""Community measures against their definitions, scipy, and planted effects."""

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from numpy.typing import NDArray
from pydantic import ValidationError
from scipy import stats
from scipy.spatial.distance import braycurtis, pdist, squareform

from nexus.core.errors import InvalidInputError
from nexus.datasets.synthetic_microbiome import (
    METADATA_NAME,
    TABLE_NAME,
    SyntheticMicrobiome,
    SyntheticMicrobiomeConfig,
    generate_microbiome,
)
from nexus.engines.base import EngineInputs
from nexus.engines.microbiome.analysis import (
    _dummies,
    _preceding,
    _two_back,
    bias_corrected_one_way,
    bray_curtis,
    carry_over_confounding,
    centred_log_ratio,
    composition,
    crossover,
    dispersion,
    evenness,
    monte_carlo_clr,
    monte_carlo_one_way,
    monte_carlo_pairwise,
    observed,
    one_way,
    paired,
    pairwise,
    partial_permanova,
    permanova,
    proportions,
    rarefy,
    repeated_measures,
    sampling_fractions,
    shannon,
    simpson,
    stratum_imbalance,
    welch,
)
from nexus.engines.microbiome.contaminants import is_reported_contaminant
from nexus.engines.microbiome.engine import MicrobiomeEngine
from nexus.engines.microbiome.schemas import MicrobiomeConfig, MicrobiomeResult
from nexus.engines.ordination import principal_coordinates
from nexus.figures.specs import figures_for

pytestmark = pytest.mark.scientific


def frame(rows: list[list[int]]) -> pd.DataFrame:
    return pd.DataFrame(
        rows,
        index=[f"S{index}" for index in range(len(rows))],
        columns=[f"T{index}" for index in range(len(rows[0]))],
    )


def test_diversity_of_hand_computed_communities() -> None:
    """Four equal taxa: Shannon is ln 4, Gini-Simpson is 0.75, evenness is 1."""
    counts = frame([[25, 25, 25, 25], [97, 1, 1, 1], [100, 0, 0, 0]]).to_numpy(dtype=float)
    np.testing.assert_allclose(observed(counts), [4, 4, 1])
    np.testing.assert_allclose(shannon(counts)[0], np.log(4))
    np.testing.assert_allclose(simpson(counts)[0], 0.75)
    np.testing.assert_allclose(evenness(counts)[0], 1)
    # One dominant taxon: almost no diversity, and evenness is undefined at richness one.
    assert shannon(counts)[1] < 0.25
    assert evenness(counts)[2] == 0
    expected = -sum(share * np.log(share) for share in (0.97, 0.01, 0.01, 0.01))
    np.testing.assert_allclose(shannon(counts)[1], expected)


def test_bray_curtis_matches_its_definition() -> None:
    """Checked against the formula written out by hand, not against the same library call."""
    counts = frame([[10, 0, 5, 1], [2, 8, 0, 0], [0, 0, 30, 30], [5, 5, 5, 5]])
    shares = proportions(counts).to_numpy()
    expected = np.zeros((len(shares), len(shares)))
    for first in range(len(shares)):
        for second in range(len(shares)):
            difference = float(np.abs(shares[first] - shares[second]).sum())
            total = float(shares[first].sum() + shares[second].sum())
            expected[first, second] = difference / total
    np.testing.assert_allclose(bray_curtis(counts), expected, atol=1e-12)
    # And it agrees with scipy, which computes the same coefficient a different way.
    reference = squareform(pdist(shares, metric=braycurtis))
    np.testing.assert_allclose(bray_curtis(counts), reference, atol=1e-12)


def test_a_sample_with_no_reads_gives_a_finite_dissimilarity() -> None:
    """An empty sample shares nothing with a full one, and nothing with another empty one."""
    counts = frame([[0, 0, 0], [1, 2, 3], [0, 0, 0]])
    distances = bray_curtis(counts)
    assert np.isfinite(distances).all()
    assert distances[0, 1] == 1.0
    # Two empty samples divide zero by zero, which is reported as no dissimilarity.
    assert distances[0, 2] == 0.0


def test_bray_curtis_ignores_how_deeply_a_sample_was_read() -> None:
    """The same community sequenced twice as deeply must look identical, not different."""
    counts = frame([[10, 20, 30], [20, 40, 60], [30, 10, 5]])
    distances = bray_curtis(counts)
    assert distances[0, 1] == pytest.approx(0, abs=1e-12)
    assert distances[0, 2] > 0.3


def test_principal_coordinates_reproduce_euclidean_distances() -> None:
    """On a Euclidean distance matrix the ordination is exact, which pins the algebra down."""
    points = np.random.default_rng(0).normal(size=(12, 3))
    distances = squareform(pdist(points))
    coordinates, explained, negative = principal_coordinates(distances, axes=3)
    np.testing.assert_allclose(squareform(pdist(coordinates)), distances, atol=1e-8)
    assert negative == pytest.approx(0, abs=1e-8)
    assert sum(explained) == pytest.approx(1)


def test_the_ordination_reports_the_distortion_of_a_non_euclidean_distance() -> None:
    counts = generate_microbiome(SyntheticMicrobiomeConfig(samples=20, taxa=40)).counts
    _, _, negative = principal_coordinates(bray_curtis(counts), axes=3)
    assert 0 < negative < 0.5, "Bray-Curtis is not Euclidean, so some eigenvalues are negative"


def test_permanova_detects_a_planted_difference_and_matches_its_definition() -> None:
    data = generate_microbiome(SyntheticMicrobiomeConfig(samples=40, taxa=60, affected_taxa=20))
    distances = bray_curtis(data.counts)
    groups: np.ndarray = (data.metadata["condition"] == "case").to_numpy(dtype=np.int64)
    pseudo_f, p_value, r_squared = permanova(distances, groups, permutations=499, seed=0)
    assert p_value < 0.05
    assert 0 < r_squared < 1
    # R squared is the share of the total sum of squares that lies between the groups.
    squared = distances**2
    total = squared.sum() / (2 * len(squared))
    within = sum(
        squared[np.ix_(groups == level, groups == level)].sum() / (2 * int((groups == level).sum()))
        for level in (0, 1)
    )
    assert r_squared == pytest.approx((total - within) / total)
    assert pseudo_f == pytest.approx((total - within) / 1 / (within / (len(squared) - 2)), rel=1e-9)


def test_permanova_finds_nothing_when_the_groups_are_arbitrary() -> None:
    """Labels shuffled by hand: the p-value must behave, not favour the first group."""
    data = generate_microbiome(SyntheticMicrobiomeConfig(samples=30, taxa=50, affected_taxa=0))
    distances = bray_curtis(data.counts)
    generator = np.random.default_rng(1)
    p_values = [
        permanova(
            distances,
            generator.permutation(np.arange(30) % 2).astype(np.int64),
            permutations=99,
            seed=2,
        )[1]
        for _ in range(60)
    ]
    # Under the null the p-value is uniform, so about 5% of these should fall below 0.05.
    assert np.mean(np.asarray(p_values) < 0.05) <= 0.15
    assert np.mean(p_values) == pytest.approx(0.5, abs=0.15)


def test_rarefaction_equalises_depth_without_inventing_reads() -> None:
    counts = frame([[100, 200, 700], [10, 20, 70], [0, 0, 5]])
    rarefied = rarefy(counts, depth=50, seed=0)
    totals = rarefied.sum(axis=1).tolist()
    assert totals == [50, 50, 5], "a sample with fewer reads than the depth is left alone"
    assert (rarefied <= counts).to_numpy().all(), "rarefaction only removes reads"


def test_rarefaction_removes_the_advantage_of_a_deeper_sample() -> None:
    """The same community read ten times more deeply shows more taxa until it is rarefied."""
    generator = np.random.default_rng(3)
    shares = generator.dirichlet(np.full(200, 0.1))
    counts = frame(
        [
            generator.multinomial(1000, shares).tolist(),
            generator.multinomial(10000, shares).tolist(),
        ]
    )
    before = observed(counts.to_numpy(dtype=float))
    after = observed(rarefy(counts, depth=1000, seed=0).to_numpy(dtype=float))
    assert before[1] > before[0]
    assert abs(after[1] - after[0]) < 0.25 * before[0]


def test_the_log_ratio_transform_is_unaffected_by_the_total() -> None:
    """A sample sequenced twice as deeply has the same composition, so the same CLR."""
    counts = frame([[10, 20, 30, 40], [20, 40, 60, 80]])
    clr = centred_log_ratio(counts)
    np.testing.assert_allclose(clr.iloc[0], clr.iloc[1], atol=1e-12)
    # Each row of a CLR table sums to zero, by construction.
    np.testing.assert_allclose(clr.to_numpy().sum(axis=1), 0, atol=1e-12)


def run(data: SyntheticMicrobiome, directory: Path, **changes: object) -> MicrobiomeResult:
    data.write(directory)
    inputs = EngineInputs(
        data.manifest,
        {TABLE_NAME: directory / TABLE_NAME, METADATA_NAME: directory / METADATA_NAME},
    )
    settings: dict[str, object] = {
        "group_column": "condition",
        "first_group": "case",
        "second_group": "control",
    }
    result = (
        MicrobiomeEngine().run(MicrobiomeConfig.model_validate(settings | changes), inputs).result
    )
    assert isinstance(result, MicrobiomeResult)
    return result


def test_the_engine_recovers_the_affected_taxa(tmp_path: Path) -> None:
    data = generate_microbiome(SyntheticMicrobiomeConfig(samples=80, taxa=150))
    result = run(data, tmp_path, permutations=199)
    significant = {item.taxon_id for item in result.differences if item.q_value < 0.05}
    assert significant == set(data.true_effects)
    # The direction of every recovered taxon must match the truth.
    for item in result.differences:
        if item.taxon_id in data.true_effects:
            assert np.sign(item.difference) == np.sign(data.true_effects[item.taxon_id])
    assert result.separation.p_value < 0.05


def test_nothing_is_significant_when_no_taxon_differs(tmp_path: Path) -> None:
    data = generate_microbiome(SyntheticMicrobiomeConfig(samples=60, taxa=150, affected_taxa=0))
    result = run(data, tmp_path, permutations=199)
    significant = [item for item in result.differences if item.q_value < 0.05]
    assert significant == []
    assert result.separation.p_value > 0.05


def test_shallow_samples_are_left_out_and_said_to_be(tmp_path: Path) -> None:
    data = generate_microbiome(SyntheticMicrobiomeConfig(samples=40, taxa=60))
    counts = data.counts.copy()
    counts.iloc[:4] = (counts.iloc[:4] / 100).astype(int)
    shallow = SyntheticMicrobiome(data.manifest, counts, data.metadata, data.true_effects)
    result = run(shallow, tmp_path, permutations=199, minimum_depth=1000)
    assert result.sample_count == 36
    assert result.excluded_samples == 4
    assert any("read less deeply" in warning for warning in result.warnings)


def test_a_group_with_too_few_samples_is_refused(tmp_path: Path) -> None:
    data = generate_microbiome(SyntheticMicrobiomeConfig(samples=20, taxa=40))
    with pytest.raises(InvalidInputError, match="at least 3"):
        run(data, tmp_path, second_group="absent")


def test_the_report_states_the_compositional_limitation(tmp_path: Path) -> None:
    data = generate_microbiome(SyntheticMicrobiomeConfig(samples=20, taxa=40))
    result = run(data, tmp_path, permutations=199)
    provenance = {
        "run_id": "11111111-1111-4111-8111-111111111111",
        "dataset": {"version": 1, "files": [{"name": TABLE_NAME, "sha256": "a" * 64}]},
        "code": {"version": "0.1.0", "git_commit": None, "uncommitted_changes": False},
        "environment": {"python": "3.13.0", "platform": "linux", "packages": {"numpy": "2.5.5"}},
        "config": {"group_column": "condition"},
    }
    report = MicrobiomeEngine().render_report(result.model_dump(), data.manifest, provenance)
    assert "Counts are compositional" in report
    assert "PERMANOVA" in report
    assert "Rarefaction depth" in report


def repeated(seed: int, **changes: object) -> SyntheticMicrobiome:
    """A cohort read four times per subject, with no planted group effect."""
    settings: dict[str, object] = {
        "cohort_seed": seed,
        "samples": 48,
        "taxa": 120,
        "affected_taxa": 0,
        "samples_per_subject": 4,
        "concentration": 0.1,
    }
    return generate_microbiome(SyntheticMicrobiomeConfig.model_validate(settings | changes))


@pytest.mark.parametrize("seed", [1, 2, 3, 4])
def test_permuting_samples_freely_finds_a_difference_that_is_not_there(seed: int) -> None:
    """Four samples per subject, no group effect: the free permutation is not valid here."""
    data = repeated(seed)
    metadata = data.metadata.reindex(data.counts.index)
    groups = np.asarray((metadata["condition"] == "case").to_numpy(dtype=int), dtype=np.int64)
    blocks = np.asarray(pd.factorize(metadata["subject_id"].to_numpy())[0], dtype=np.int64)
    distances = bray_curtis(data.counts)
    assert permanova(distances, groups, 199, 0)[1] < 0.05
    assert permanova(distances, groups, 199, 0, blocks)[1] > 0.05


def test_a_subject_column_makes_the_engine_count_each_subject_once(tmp_path: Path) -> None:
    data = repeated(5)
    result = run(data, tmp_path, permutations=199, subject_column="subject_id")
    assert result.sample_count == 48
    assert result.subject_count == 12
    assert result.analysis_unit == "subject"
    assert {item.unit for item in result.diversity_comparisons} == {"subject"}
    assert len(result.diversity) == 48
    assert any("counts once" in warning for warning in result.warnings)
    assert result.separation.p_value > 0.05
    assert [item for item in result.differences if item.q_value < 0.05] == []
    plain = run(data, tmp_path, permutations=199)
    assert plain.analysis_unit == "sample"
    assert plain.subject_count == 48
    # The same data, tested as if every sample were a separate subject.
    assert plain.separation.p_value < 0.05


def test_a_planted_effect_survives_counting_each_subject_once(tmp_path: Path) -> None:
    data = repeated(6, affected_taxa=8, log2_fold_change=3.0)
    result = run(data, tmp_path, permutations=199, subject_column="subject_id")
    significant = {item.taxon_id for item in result.differences if item.q_value < 0.05}
    assert significant
    assert significant <= set(data.true_effects)


def test_a_subject_in_both_groups_is_refused(tmp_path: Path) -> None:
    data = repeated(7)
    metadata = data.metadata.copy()
    metadata["subject_id"] = [f"P{index % 6:02d}" for index in range(len(metadata))]
    crossing = SyntheticMicrobiome(data.manifest, data.counts, metadata, data.true_effects)
    with pytest.raises(InvalidInputError, match="more than one group"):
        run(crossing, tmp_path, permutations=99, subject_column="subject_id")


def test_too_few_subjects_is_refused_even_with_enough_samples(tmp_path: Path) -> None:
    data = repeated(8, samples=16, samples_per_subject=4)
    with pytest.raises(InvalidInputError, match="subjects"):
        run(data, tmp_path, permutations=99, subject_column="subject_id")


def test_a_missing_subject_column_is_refused(tmp_path: Path) -> None:
    data = repeated(9)
    with pytest.raises(InvalidInputError, match="no column 'nobody'"):
        run(data, tmp_path, permutations=99, subject_column="nobody")


def test_a_group_read_half_as_deeply_does_not_differ_for_that_reason(tmp_path: Path) -> None:
    """The fault real data exposed: rare taxa seen only in the deeper group looked different."""
    data = generate_microbiome(
        SyntheticMicrobiomeConfig(samples=60, taxa=600, affected_taxa=0, concentration=0.2)
    )
    case = (data.metadata["condition"] == "case").to_numpy()
    generator = np.random.default_rng(5)
    counts = data.counts.copy()
    counts.loc[case] = generator.binomial(counts.loc[case], 0.4)
    data = replace(data, counts=counts)

    fair = run(data, tmp_path / "fair")
    unfair = run(data, tmp_path / "unfair", equal_depth=False)

    assert not [item for item in fair.differences if item.q_value < 0.05]
    assert [item for item in unfair.differences if item.q_value < 0.05]
    assert any("different depths" in warning for warning in fair.warnings)
    assert any("Leave equal_depth unset" in warning for warning in unfair.warnings)


@pytest.mark.parametrize(
    ("taxon", "expected"),
    [
        ("Ralstonia", True),
        ("Bacillus (Bacillaceae)", True),
        ("Escherichia-Shigella", True),
        # Split from Propionibacterium after the list was published.
        ("Cutibacterium", True),
        ("Helicobacter", False),
        ("unclassified Sphingomonadaceae", False),
        ("OTU00012", False),
    ],
)
def test_genera_seen_in_blank_controls_are_known(taxon: str, expected: bool) -> None:
    assert is_reported_contaminant(taxon) is expected


def test_a_difference_in_a_reported_contaminant_is_marked_and_warned_about(tmp_path: Path) -> None:
    data = generate_microbiome(SyntheticMicrobiomeConfig(samples=80, taxa=150))
    affected = next(iter(data.true_effects))
    data = replace(data, counts=data.counts.rename(columns={affected: "Ralstonia"}))

    result = run(data, tmp_path, permutations=99)

    assert {item.taxon_id for item in result.differences if item.reported_contaminant} == {
        "Ralstonia"
    }
    assert any("blank controls" in warning for warning in result.warnings)
    provenance = {
        "run_id": "11111111-1111-4111-8111-111111111111",
        "dataset": {"version": 1, "files": [{"name": TABLE_NAME, "sha256": "a" * 64}]},
        "code": {"version": "0.1.0", "git_commit": None, "uncommitted_changes": False},
        "environment": {"python": "3.13.0", "platform": "linux", "packages": {"numpy": "2.5.5"}},
        "config": {"group_column": "condition"},
    }
    report = MicrobiomeEngine().render_report(result.model_dump(), data.manifest, provenance)
    assert "| yes |" in report


def three_labelled(data: SyntheticMicrobiome, *, split_controls: bool) -> SyntheticMicrobiome:
    """Three groups. With `split_controls` one really differs, otherwise the labels are random."""
    metadata = data.metadata.copy()
    if split_controls:
        controls = [str(name) for name, row in metadata.iterrows() if row["condition"] == "control"]
        halves = {
            name: "control_a" if index % 2 == 0 else "control_b"
            for index, name in enumerate(controls)
        }
        metadata["condition"] = [
            halves.get(str(name), str(row["condition"])) for name, row in metadata.iterrows()
        ]
    else:
        labels = ["one", "two", "three"]
        metadata["condition"] = [labels[index % 3] for index in range(len(metadata))]
    return SyntheticMicrobiome(data.manifest, data.counts, metadata, data.true_effects)


def test_one_way_matches_scipy_and_controls_the_false_discovery_rate() -> None:
    generator = np.random.default_rng(3)
    frames = [
        pd.DataFrame(generator.normal(shift, 1.0, (10, 6)), columns=[f"T{i}" for i in range(6)])
        for shift in (0.0, 0.0, 2.0)
    ]
    table = one_way(frames)
    for taxon in table.index:
        expected = stats.f_oneway(*[frame[taxon].to_numpy(dtype=float) for frame in frames])
        assert table.loc[taxon, "statistic"] == pytest.approx(expected.statistic)
        assert table.loc[taxon, "p_value"] == pytest.approx(expected.pvalue)
    assert (table["q_value"] >= table["p_value"]).all()
    assert (table["explained_fraction"].between(0, 1)).all()


def test_one_way_refuses_fewer_than_three_groups() -> None:
    frame = pd.DataFrame({"T0": [1.0, 2.0, 3.0]})
    with pytest.raises(ValueError, match="at least three"):
        one_way([frame, frame])


def test_three_groups_find_the_arm_that_differs(tmp_path: Path) -> None:
    data = generate_microbiome(SyntheticMicrobiomeConfig(samples=90, taxa=150, cohort_seed=11))
    result = run(
        three_labelled(data, split_controls=True),
        tmp_path,
        permutations=199,
        first_group="control_a",
        second_group="control_b",
        additional_groups=["case"],
    )
    assert result.groups == ["control_a", "control_b", "case"]
    significant = {item.taxon_id for item in result.differences if item.q_value < 0.05}
    # All the planted taxa, plus two that the CLR pushes down as the others rise.
    assert set(data.true_effects) <= significant
    assert len(significant - set(data.true_effects)) <= 3
    assert result.separation.p_value < 0.05
    for item in result.differences:
        assert set(item.group_means) == {"control_a", "control_b", "case"}
        assert item.statistic is not None
        assert item.explained_fraction is not None
    # The two halves of the control arm are the ones that do not differ.
    affected = next(item for item in result.differences if item.taxon_id in data.true_effects)
    assert abs(affected.difference) < abs(
        affected.group_means["case"] - affected.group_means["control_a"]
    )
    assert {comparison.test for comparison in result.diversity_comparisons} == {
        "one-way analysis of variance over 3 groups"
    }


def test_three_arbitrary_groups_find_nothing(tmp_path: Path) -> None:
    data = generate_microbiome(
        SyntheticMicrobiomeConfig(samples=90, taxa=150, affected_taxa=0, cohort_seed=12)
    )
    result = run(
        three_labelled(data, split_controls=False),
        tmp_path,
        permutations=199,
        first_group="one",
        second_group="two",
        additional_groups=["three"],
    )
    assert [item for item in result.differences if item.q_value < 0.05] == []
    assert result.separation.p_value > 0.05


def test_two_groups_still_use_the_pairwise_test(tmp_path: Path) -> None:
    data = generate_microbiome(SyntheticMicrobiomeConfig(samples=40, taxa=60, cohort_seed=13))
    result = run(data, tmp_path, permutations=199)
    assert result.groups == ["case", "control"]
    assert {comparison.test for comparison in result.diversity_comparisons} == {"Welch t-test"}
    assert all(item.statistic is None for item in result.differences)
    assert all(set(item.group_means) == {"case", "control"} for item in result.differences)


def test_a_group_may_not_be_named_twice() -> None:
    with pytest.raises(ValueError, match="only once"):
        MicrobiomeConfig(
            group_column="condition",
            first_group="case",
            second_group="control",
            additional_groups=["case"],
        )


def test_the_depth_warning_names_the_deepest_and_shallowest_of_three_groups(
    tmp_path: Path,
) -> None:
    """A third arm must not hide an uneven depth between the other two."""
    data = generate_microbiome(
        SyntheticMicrobiomeConfig(samples=90, taxa=200, affected_taxa=0, cohort_seed=21)
    )
    relabelled = three_labelled(data, split_controls=True)
    counts = relabelled.counts.copy()
    shallow = (relabelled.metadata["condition"] == "control_b").to_numpy()
    counts.loc[shallow] = np.random.default_rng(7).binomial(counts.loc[shallow], 0.3)
    thinned = SyntheticMicrobiome(
        relabelled.manifest, counts, relabelled.metadata, relabelled.true_effects
    )
    result = run(
        thinned,
        tmp_path,
        permutations=99,
        first_group="control_a",
        second_group="case",
        additional_groups=["control_b"],
    )
    depth_warning = next(item for item in result.warnings if "different depths" in item)
    assert "'control_b'" in depth_warning
    assert depth_warning.index("'control_b'") > depth_warning.index("reads in")


def test_the_follow_up_names_the_arm_that_differs(tmp_path: Path) -> None:
    """The planted contrast is case against either control half, not half against half."""
    data = generate_microbiome(SyntheticMicrobiomeConfig(samples=90, taxa=150, cohort_seed=11))
    result = run(
        three_labelled(data, split_controls=True),
        tmp_path,
        permutations=199,
        first_group="control_a",
        second_group="control_b",
        additional_groups=["case"],
    )
    planted = set(data.true_effects)
    assert result.pairwise_taxa > 0
    assert {item.taxon_id for item in result.pairwise} <= {
        item.taxon_id for item in result.differences if item.q_value < 0.05
    }
    for taxon in planted:
        pairs = {
            frozenset((item.first_group, item.second_group)): item
            for item in result.pairwise
            if item.taxon_id == taxon
        }
        assert set(pairs) == {
            frozenset(("control_a", "control_b")),
            frozenset(("control_a", "case")),
            frozenset(("control_b", "case")),
        }
        halves = pairs[frozenset(("control_a", "control_b"))]
        against_case = pairs[frozenset(("control_a", "case"))]
        assert halves.q_value > 0.05
        assert against_case.q_value < 0.05
        assert abs(against_case.difference) > abs(halves.difference)


def test_the_follow_up_can_be_turned_off_and_is_empty_for_two_groups(tmp_path: Path) -> None:
    data = generate_microbiome(SyntheticMicrobiomeConfig(samples=60, taxa=80, cohort_seed=14))
    pair = run(data, tmp_path / "pair", permutations=99)
    assert pair.pairwise == []
    assert pair.pairwise_taxa == 0
    off = run(
        three_labelled(data, split_controls=True),
        tmp_path / "off",
        permutations=99,
        first_group="control_a",
        second_group="control_b",
        additional_groups=["case"],
        post_hoc=False,
    )
    assert off.pairwise == []
    assert [item for item in off.differences if item.q_value < 0.05] != []


def test_the_follow_up_corrects_over_every_pair_and_taxon_it_tested() -> None:
    generator = np.random.default_rng(9)
    columns = [f"T{index}" for index in range(5)]
    by_group = {
        name: pd.DataFrame(generator.normal(shift, 1.0, (12, 5)), columns=columns)
        for name, shift in (("a", 0.0), ("b", 0.0), ("c", 2.0))
    }
    table = pairwise(by_group, columns)
    assert len(table) == 3 * len(columns)
    assert (table["q_value"] >= table["p_value"] - 1e-12).all()
    # The two groups drawn from one distribution are the pair that does not differ.
    same = table[(table["first_group"] == "a") & (table["second_group"] == "b")]
    differing = table[(table["first_group"] == "a") & (table["second_group"] == "c")]
    assert (same["q_value"] > 0.05).all()
    assert (differing["q_value"] < 0.05).all()


def test_a_diversity_difference_is_followed_to_its_groups(tmp_path: Path) -> None:
    """The arm with extra taxa planted is the one that differs in observed taxa."""
    data = generate_microbiome(
        SyntheticMicrobiomeConfig(samples=90, taxa=200, affected_taxa=40, cohort_seed=15)
    )
    result = run(
        three_labelled(data, split_controls=True),
        tmp_path,
        permutations=199,
        first_group="control_a",
        second_group="control_b",
        additional_groups=["case"],
    )
    followed = {item.metric for item in result.diversity_pairwise}
    significant = {item.metric for item in result.diversity_comparisons if item.p_value < 0.05}
    assert followed == significant
    for item in result.diversity_pairwise:
        if {item.first_group, item.second_group} == {"control_a", "control_b"}:
            assert item.q_value > 0.05
    assert all(item.q_value >= item.p_value - 1e-12 for item in result.diversity_pairwise)


def test_two_groups_have_no_diversity_follow_up(tmp_path: Path) -> None:
    data = generate_microbiome(SyntheticMicrobiomeConfig(samples=40, taxa=60, cohort_seed=16))
    result = run(data, tmp_path, permutations=99)
    assert result.diversity_pairwise == []


def test_a_separation_is_traced_to_the_pairs_that_produce_it(tmp_path: Path) -> None:
    """Case separates from both halves of the control arm; the halves do not separate."""
    data = generate_microbiome(SyntheticMicrobiomeConfig(samples=90, taxa=150, cohort_seed=17))
    result = run(
        three_labelled(data, split_controls=True),
        tmp_path,
        permutations=199,
        first_group="control_a",
        second_group="control_b",
        additional_groups=["case"],
    )
    assert result.separation.p_value < 0.05
    pairs = {
        frozenset((item.first_group, item.second_group)): item
        for item in result.separation_pairwise
    }
    assert len(pairs) == 3
    assert pairs[frozenset(("control_a", "case"))].q_value < 0.05
    assert pairs[frozenset(("control_b", "case"))].q_value < 0.05
    assert pairs[frozenset(("control_a", "control_b"))].q_value > 0.05
    # The pair that separates explains more of its own dissimilarity than the pair that does not.
    assert (
        pairs[frozenset(("control_a", "case"))].r_squared
        > pairs[frozenset(("control_a", "control_b"))].r_squared
    )


def test_no_pair_is_tested_when_the_groups_do_not_separate(tmp_path: Path) -> None:
    data = generate_microbiome(
        SyntheticMicrobiomeConfig(samples=90, taxa=150, affected_taxa=0, cohort_seed=18)
    )
    result = run(
        three_labelled(data, split_controls=False),
        tmp_path,
        permutations=199,
        first_group="one",
        second_group="two",
        additional_groups=["three"],
    )
    assert result.separation.p_value > 0.05
    assert result.separation_pairwise == []


def _mixed_spread(tmp_path: Path) -> SyntheticMicrobiome:
    """Two arms of one population, one with far more variable communities than the other."""
    tight = generate_microbiome(
        SyntheticMicrobiomeConfig(
            samples=40, taxa=150, affected_taxa=0, concentration=5.0, cohort_seed=31
        )
    )
    loose = generate_microbiome(
        SyntheticMicrobiomeConfig(
            samples=40, taxa=150, affected_taxa=0, concentration=0.08, cohort_seed=32
        )
    )
    counts = pd.concat([tight.counts, loose.counts.set_axis([f"L{index}" for index in range(40)])])
    metadata = pd.DataFrame(
        {
            "subject_id": [f"P{index:03d}" for index in range(len(counts))],
            "condition": ["tight"] * 40 + ["loose"] * 40,
            "read_depth": counts.sum(axis=1).to_numpy(),
        },
        index=counts.index,
    )
    metadata.index.name = "sample_id"
    manifest = tight.manifest.model_copy(
        update={"study": tight.manifest.study.model_copy(update={"sample_count": len(counts)})}
    )
    return SyntheticMicrobiome(manifest, counts, metadata, {})


def test_a_difference_in_spread_is_measured_and_named(tmp_path: Path) -> None:
    """Communities drawn with a low concentration sit further from their own centre."""
    data = _mixed_spread(tmp_path)
    result = run(data, tmp_path, permutations=199, first_group="tight", second_group="loose")
    assert result.dispersion is not None
    assert result.dispersion.p_value < 0.05
    spread = result.dispersion.group_spread
    assert spread["loose"] > spread["tight"] * 2
    assert any("not equally spread" in warning for warning in result.warnings)


def test_equal_spread_is_not_reported_as_a_difference(tmp_path: Path) -> None:
    data = generate_microbiome(
        SyntheticMicrobiomeConfig(samples=60, taxa=150, affected_taxa=0, cohort_seed=33)
    )
    result = run(data, tmp_path, permutations=199)
    assert result.dispersion is not None
    assert result.dispersion.p_value > 0.05
    assert not any("not equally spread" in warning for warning in result.warnings)
    first, second = result.dispersion.group_spread.values()
    assert first == pytest.approx(second, rel=0.2)


def test_the_dispersion_statistic_follows_its_definition() -> None:
    """Two tight clusters far apart differ in composition, not in spread."""
    generator = np.random.default_rng(4)
    points = np.concatenate(
        [generator.normal(0.0, 0.01, (12, 3)), generator.normal(5.0, 0.01, (12, 3))]
    )
    distances = squareform(pdist(points))
    groups = np.asarray([0] * 12 + [1] * 12, dtype=np.int64)
    statistic, p_value, means, negative, _ = dispersion(distances, groups, 199, 0)
    # Euclidean distances lay out in real space, so no axis carries a negative eigenvalue.
    assert negative == 0.0
    assert p_value > 0.05
    assert means[0] == pytest.approx(means[1], rel=0.5)
    # The same points with one cluster spread ten times wider.
    wider = np.concatenate(
        [generator.normal(0.0, 0.01, (12, 3)), generator.normal(5.0, 0.1, (12, 3))]
    )
    spread_statistic, spread_p, spread_means, *_ = dispersion(
        squareform(pdist(wider)), groups, 199, 0
    )
    assert spread_p < 0.05
    assert spread_statistic > statistic
    assert spread_means[1] > spread_means[0] * 3


def _crossover(**changes: object) -> SyntheticMicrobiome:
    settings: dict[str, object] = {
        "samples": 24,
        "taxa": 150,
        "affected_taxa": 10,
        "crossover": True,
        "concentration": 0.3,
    }
    return generate_microbiome(SyntheticMicrobiomeConfig(**(settings | changes)))


def test_a_change_within_subjects_is_found_only_when_the_pairing_is_used(tmp_path: Path) -> None:
    """The planted change is applied to each subject's own community, so the pairing is the
    only thing that can see it: subjects differ from each other far more than the effect."""
    data = _crossover()
    paired_run = run(
        data,
        tmp_path / "paired",
        permutations=499,
        subject_column="subject_id",
        design="paired",
    )
    ignored = run(data, tmp_path / "ignored", permutations=499)

    significant = [item.taxon_id for item in paired_run.differences if item.q_value < 0.05]
    assert len(significant) >= 5, "most of the planted taxa"
    assert paired_run.separation.p_value < 0.05
    assert paired_run.analysis_unit == "subject difference"
    assert paired_run.design == "paired"

    missed = [item.taxon_id for item in ignored.differences if item.q_value < 0.05]
    assert missed == [], "between subjects the change is buried in the spread"
    assert ignored.separation.p_value > 0.3


def test_the_paired_separation_permutes_inside_each_subject(tmp_path: Path) -> None:
    """Nothing is planted, so nothing should show. Over 40 null cohorts, 3% fell below 0.05."""
    data = _crossover(affected_taxa=0, cohort_seed=3)
    result = run(data, tmp_path, permutations=499, subject_column="subject_id", design="paired")
    assert result.separation.p_value > 0.05
    assert "permuted inside each subject" in result.separation.test
    assert [item.taxon_id for item in result.differences if item.q_value < 0.05] == []
    assert "permuted inside each subject" in " ".join(result.methods)


def test_a_subject_read_in_one_condition_only_is_left_out(tmp_path: Path) -> None:
    data = _crossover(samples=26)
    # Drop the second sample of one subject, as a study with a dropout has.
    orphan = str(data.metadata.index[1])
    counts = data.counts.drop(index=orphan)
    metadata = data.metadata.drop(index=orphan)
    manifest = data.manifest.model_copy(
        update={"study": data.manifest.study.model_copy(update={"sample_count": len(counts)})}
    )
    result = run(
        SyntheticMicrobiome(manifest, counts, metadata, {}),
        tmp_path,
        permutations=199,
        subject_column="subject_id",
        design="paired",
    )
    assert result.sample_count == 24, "the subject's remaining sample goes too"
    assert result.subject_count == 12
    assert any("read in only some of the groups" in warning for warning in result.warnings)


def test_a_paired_design_without_subjects_is_refused() -> None:
    with pytest.raises(ValidationError, match="subject_column"):
        MicrobiomeConfig(
            group_column="condition", first_group="case", second_group="control", design="paired"
        )


def _visits(conditions: int, **changes: object) -> SyntheticMicrobiome:
    settings: dict[str, object] = {
        "samples": 30 * conditions,
        "taxa": 150,
        "affected_taxa": 10,
        "crossover": True,
        "crossover_conditions": conditions,
        "concentration": 0.3,
    }
    return generate_microbiome(SyntheticMicrobiomeConfig(**(settings | changes)))


def _visit_run(
    data: SyntheticMicrobiome, directory: Path, conditions: int, **changes: object
) -> MicrobiomeResult:
    names = [f"visit{index + 1}" for index in range(conditions)]
    return run(
        data,
        directory,
        permutations=499,
        subject_column="subject_id",
        design="paired",
        first_group=names[0],
        second_group=names[-1],
        additional_groups=names[1:-1],
        **changes,
    )


def test_an_effect_that_outlasts_one_period_needs_the_second_term() -> None:
    """A carry-over of 0.8 in the next period and 0.8 again in the one after, against a planted
    condition effect of 1.00. Measured over ten cohorts of 20 subjects and five conditions:
    no carry-over term reads 0.73, one period reads 0.85 and two periods read 1.00.
    """
    short, long = [], []
    for seed in range(1, 7):
        frames, places = _crossover_cohort(seed, carry=0.8, second=0.8, conditions=5)
        short.append(_condition_estimate(frames, places, with_carry=True))
        long.append(_condition_estimate(frames, places, with_carry=True, periods=2))
    assert abs(float(np.mean(long)) - 1.0) < 0.07
    assert float(np.mean(short)) < 0.92
    # And the test that goes with it finds the taxa either way; it is the estimate that moved.
    frames, places = _crossover_cohort(1, carry=0.8, second=0.8, conditions=5)
    table = crossover(frames, places, carry_over_periods=2)
    planted = list(frames[0].columns)[: len(frames[0].columns) // 4]
    assert float(table.loc[planted, "p_value"].median()) < 0.05
    assert (table["carry_over_p_value"] < 0.05).sum() > 0


def test_holding_two_periods_where_only_one_lingers_costs_precision_and_no_bias() -> None:
    """The price of the degrees of freedom it spends. Measured over twelve cohorts of ten
    subjects over four conditions, with nothing lingering past one period: the condition effect
    reads 0.98 against a planted 1.00 either way, and its spread goes from 0.20 to 0.24.
    """
    short, long = [], []
    for seed in range(1, 13):
        frames, places = _crossover_cohort(seed, carry=0.8, subjects=10, conditions=4)
        short.append(_condition_estimate(frames, places, with_carry=True))
        long.append(_condition_estimate(frames, places, with_carry=True, periods=2))
    assert abs(float(np.mean(short)) - 1.0) < 0.1
    assert abs(float(np.mean(long)) - 1.0) < 0.1
    assert float(np.std(long)) > float(np.std(short))


def test_two_periods_are_refused_where_three_conditions_cannot_hold_them() -> None:
    frames, places = _crossover_cohort(1, conditions=3)
    with pytest.raises(ValueError, match="at least four conditions"):
        crossover(frames, places, carry_over_periods=2)
    with pytest.raises(ValueError, match="one period or two"):
        crossover(*_crossover_cohort(1, conditions=4), carry_over_periods=3)
    with pytest.raises(ValidationError, match="at least four conditions"):
        MicrobiomeConfig(
            group_column="condition",
            first_group="visit1",
            second_group="visit3",
            additional_groups=["visit2"],
            design="paired",
            subject_column="subject_id",
            period_column="period",
            carry_over_periods=2,
        )
    with pytest.raises(ValidationError, match="needs 'period_column'"):
        MicrobiomeConfig(
            group_column="condition",
            first_group="a",
            second_group="b",
            carry_over_periods=2,
        )


def test_the_engine_reads_a_crossover_by_the_period_each_sample_belongs_to(
    tmp_path: Path,
) -> None:
    """A planted carry-over, through the whole run: the conditions are compared with what the
    period before left behind held constant, and the run says how many taxa carry one.
    """
    data = _visits(4, drawn_sequences=True, carry_over=0.8)
    planted = {taxon for taxon, effect in data.true_effects.items() if effect != 0}

    result = _visit_run(data, tmp_path, 4, period_column="period")

    found = [item for item in result.differences if item.q_value < 0.05]
    assert [item for item in found if item.taxon_id in planted]
    assert all(item.carry_over_p_value is not None for item in found)
    # Measured on this cohort: 8 of the 12 taxa called carry one, and nothing does without a
    # carry-over planted.
    assert [item for item in found if (item.carry_over_p_value or 1.0) < 0.05]
    assert any("as a crossover" in line for line in result.warnings)
    assert any("crossover model over" in line for line in result.methods)
    assert any("Only the condition immediately before" in line for line in result.limitations)


def test_the_engine_holds_two_periods_where_the_run_asks_for_them(tmp_path: Path) -> None:
    """A planted carry-over that lasts two periods, through the whole run. Measured on this
    cohort: one period finds 8 of the 10 planted taxa, two periods find 9, and the warning says
    which model was used.
    """
    data = _visits(4, drawn_sequences=True, carry_over=0.8, second_carry_over=0.8)
    planted = {taxon for taxon, effect in data.true_effects.items() if effect != 0}

    result = _visit_run(data, tmp_path, 4, period_column="period", carry_over_periods=2)

    found = [item for item in result.differences if item.q_value < 0.05]
    assert len([item for item in found if item.taxon_id in planted]) >= 8
    assert any("two periods before are carried" in line for line in result.warnings)
    assert any("Holding two periods costs precision" in line for line in result.limitations)


def test_a_period_column_needs_a_crossover_and_not_one_stated_order() -> None:
    with pytest.raises(ValidationError, match="three or more conditions"):
        MicrobiomeConfig(
            group_column="condition",
            first_group="visit1",
            second_group="visit2",
            design="paired",
            subject_column="subject_id",
            period_column="period",
        )
    with pytest.raises(ValidationError, match="different studies"):
        MicrobiomeConfig(
            group_column="condition",
            first_group="visit1",
            second_group="visit3",
            additional_groups=["visit2"],
            design="paired",
            subject_column="subject_id",
            period_column="period",
            condition_order=["visit1", "visit2", "visit3"],
        )


def test_naming_the_visit_order_splits_the_difference_along_it(tmp_path: Path) -> None:
    """The planted change is in the last visit, which is partly a line and partly a step."""
    data = _visits(4)
    names = [f"visit{index + 1}" for index in range(4)]
    result = run(
        data,
        tmp_path,
        permutations=199,
        subject_column="subject_id",
        design="paired",
        first_group=names[0],
        second_group=names[-1],
        additional_groups=names[1:-1],
        condition_order=names,
    )
    planted = {taxon for taxon, effect in data.true_effects.items() if effect != 0}
    found = [item for item in result.differences if item.q_value < 0.05]
    changed = [item for item in found if item.taxon_id in planted]

    assert changed, "the planted taxa are still found"
    assert all(item.trend_p_value is not None for item in found)
    assert all(item.beyond_trend_p_value is not None for item in found)
    # A change in the last visit alone is not a straight line through all four, so part of it
    # has to sit beyond the trend. The order is the run's own assertion, and the report says so.
    assert any(
        item.beyond_trend_p_value is not None and item.beyond_trend_p_value < 0.05
        for item in changed
    )
    assert any("visit1 then visit2 then visit3 then visit4" in line for line in result.methods)
    assert any("this run's assertion" in line for line in result.warnings)


def test_four_visits_of_the_same_subjects_are_compared_within_subject(tmp_path: Path) -> None:
    """The planted change is in the last visit alone, so the follow-up must point at it."""
    result = _visit_run(_visits(4), tmp_path, 4)
    planted = {taxon for taxon, effect in _visits(4).true_effects.items() if effect != 0}
    found = {item.taxon_id for item in result.differences if item.q_value < 0.05}

    assert len(found & planted) >= 8, "most of the planted taxa"
    assert result.separation.p_value < 0.05
    assert result.design == "paired"
    assert result.groups == ["visit1", "visit4", "visit2", "visit3"]
    epsilons = [item.sphericity_epsilon for item in result.differences]
    assert all(value is not None and 1 / 3 <= value <= 1.0 for value in epsilons)
    assert any("repeated-measures" in line for line in result.methods)

    pairs = [item for item in result.pairwise if item.q_value < 0.05]
    assert pairs, "the follow-up says which visits differ"
    involving = sum(1 for item in pairs if "visit4" in (item.first_group, item.second_group))
    assert involving > 0.8 * len(pairs), "the changed visit is in nearly every pair found"

    # Without the pairing here, all six pairs came out at q 0.004.
    separations = {
        (item.first_group, item.second_group): item.q_value for item in result.separation_pairwise
    }
    assert len(separations) == 6
    changed = [q for pair, q in separations.items() if "visit4" in pair]
    unchanged = [q for pair, q in separations.items() if "visit4" not in pair]
    assert max(changed) < 0.05
    assert min(unchanged) > 0.5


def test_four_visits_with_nothing_planted_find_nothing(tmp_path: Path) -> None:
    result = _visit_run(_visits(4, affected_taxa=0, cohort_seed=11), tmp_path, 4)
    assert [item.taxon_id for item in result.differences if item.q_value < 0.05] == []
    assert result.separation.p_value > 0.05
    assert result.pairwise == []


def test_the_repeated_measures_statistic_matches_an_independent_implementation() -> None:
    """Reference values from pingouin 0.7.0, pg.rm_anova(correction=True), run separately."""
    generator = np.random.default_rng(11)
    subjects, conditions = 14, 4
    level = generator.normal(0, 2.0, subjects)[:, None]
    effect = np.array([0.0, 0.6, -0.3, 1.1])[None, :]
    noise = generator.normal(0, 1, (subjects, conditions)) * np.array([0.5, 1.0, 2.0, 1.5])
    values = level + effect + noise
    table = repeated_measures(
        [pd.DataFrame({"taxon": values[:, index]}) for index in range(conditions)]
    )
    row = dict(
        zip(
            [str(name) for name in table.columns],
            table.loc["taxon"].to_numpy(dtype=float),
            strict=True,
        )
    )
    assert row["statistic"] == pytest.approx(4.353883802689292, rel=1e-9)
    assert row["epsilon"] == pytest.approx(0.7452817516564803, rel=1e-9)
    assert row["p_value"] == pytest.approx(0.018983881155315765, rel=1e-9)
    # Partial eta squared, which pingouin does not report: the share of what is left once the
    # subjects are accounted for.
    assert row["explained_fraction"] == pytest.approx(0.2508881500067774, rel=1e-9)


def test_the_correction_is_what_keeps_the_test_honest() -> None:
    """Over 20,000 columns with unequal spreads: plain F 7.8% at 0.05, corrected 4.7%."""
    generator = np.random.default_rng(5)
    subjects, conditions, columns = 12, 4, 2000
    level = generator.normal(0, 2.0, (subjects, 1, columns))
    spread = np.array([0.4, 1.0, 2.5, 1.5])[None, :, None]
    values = level + generator.normal(0, 1, (subjects, conditions, columns)) * spread
    table = repeated_measures([pd.DataFrame(values[:, index, :]) for index in range(conditions)])
    degrees, error_degrees = conditions - 1, (subjects - 1) * (conditions - 1)
    plain = stats.f.sf(table["statistic"].to_numpy(dtype=float), degrees, error_degrees)
    assert float((plain < 0.05).mean()) > 0.06, "the plain test over-calls"
    assert float((table["p_value"] < 0.05).mean()) < 0.055, "the corrected one does not"


def _ordered_conditions(
    kind: str, seed: int, subjects: int = 24, taxa: int = 60, conditions: int = 4
) -> list[pd.DataFrame]:
    """Cohorts where the first eight taxa drift along the order, or move in one condition."""
    generator = np.random.default_rng(seed)
    values = generator.normal(0, 1, (subjects, 1, taxa)) + generator.normal(
        0, 0.6, (subjects, conditions, taxa)
    )
    if kind == "drift":
        values[:, :, :8] += np.arange(conditions, dtype=float)[None, :, None] / (conditions - 1)
    elif kind == "treatment":
        values[:, 2, :8] += 1.0
    return [pd.DataFrame(values[:, index, :]) for index in range(conditions)]


def _crossover_cohort(
    seed: int,
    *,
    carry: float = 0.0,
    second: float = 0.0,
    subjects: int = 20,
    taxa: int = 40,
    conditions: int = 4,
    effect: float = 1.0,
) -> tuple[list[pd.DataFrame], NDArray[np.int64]]:
    """A crossover: each subject takes the conditions in their own order, condition 1 raises the
    first quarter of the taxa, and what it left behind raises whatever came next.
    """
    generator = np.random.default_rng(seed)
    places = np.array(
        [np.argsort(generator.permutation(conditions)) for _ in range(subjects)], dtype=int
    )
    before = _preceding(places)
    values = generator.normal(0.0, 1.0, (subjects, conditions, taxa))
    values += generator.normal(0.0, 2.0, (subjects, 1, taxa))
    planted = np.zeros(taxa)
    planted[: taxa // 4] = effect
    values[:, 1, :] += planted
    values += (before == 1)[:, :, None] * np.where(planted > 0, carry, 0.0)
    if second:
        values += (_two_back(places) == 1)[:, :, None] * np.where(planted > 0, second, 0.0)
    return [pd.DataFrame(values[:, index, :]) for index in range(conditions)], places


def test_the_crossover_is_the_repeated_measures_test_until_a_carry_over_is_asked_for() -> None:
    """The same comparison, before its sphericity correction. If these disagreed, one of them
    would be wrong about something other than the carry-over.
    """
    frames, places = _crossover_cohort(1, conditions=3)
    plain = crossover(frames, places, carry_over=False)
    old = repeated_measures(frames)

    assert float(np.abs(plain["statistic"] - old["statistic"]).max()) < 1e-9


def test_ignoring_a_carry_over_pulls_the_condition_effect_towards_nothing() -> None:
    """What the term is for, measured against a planted effect of exactly one."""
    estimates: dict[float, list[tuple[float, float]]] = {0.0: [], 1.5: []}
    for carry in estimates:
        for seed in range(6):
            frames, places = _crossover_cohort(seed, carry=carry)
            estimates[carry].append(
                (
                    _condition_estimate(frames, places, with_carry=False),
                    _condition_estimate(frames, places, with_carry=True),
                )
            )
    quiet = np.array(estimates[0.0])
    carried = np.array(estimates[1.5])

    # Nothing carried over: the two models agree and both land on the planted effect.
    assert float(np.mean(quiet[:, 0])) == pytest.approx(1.0, abs=0.1)
    assert float(np.mean(quiet[:, 1])) == pytest.approx(1.0, abs=0.1)
    # Measured over 12 cohorts: 0.66 ignoring a carry-over of 1.5, 1.03 with the term.
    assert float(np.mean(carried[:, 0])) < 0.8
    assert float(np.mean(carried[:, 1])) == pytest.approx(1.0, abs=0.1)


def test_one_order_for_everybody_is_refused_and_a_rotation_is_only_warned_about() -> None:
    """Where every subject follows the same order there is nothing to separate, and it is
    refused. A rotation of one order is estimable and nearly useless, which is worth measuring
    rather than refusing: each condition still follows the same one for all but the first subject.
    """
    frames, drawn = _crossover_cohort(2, conditions=4)
    rotations = np.array([np.argsort(np.roll(np.arange(4), index % 4)) for index in range(20)])

    with pytest.raises(ValueError, match="not a crossover"):
        crossover(frames, np.tile(np.arange(4), (20, 1)))
    # Measured: 0.82 for a rotation at any size, 0.12 to 0.43 for sequences drawn per subject.
    assert carry_over_confounding(rotations) > 0.6
    assert carry_over_confounding(drawn) < 0.5
    # It runs, and the engine warns on that number rather than stopping.
    assert not crossover(frames, rotations).empty


def test_a_rotation_of_one_order_costs_almost_every_finding() -> None:
    """The measurement behind that warning: the same cohorts, read through both designs."""
    drawn_found: list[float] = []
    rotated_found: list[float] = []
    for seed in range(4):
        frames, drawn = _crossover_cohort(seed, carry=0.8)
        rotations = np.array(
            [np.argsort(np.roll(np.arange(4), index % 4)) for index in range(len(drawn))]
        )
        planted = slice(0, 10)
        drawn_found.append(
            float((crossover(frames, drawn)["q_value"].to_numpy()[planted] < 0.05).mean())
        )
        rotated_found.append(
            float((crossover(frames, rotations)["q_value"].to_numpy()[planted] < 0.05).mean())
        )

    # Measured over 8 cohorts: 52% of planted taxa called against 1%.
    assert float(np.mean(drawn_found)) > 0.3
    assert float(np.mean(rotated_found)) < 0.1


def _condition_estimate(
    frames: list[pd.DataFrame],
    places: NDArray[np.int64],
    *,
    with_carry: bool,
    periods: int = 1,
) -> float:
    """The fitted effect of condition 1, which is where the test plants one."""
    subjects, conditions = places.shape
    values = np.stack([frame.to_numpy(dtype=float) for frame in frames], axis=1)
    observations = values.reshape(subjects * conditions, -1)
    parts = [
        np.ones((subjects * conditions, 1)),
        _dummies(np.repeat(np.arange(subjects), conditions), subjects),
        _dummies(np.tile(np.arange(conditions), subjects), conditions),
    ]
    if with_carry:
        parts.append(_dummies(_preceding(places).reshape(-1) + 1, conditions + 1))
        if periods == 2:
            parts.append(_dummies(_two_back(places).reshape(-1) + 1, conditions + 1))
    solution, *_ = np.linalg.lstsq(np.hstack(parts), observations, rcond=None)
    planted = observations.shape[1] // 4
    return float(solution[subjects, :planted].mean())


def test_pairing_every_sample_halves_the_span_and_leaves_the_separation() -> None:
    """The span held two things at once; this is the measurement that says how much each was."""
    data = generate_microbiome(
        SyntheticMicrobiomeConfig(
            samples=30, taxa=120, affected_taxa=8, log2_fold_change=2.0, cohort_seed=2
        )
    )
    counts = data.counts
    labels = data.metadata["condition"].to_numpy()
    first = counts[labels == labels[0]]
    second = counts[labels != labels[0]]

    sampled = monte_carlo_clr(first, second, draws=64, seed=3)
    every = monte_carlo_clr(first, second, draws=64, seed=3, pairing="exhaustive")
    planted = [taxon for taxon, effect in data.true_effects.items() if effect != 0]

    def span(table: pd.DataFrame) -> float:
        held = table.loc[planted]
        return float((held["separation_high"] - held["separation_low"]).median())

    assert span(every) < 0.75 * span(sampled)
    # The number itself is the same; it is only its spread across the draws that was inflated.
    assert every.loc[planted, "sample_separation"].to_numpy() == pytest.approx(
        sampled.loc[planted, "sample_separation"].to_numpy(), abs=0.25
    )
    with pytest.raises(ValueError, match="'sampled' or 'exhaustive'"):
        monte_carlo_clr(first, second, draws=4, pairing="all")


def test_the_trend_along_the_order_tells_a_drift_from_a_treatment() -> None:
    """The split is the whole point: without it both look like 'the conditions differ'."""
    for seed in (1, 2, 3):
        drift = repeated_measures(_ordered_conditions("drift", seed), order=[0, 1, 2, 3])
        treatment = repeated_measures(_ordered_conditions("treatment", seed), order=[0, 1, 2, 3])
        planted = drift.index[:8]

        # Both are found by the overall test, and only the drift is a straight line along the
        # order; what the treatment does lies beyond any line.
        assert (drift.loc[planted, "q_value"] < 0.05).all()
        assert (treatment.loc[planted, "q_value"] < 0.05).all()
        assert (drift.loc[planted, "trend_p_value"] < 0.01).all()
        assert (drift.loc[planted, "beyond_trend_p_value"] > 0.01).all()
        assert (treatment.loc[planted, "beyond_trend_p_value"] < 0.01).all()
        assert int((treatment.loc[planted, "trend_p_value"] < 0.01).sum()) <= 1
        assert float(drift.loc[planted, "trend_fraction"].median()) > 0.9
        assert float(treatment.loc[planted, "trend_fraction"].median()) < 0.1


def test_nothing_is_called_a_trend_where_nothing_changes() -> None:
    table = repeated_measures(_ordered_conditions("nothing", 4, taxa=200), order=[0, 1, 2, 3])
    assert float((table["trend_p_value"] < 0.01).mean()) < 0.03
    assert float((table["beyond_trend_p_value"] < 0.01).mean()) < 0.03


def test_the_order_has_to_be_named_before_it_is_used() -> None:
    plain = repeated_measures(_ordered_conditions("drift", 1))
    assert "trend_p_value" not in plain.columns
    with pytest.raises(ValueError, match="every condition exactly once"):
        repeated_measures(_ordered_conditions("drift", 1), order=[0, 1, 2])

    # Naming the conditions in another order is a different question, and gives a different
    # answer: a drift read back to front is still a straight line, with the sign reversed.
    forward = repeated_measures(_ordered_conditions("drift", 1), order=[0, 1, 2, 3])
    backward = repeated_measures(_ordered_conditions("drift", 1), order=[3, 2, 1, 0])
    planted = forward.index[:8]
    assert (forward.loc[planted, "trend_statistic"] > 0).all()
    assert (backward.loc[planted, "trend_statistic"] < 0).all()
    assert forward.loc[planted, "trend_p_value"].to_list() == pytest.approx(
        backward.loc[planted, "trend_p_value"].to_list()
    )


def test_the_paired_statistic_follows_its_definition() -> None:
    """A consistent change in every subject beats a large one in half of them."""
    subjects = pd.DataFrame({"taxon": [1.0, 2.0, 3.0, 4.0, 5.0]}, index=["a", "b", "c", "d", "e"])
    consistent = subjects + 0.5
    table = paired(consistent, subjects)
    assert float(table["difference"].iloc[0]) == pytest.approx(0.5)
    assert np.isnan(float(table["p_value"].iloc[0])), (
        "a change with no spread at all has no t-statistic, and is not given a p-value"
    )

    noisy = (
        subjects + pd.Series([0.5, 0.6, 0.4, 0.55, 0.45], index=subjects.index).to_numpy()[:, None]
    )
    table = paired(noisy, subjects)
    assert float(table["difference"].iloc[0]) == pytest.approx(0.5)
    assert float(table["p_value"].iloc[0]) < 0.001
    assert float(table["effect_size"].iloc[0]) > 5, "Cohen's dz: the change over its own spread"

    # Paired against unpaired on the same numbers: the spread between subjects is large.
    unpaired = welch(noisy, subjects)
    assert float(unpaired["p_value"].iloc[0]) > 0.5


def test_a_composition_keeps_the_commonest_taxa_and_sums_to_one() -> None:
    rows = 40
    generator = np.random.default_rng(3)
    counts = pd.DataFrame(
        generator.poisson(
            lam=np.array([400, 200, 100, 50, 25, 12, 6, 3, 2, 1, 1, 1], dtype=float),
            size=(rows, 12),
        ),
        index=[f"S{index:02d}" for index in range(rows)],
        columns=[f"T{index:02d}" for index in range(12)],
    )
    groups = pd.Series(["a"] * 20 + ["b"] * 20, index=counts.index)
    taxa, shares = composition(counts, groups)
    assert taxa == [f"T{index:02d}" for index in range(8)]
    assert len(shares) == rows
    for _, _, values in shares:
        assert len(values) == 9
        assert sum(values) == pytest.approx(1.0)
    # Every group keeps its samples, and within a group the commonest taxon falls.
    assert [group for _, group, _ in shares[:20]] == ["a"] * 20
    leading = [values[0] for _, group, values in shares if group == "a"]
    assert leading == sorted(leading, reverse=True)


def test_a_composition_beyond_the_cap_is_thinned_evenly() -> None:
    rows = 300
    generator = np.random.default_rng(4)
    counts = pd.DataFrame(
        generator.poisson(lam=50.0, size=(rows, 9)),
        index=[f"S{index:03d}" for index in range(rows)],
        columns=[f"T{index}" for index in range(9)],
    )
    groups = pd.Series(["a"] * 150 + ["b"] * 150, index=counts.index)
    _, shares = composition(counts, groups, maximum_samples=60)
    assert len(shares) == 60
    kept = [group for _, group, _ in shares]
    # Thinning runs through the ordering, so neither group is dropped for the other.
    assert 25 <= kept.count("a") <= 35
    assert kept.count("a") + kept.count("b") == 60


def confounded(seed: int, shift: float = 3.0) -> SyntheticMicrobiome:
    """No real difference, but most cases are in batch one, which inflates a few taxa."""
    data = generate_microbiome(
        SyntheticMicrobiomeConfig(samples=80, taxa=120, affected_taxa=0, cohort_seed=seed)
    )
    generator = np.random.default_rng(seed)
    case = data.metadata["condition"].to_numpy() == "case"
    first = np.where(case, generator.random(len(case)) < 0.8, generator.random(len(case)) < 0.2)
    counts = data.counts.copy()
    affected = list(counts.columns[:6])
    counts.loc[first, affected] = (
        counts.loc[first, affected].to_numpy(dtype=float) * 2**shift
    ).astype(int)
    metadata = data.metadata.copy()
    metadata["batch"] = np.where(first, "first", "second")
    return SyntheticMicrobiome(
        manifest=data.manifest,
        counts=counts,
        metadata=metadata,
        true_effects=dict.fromkeys(affected, 0.0),
    )


def test_an_unbalanced_batch_is_found_as_a_difference_until_it_is_adjusted_for(
    tmp_path: Path,
) -> None:
    data = confounded(11)
    batch_driven = set(data.true_effects)
    plain = run(data, tmp_path, permutations=199)
    found = {item.taxon_id for item in plain.differences if item.q_value < 0.05}
    # The batch alone produces the finding: nothing here differs between the two conditions.
    assert found & batch_driven
    assert plain.adjusted_for == []

    adjusted = run(data, tmp_path, permutations=199, categorical_covariates=["batch"])
    kept = {item.taxon_id for item in adjusted.differences if item.q_value < 0.05}
    assert kept & batch_driven == set()
    assert adjusted.adjusted_for == ["batch"]
    assert any("adjusted for batch" in method for method in adjusted.methods)
    # The means of the two conditions are untouched; only the estimate and its p-value change.
    before = {item.taxon_id: item.mean_first for item in plain.differences}
    after = {item.taxon_id: item.mean_first for item in adjusted.differences}
    assert before == pytest.approx(after)


def test_a_real_difference_survives_adjusting_for_a_balanced_covariate(tmp_path: Path) -> None:
    data = generate_microbiome(SyntheticMicrobiomeConfig(samples=80, taxa=150))
    generator = np.random.default_rng(2)
    metadata = data.metadata.copy()
    metadata["age"] = generator.normal(50, 12, len(metadata)).round(1)
    cohort = SyntheticMicrobiome(
        manifest=data.manifest,
        counts=data.counts,
        metadata=metadata,
        true_effects=data.true_effects,
    )
    adjusted = run(cohort, tmp_path, permutations=199, numeric_covariates=["age"])
    significant = {item.taxon_id for item in adjusted.differences if item.q_value < 0.05}
    assert significant == set(data.true_effects)


def test_a_covariate_the_metadata_lacks_is_refused(tmp_path: Path) -> None:
    data = generate_microbiome(SyntheticMicrobiomeConfig(samples=40, taxa=60))
    with pytest.raises(InvalidInputError, match="no column 'batch'"):
        run(data, tmp_path, permutations=99, categorical_covariates=["batch"])


def test_a_covariate_that_decides_the_group_is_refused(tmp_path: Path) -> None:
    data = generate_microbiome(SyntheticMicrobiomeConfig(samples=40, taxa=60))
    metadata = data.metadata.copy()
    metadata["site"] = np.where(metadata["condition"] == "case", "north", "south")
    cohort = SyntheticMicrobiome(
        manifest=data.manifest,
        counts=data.counts,
        metadata=metadata,
        true_effects=data.true_effects,
    )
    with pytest.raises(InvalidInputError, match="cannot be separated"):
        run(cohort, tmp_path, permutations=99, categorical_covariates=["site"])


def test_the_report_says_what_the_taxon_test_was_adjusted_for(tmp_path: Path) -> None:
    data = confounded(12)
    result = run(data, tmp_path, permutations=99, categorical_covariates=["batch"])
    provenance = {
        "run_id": "11111111-1111-4111-8111-111111111111",
        "dataset": {"version": 1, "files": [{"name": TABLE_NAME, "sha256": "a" * 64}]},
        "code": {"version": "0.1.0", "git_commit": None, "uncommitted_changes": False},
        "environment": {"python": "3.13.0", "platform": "linux", "packages": {"numpy": "2.5.5"}},
        "config": {"group_column": "condition"},
    }
    report = MicrobiomeEngine().render_report(result.model_dump(), data.manifest, provenance)
    assert "linear model adjusted for batch" in report
    assert "separation and diversity tests carry the same covariates" in report
    assert "the labels are drawn within batch" in report


def test_the_separation_a_batch_produces_goes_once_the_batch_is_adjusted_for(
    tmp_path: Path,
) -> None:
    """Nothing differs between the conditions here, so the separation is the batch's."""
    data = confounded(11)
    plain = run(data, tmp_path, permutations=499)
    assert plain.separation.p_value < 0.05
    adjusted = run(data, tmp_path, permutations=499, categorical_covariates=["batch"])
    assert adjusted.separation.p_value > 0.1
    assert adjusted.separation.r_squared < plain.separation.r_squared
    assert "adjusted for batch" in adjusted.separation.test
    assert "Freedman-Lane" in adjusted.separation.test
    # The dispersion test is not adjusted, and the report says so.
    report = MicrobiomeEngine().render_report(
        adjusted.model_dump(mode="json"),
        data.manifest,
        {
            "run_id": "11111111-1111-4111-8111-111111111111",
            "dataset": {"version": 1, "files": [{"name": TABLE_NAME, "sha256": "a" * 64}]},
            "code": {"version": "0.1.0", "git_commit": None, "uncommitted_changes": False},
            "environment": {"python": "3.13.0", "platform": "linux", "packages": {}},
            "config": {"group_column": "condition"},
        },
    )
    assert "the labels are drawn within batch" in report


def test_a_real_separation_survives_adjusting_for_a_balanced_covariate(tmp_path: Path) -> None:
    data = generate_microbiome(SyntheticMicrobiomeConfig(samples=80, taxa=150, cohort_seed=5))
    generator = np.random.default_rng(5)
    metadata = data.metadata.copy()
    metadata["age"] = generator.normal(50, 12, len(metadata)).round(1)
    cohort = SyntheticMicrobiome(
        manifest=data.manifest,
        counts=data.counts,
        metadata=metadata,
        true_effects=data.true_effects,
    )
    plain = run(cohort, tmp_path, permutations=499)
    adjusted = run(cohort, tmp_path, permutations=499, numeric_covariates=["age"])
    assert adjusted.separation.p_value < 0.05
    assert adjusted.separation.r_squared == pytest.approx(plain.separation.r_squared, abs=0.02)


def test_the_diversity_tests_carry_the_same_covariates(tmp_path: Path) -> None:
    data = confounded(11)
    adjusted = run(data, tmp_path, permutations=199, categorical_covariates=["batch"])
    assert adjusted.diversity_comparisons
    for comparison in adjusted.diversity_comparisons:
        assert comparison.test == "linear model of the measure on the group and batch"
    plain = run(data, tmp_path, permutations=199)
    assert all(item.test == "Welch t-test" for item in plain.diversity_comparisons)
    # The group means are the measured ones in both, so the two reports can be compared.
    assert [item.group_means for item in plain.diversity_comparisons] == [
        item.group_means for item in adjusted.diversity_comparisons
    ]


def test_the_adjusted_separation_is_the_same_whichever_way_its_traces_are_taken() -> None:
    """The quadratic shortcut must give the cubic definition's answer, not an approximation."""
    generator = np.random.default_rng(3)
    points = generator.random((40, 12))
    distances = np.sqrt(((points[:, None] - points[None]) ** 2).sum(axis=2))
    groups = (generator.random(40) < 0.5).astype(np.int64)
    covariates = np.column_stack([np.ones(40), generator.random(40)])
    pseudo_f, _, r_squared = partial_permanova(distances, groups, covariates, 99, 1)

    samples = len(distances)
    centring = np.eye(samples) - np.ones((samples, samples)) / samples
    gram = -0.5 * centring @ (distances**2) @ centring
    indicator = np.eye(2)[groups]
    design = np.column_stack([covariates, indicator])
    full = design @ np.linalg.pinv(design)
    partial = covariates @ np.linalg.pinv(covariates)
    added = np.trace(full @ gram @ full) - np.trace(partial @ gram @ partial)
    left = np.trace(gram) - np.trace(full @ gram @ full)
    rank = np.linalg.matrix_rank(design)
    assert pseudo_f == pytest.approx((added / 1) / (left / (samples - rank)))
    assert r_squared == pytest.approx(added / np.trace(gram))


def _with_columns(data: SyntheticMicrobiome, **columns: Any) -> SyntheticMicrobiome:
    metadata = data.metadata.copy()
    for name, values in columns.items():
        metadata[name] = values
    return SyntheticMicrobiome(
        manifest=data.manifest,
        counts=data.counts,
        metadata=metadata,
        true_effects=data.true_effects,
    )


def test_a_community_shifting_along_a_quantity_is_found_and_a_random_column_is_not(
    tmp_path: Path,
) -> None:
    """The planted effect scales with each subject's exposure, so it is a gradient, not a step."""
    data = generate_microbiome(
        SyntheticMicrobiomeConfig(samples=80, taxa=150, exposure=True, log2_fold_change=2.0)
    )
    generator = np.random.default_rng(3)
    cohort = _with_columns(data, noise=generator.normal(size=len(data.metadata)).round(3))
    result = run(cohort, tmp_path, permutations=499, gradient_columns=["exposure", "noise"])

    found = {item.column: item for item in result.gradients}
    assert set(found) == {"exposure", "noise"}
    # The exposure is found even though the condition column, which is the exposure split in
    # two, is already in the model: the quantity says more than the split does.
    assert found["exposure"].p_value < 0.01
    assert found["exposure"].pseudo_f > found["noise"].pseudo_f
    assert found["noise"].p_value > 0.2
    assert found["exposure"].adjusted_for == ["condition"]
    assert found["exposure"].samples == 80
    assert -1 <= found["exposure"].spearman_with_first_axis <= 1


def test_a_quantity_that_is_only_the_group_relabelled_adds_nothing(tmp_path: Path) -> None:
    """The grouping is in the model already, so its own relabelling cannot be credited twice."""
    data = generate_microbiome(SyntheticMicrobiomeConfig(samples=60, taxa=120))
    generator = np.random.default_rng(4)
    relabelled = (data.metadata["condition"] == "case").astype(float) + generator.normal(
        scale=0.01, size=len(data.metadata)
    )
    cohort = _with_columns(data, dose=relabelled.round(4))
    result = run(cohort, tmp_path, permutations=499, gradient_columns=["dose"])
    assert result.separation.p_value < 0.05
    assert result.gradients[0].p_value > 0.1
    assert result.gradients[0].r_squared < result.separation.r_squared


def test_a_quantity_that_cannot_be_tested_is_refused(tmp_path: Path) -> None:
    data = generate_microbiome(SyntheticMicrobiomeConfig(samples=40, taxa=60))
    with pytest.raises(InvalidInputError, match="no column 'ph'"):
        run(data, tmp_path, permutations=99, gradient_columns=["ph"])

    flat = _with_columns(data, ph=7.0)
    with pytest.raises(InvalidInputError, match="same for every sample"):
        run(flat, tmp_path, permutations=99, gradient_columns=["ph"])

    words = _with_columns(data, ph=["acid"] * len(data.metadata))
    with pytest.raises(InvalidInputError, match="not a number"):
        run(words, tmp_path, permutations=99, gradient_columns=["ph"])


def test_a_column_cannot_be_both_a_gradient_and_part_of_the_model() -> None:
    settings: dict[str, object] = {
        "group_column": "condition",
        "first_group": "case",
        "second_group": "control",
    }
    with pytest.raises(ValidationError, match="either a gradient or part of the model"):
        MicrobiomeConfig.model_validate(settings | {"gradient_columns": ["condition"]})
    with pytest.raises(ValidationError, match="either a gradient or part of the model"):
        MicrobiomeConfig.model_validate(
            settings | {"gradient_columns": ["age"], "numeric_covariates": ["age"]}
        )
    with pytest.raises(ValidationError, match="a gradient is tested between samples"):
        MicrobiomeConfig.model_validate(
            settings
            | {"design": "paired", "subject_column": "subject_id", "gradient_columns": ["age"]}
        )


def test_the_report_states_what_the_gradient_was_tested_against(tmp_path: Path) -> None:
    data = generate_microbiome(
        SyntheticMicrobiomeConfig(samples=40, taxa=80, exposure=True, log2_fold_change=2.0)
    )
    result = run(data, tmp_path, permutations=99, gradient_columns=["exposure"])
    provenance = {
        "run_id": "11111111-1111-4111-8111-111111111111",
        "dataset": {"version": 1, "files": [{"name": TABLE_NAME, "sha256": "a" * 64}]},
        "code": {"version": "0.1.0", "git_commit": None, "uncommitted_changes": False},
        "environment": {"python": "3.13.0", "platform": "linux", "packages": {"numpy": "2.5.5"}},
        "config": {"group_column": "condition"},
    }
    report = MicrobiomeEngine().render_report(result.model_dump(), data.manifest, provenance)
    assert "## Along a measured quantity" in report
    assert "already holding condition" in report
    assert "Rank correlation with PCo1" in report
    assert "not that it explains it" in report


def test_a_second_grouping_is_measured_beside_the_one_being_compared(tmp_path: Path) -> None:
    """A batch that shifts the community should show its own share, and a label that does not."""
    data = generate_microbiome(SyntheticMicrobiomeConfig(samples=80, taxa=150))
    generator = np.random.default_rng(7)
    batch = generator.integers(0, 3, len(data.metadata))
    counts = data.counts.to_numpy().astype(float)
    # Twenty taxa are read more deeply in the later runs, which is what a batch effect is.
    counts[:, :20] *= np.exp2(batch[:, None] * 0.8)
    shifted = SyntheticMicrobiome(
        manifest=data.manifest,
        counts=pd.DataFrame(
            np.rint(counts).astype(int), index=data.counts.index, columns=data.counts.columns
        ),
        metadata=data.metadata.assign(
            run=[f"run{value}" for value in batch],
            site=generator.choice(["north", "south"], len(data.metadata)),
        ),
        true_effects=data.true_effects,
    )
    result = run(shifted, tmp_path, permutations=499, factor_columns=["run", "site"])

    found = {item.column: item for item in result.factors}
    assert found["run"].levels == 3
    assert found["run"].p_value < 0.01
    assert found["site"].p_value > 0.1
    assert found["run"].r_squared > found["site"].r_squared
    # Both shares are of the same total, which is what lets them be read side by side.
    assert 0 < found["run"].r_squared < result.separation.r_squared
    assert found["run"].adjusted_for == ["condition"]


def test_a_grouping_that_cannot_be_tested_is_refused(tmp_path: Path) -> None:
    data = generate_microbiome(SyntheticMicrobiomeConfig(samples=40, taxa=60))
    with pytest.raises(InvalidInputError, match="no column 'run'"):
        run(data, tmp_path, permutations=99, factor_columns=["run"])

    flat = _with_columns(data, run="one run")
    with pytest.raises(InvalidInputError, match="one level"):
        run(flat, tmp_path, permutations=99, factor_columns=["run"])

    everyone = _with_columns(data, run=list(data.metadata.index))
    with pytest.raises(InvalidInputError, match="identifier rather than a grouping"):
        run(everyone, tmp_path, permutations=99, factor_columns=["run"])


def test_a_factor_cannot_also_be_part_of_the_model_it_is_tested_against() -> None:
    settings: dict[str, object] = {
        "group_column": "condition",
        "first_group": "case",
        "second_group": "control",
    }
    with pytest.raises(ValidationError, match="either a factor to test or part of the model"):
        MicrobiomeConfig.model_validate(settings | {"factor_columns": ["condition"]})
    with pytest.raises(ValidationError, match="either a factor to test or part of the model"):
        MicrobiomeConfig.model_validate(
            settings | {"factor_columns": ["batch"], "categorical_covariates": ["batch"]}
        )


def test_removing_the_sampling_fraction_beats_the_log_ratio_when_a_minority_shifts_one_way(
    tmp_path: Path,
) -> None:
    """A one-sided change moves the log-ratio's own reference, which is what the test fixes."""
    data = generate_microbiome(
        SyntheticMicrobiomeConfig(
            samples=80,
            taxa=150,
            affected_taxa=60,
            log2_fold_change=2.0,
            one_sided=True,
            cohort_seed=60,
        )
    )
    truth = set(data.true_effects)
    ratio = run(data, tmp_path / "clr", permutations=99)
    corrected = run(data, tmp_path / "bc", permutations=99, taxon_test="bias_corrected")

    def called(result: MicrobiomeResult) -> set[str]:
        return {item.taxon_id for item in result.differences if item.q_value < 0.05}

    tested = {item.taxon_id for item in ratio.differences} & truth
    assert len(called(corrected) & tested) > len(called(ratio) & tested)
    assert len(called(corrected) - truth) < len(called(ratio) - truth) / 2
    assert ratio.taxon_test == "clr"
    assert ratio.sampling_fraction_shift is None
    assert corrected.taxon_test == "bias_corrected"
    assert corrected.sampling_fraction_shift is not None
    assert any("sampling fractions were estimated" in item for item in corrected.warnings)
    assert any("sampling fraction" in method for method in corrected.methods)


def test_the_two_taxon_tests_agree_when_the_changes_cancel(tmp_path: Path) -> None:
    """With half the affected taxa rising and half falling there is nothing to correct."""
    data = generate_microbiome(
        SyntheticMicrobiomeConfig(samples=80, taxa=150, affected_taxa=30, cohort_seed=30)
    )
    ratio = run(data, tmp_path / "clr", permutations=99)
    corrected = run(data, tmp_path / "bc", permutations=99, taxon_test="bias_corrected")
    first = {item.taxon_id for item in ratio.differences if item.q_value < 0.05}
    second = {item.taxon_id for item in corrected.differences if item.q_value < 0.05}
    assert len(first & second) >= 0.8 * len(first | second)
    assert abs(corrected.sampling_fraction_shift or 0.0) < 0.5


def test_the_bias_corrected_test_is_refused_where_its_model_does_not_reach() -> None:
    settings: dict[str, object] = {
        "group_column": "condition",
        "first_group": "case",
        "second_group": "control",
        "taxon_test": "bias_corrected",
    }
    with pytest.raises(ValidationError, match="use the centred log-ratio test for a paired"):
        MicrobiomeConfig.model_validate(
            settings | {"design": "paired", "subject_column": "subject_id"}
        )
    # Since decision 194 the sampling fraction is carried per sample, so these do reach.
    MicrobiomeConfig.model_validate(settings | {"additional_groups": ["other"]})
    MicrobiomeConfig.model_validate(settings | {"categorical_covariates": ["batch"]})


def test_the_blanks_find_what_the_kit_put_in_every_sample(tmp_path: Path) -> None:
    """A contaminant present everywhere is invisible to prevalence and plain in the shares."""
    data = generate_microbiome(
        SyntheticMicrobiomeConfig(
            samples=60, taxa=120, blank_samples=6, contaminant_taxa=5, cohort_seed=11
        )
    )
    result = run(data, tmp_path, permutations=99, blank_value="blank")
    assert result.blank_count == 6
    found = {item.taxon_id for item in result.suspected_contaminants}
    assert found == set(data.contaminants)
    for item in result.suspected_contaminants:
        # Present in every sample and every blank, so the prevalence test says nothing...
        assert item.prevalence_score == pytest.approx(1.0)
        # ...while a fifth of a blank's reads against a hundredth of a sample's says plenty.
        assert item.share_ratio > 2
        assert item.blank_share > item.sample_share
    assert any("more abundant, or more often present" in item for item in result.warnings)
    # The blanks are not samples: they are left out of the comparison entirely.
    assert result.sample_count == 60
    assert set(result.groups) == {"case", "control"}


def test_a_contaminant_that_reaches_only_some_samples_is_caught_by_prevalence() -> None:
    """The other half of the screen: present in every blank, in few of the samples."""
    from nexus.engines.microbiome.analysis import contamination

    generator = np.random.default_rng(5)
    taxa = [f"OTU{index:03d}" for index in range(6)]
    samples = pd.DataFrame(generator.integers(50, 200, size=(30, 6)), columns=taxa, index=range(30))
    # Present in 3 of 30 samples, and in all 5 blanks, at a level no larger than the rest.
    samples["OTU000"] = 0
    samples.loc[:2, "OTU000"] = 80
    blanks = pd.DataFrame(
        generator.integers(50, 200, size=(5, 6)), columns=taxa, index=range(100, 105)
    )
    blanks[taxa[1:]] = 0
    scores = contamination(samples, blanks)

    def value(taxon: str, column: str) -> float:
        return float(scores[column].astype(float)[taxon])

    assert value("OTU000", "prevalence_score") < 0.01
    assert value("OTU001", "prevalence_score") == pytest.approx(1.0)
    assert value("OTU000", "blank_prevalence") == pytest.approx(1.0)
    assert value("OTU000", "sample_prevalence") == pytest.approx(0.1)


def _with_shallow_blanks(
    data: SyntheticMicrobiome, seed: int, blanks: int = 6
) -> SyntheticMicrobiome:
    """Blanks holding a few hundred reads spread evenly, which is a clean blank, not a dirty kit.

    The generator writes blanks only beside planted contaminants, so the null is built here.
    """
    generator = np.random.default_rng(seed)
    counts = data.counts
    shares = np.full(counts.shape[1], 1.0 / counts.shape[1])
    depths = generator.integers(200, 1000, blanks)
    rows = np.stack([generator.multinomial(int(depth), shares) for depth in depths])
    index = pd.Index([f"NULL-B{n:04d}" for n in range(blanks)], name=counts.index.name)
    metadata = pd.DataFrame(
        {
            "subject_id": [f"NULL-BLANK{n:04d}" for n in range(blanks)],
            "condition": "blank",
            "read_depth": depths,
        },
        index=index,
    )
    for column in data.metadata.columns:
        if column not in metadata.columns:
            metadata[column] = data.metadata[column].iloc[0]
    declared = data.manifest.study.sample_count
    study = data.manifest.study.model_copy(
        update={"sample_count": None if declared is None else declared + blanks}
    )
    return replace(
        data,
        manifest=data.manifest.model_copy(update={"study": study}),
        counts=pd.concat([counts, pd.DataFrame(rows, index=index, columns=counts.columns)]),
        metadata=pd.concat([data.metadata, metadata[data.metadata.columns]]),
    )


def test_a_screen_that_doubts_most_of_the_table_says_so(tmp_path: Path) -> None:
    """Measured over six cohorts: blanks like these doubt more than 40% of the taxa, where blanks
    drawn from the samples' own community doubt 3-12%. The list is still reported; what the run
    must not do is let it read as contamination."""
    data = generate_microbiome(
        SyntheticMicrobiomeConfig(samples=40, taxa=120, affected_taxa=0, cohort_seed=3)
    )
    result = run(_with_shallow_blanks(data, 3), tmp_path, permutations=99, blank_value="blank")
    assert result.suspected_contaminant_count > 0.25 * 120
    assert any("read too shallowly" in item for item in result.warnings)
    # The list is capped, and the report and the result both say how many there really were.
    assert len(result.suspected_contaminants) < result.suspected_contaminant_count
    assert len(result.suspected_contaminants) == 50


def test_a_blank_value_that_marks_nothing_is_refused(tmp_path: Path) -> None:
    data = generate_microbiome(SyntheticMicrobiomeConfig(samples=40, taxa=60))
    with pytest.raises(InvalidInputError, match="no negative control"):
        run(data, tmp_path, permutations=99, blank_value="blank")


def test_a_blank_cannot_be_one_of_the_groups_being_compared() -> None:
    with pytest.raises(ValidationError, match="cannot also be one of the groups"):
        MicrobiomeConfig.model_validate(
            {
                "group_column": "condition",
                "first_group": "case",
                "second_group": "control",
                "blank_value": "case",
            }
        )


def test_the_concentrations_find_the_kit_without_any_blank(tmp_path: Path) -> None:
    """The frequency method: a fixed mass of kit DNA takes a falling share of a growing one."""
    data = generate_microbiome(
        SyntheticMicrobiomeConfig(
            samples=80,
            taxa=150,
            contaminant_taxa=5,
            measure_concentration=True,
            cohort_seed=5,
        )
    )
    result = run(
        data,
        tmp_path,
        permutations=99,
        concentration_column="dna_concentration",
        blank_value=None,
    )
    assert result.blank_count == 0
    assert result.concentration_column == "dna_concentration"
    found = {item.taxon_id for item in result.concentration_suspects}
    planted = set(data.contaminants)
    # Four of the five planted taxa, and nothing that was not planted: the fifth is abundant in
    # the community as well, which flattens the line the method looks for.
    assert found <= planted
    assert len(found) == 4
    for item in result.concentration_suspects:
        assert item.fitted_slope < 0
        assert item.frequency_score <= 0.1
        assert item.in_samples == 80
    assert any("smaller share of the reads" in item for item in result.warnings)
    flagged = {item.taxon_id for item in result.differences if item.suspected_from_concentration}
    assert flagged == found
    provenance = {
        "run_id": "11111111-1111-4111-8111-111111111111",
        "dataset": {"version": 1, "files": [{"name": TABLE_NAME, "sha256": "a" * 64}]},
        "code": {"version": "0.1.0", "git_commit": None, "uncommitted_changes": False},
        "environment": {"python": "3.13.0", "platform": "linux", "packages": {"numpy": "2.5.5"}},
        "config": {"group_column": "condition"},
    }
    report = MicrobiomeEngine().render_report(result.model_dump(), data.manifest, provenance)
    assert "## What the DNA concentrations say" in report
    assert "asks nothing of the blanks" in report
    for taxon in found:
        assert taxon in report


def test_the_frequency_method_says_nothing_about_a_concentration_that_means_nothing() -> None:
    """Shuffle the concentrations and the evidence goes with them."""
    from nexus.engines.microbiome.analysis import concentration_contamination

    data = generate_microbiome(
        SyntheticMicrobiomeConfig(
            samples=80, taxa=150, contaminant_taxa=5, measure_concentration=True, cohort_seed=5
        )
    )
    real = data.metadata["dna_concentration"]
    scores = concentration_contamination(data.counts, real)
    assert int((scores["frequency_score"] <= 0.1).sum()) == 4
    shuffled = pd.Series(np.random.default_rng(1).permutation(real.to_numpy()), index=real.index)
    assert (
        int((concentration_contamination(data.counts, shuffled)["frequency_score"] <= 0.1).sum())
        == 0
    )
    # A taxon in too few samples is not fitted at all, whatever the concentrations do.
    sparse = concentration_contamination(data.counts, real, minimum_samples=200)
    assert float(sparse["frequency_score"].min()) == 1.0
    assert sparse["fitted_slope"].isna().all()


def test_a_concentration_the_method_cannot_use_is_refused(tmp_path: Path) -> None:
    """No column, no number, or a zero: each says what is wrong rather than fitting nonsense."""
    from nexus.engines.microbiome.analysis import concentration_contamination

    data = generate_microbiome(
        SyntheticMicrobiomeConfig(samples=30, taxa=40, cohort_seed=2, minimum_depth=500)
    )
    with pytest.raises(InvalidInputError, match="no column 'dna_concentration'"):
        run(data, tmp_path, permutations=99, concentration_column="dna_concentration")
    zeroed = _with_columns(data, amount=[0.0] + [1.0] * (len(data.metadata) - 1))
    with pytest.raises(InvalidInputError, match="below the instrument's limit"):
        run(zeroed, tmp_path, permutations=99, concentration_column="amount")
    blank_valued = _with_columns(data, amount=[None] + [1.0] * (len(data.metadata) - 1))
    with pytest.raises(InvalidInputError, match="no number in 'amount'"):
        run(blank_valued, tmp_path, permutations=99, concentration_column="amount")
    with pytest.raises(ValueError, match="every sample"):
        concentration_contamination(data.counts, data.metadata["read_depth"].iloc[:5])
    with pytest.raises(
        ValidationError, match="property of the handling rather than of the community"
    ):
        MicrobiomeConfig.model_validate(
            {
                "group_column": "condition",
                "first_group": "case",
                "second_group": "control",
                "numeric_covariates": ["amount"],
                "concentration_column": "amount",
            }
        )


def _provenance() -> dict[str, object]:
    return {
        "run_id": "11111111-1111-4111-8111-111111111111",
        "dataset": {"version": 1, "files": [{"name": TABLE_NAME, "sha256": "a" * 64}]},
        "code": {"version": "0.1.0", "git_commit": None, "uncommitted_changes": False},
        "environment": {"python": "3.13.0", "platform": "linux", "packages": {"numpy": "2.5.5"}},
        "config": {"group_column": "condition"},
    }


def _two_batches(first: SyntheticMicrobiome, second: SyntheticMicrobiome) -> SyntheticMicrobiome:
    """Two generated cohorts stacked into one dataset, labelled by which run they came from."""
    counts = pd.concat([first.counts, second.counts])
    counts.index = pd.Index(
        [f"run1-{name}" for name in first.counts.index]
        + [f"run2-{name}" for name in second.counts.index],
        name=first.counts.index.name,
    )
    metadata = pd.concat([first.metadata, second.metadata])
    metadata.index = counts.index
    metadata.index.name = first.metadata.index.name
    metadata["batch"] = ["run1"] * len(first.counts) + ["run2"] * len(second.counts)
    metadata["subject_id"] = list(counts.index)
    manifest = first.manifest.model_copy(
        deep=True,
        update={"study": first.manifest.study.model_copy(update={"sample_count": len(counts)})},
    )
    return SyntheticMicrobiome(manifest, counts, metadata, first.true_effects)


def _cohort(seed: int, affected: int) -> SyntheticMicrobiome:
    return generate_microbiome(
        SyntheticMicrobiomeConfig(
            samples=40, taxa=120, cohort_seed=seed, dataset_id="interaction", affected_taxa=affected
        )
    )


def test_an_effect_in_one_batch_only_is_found_as_an_interaction(tmp_path: Path) -> None:
    """The comparison and the factor both pass; what differs is whether they agree."""
    crossed = _two_batches(_cohort(1, 12), _cohort(2, 0))
    result = run(
        crossed,
        tmp_path,
        permutations=499,
        factor_columns=["batch"],
        test_interactions=True,
    )
    factor = result.factors[0]
    assert factor.interaction_p_value is not None
    assert factor.interaction_p_value < 0.05
    assert factor.interaction_r_squared is not None
    assert factor.interaction_r_squared > 0.01
    assert any("not the same difference" in item for item in result.warnings)
    report = MicrobiomeEngine().render_report(result.model_dump(), crossed.manifest, _provenance())
    assert "Interaction p" in report
    assert "whether the difference between the compared groups is the same difference" in report

    # The follow-up finds the effect where it was planted and not where it was not.
    inside = {item.level: item for item in result.within_levels}
    assert set(inside) == {"run1", "run2"}
    assert inside["run1"].q_value < 0.05
    assert inside["run2"].q_value > 0.05
    assert inside["run1"].r_squared > inside["run2"].r_squared
    assert inside["run1"].samples == inside["run1"].first_group_samples + (
        inside["run1"].second_group_samples
    )
    assert "## The comparison inside each level" in report


def test_the_same_effect_in_both_batches_leaves_the_interaction_quiet(tmp_path: Path) -> None:
    """Two cohorts carrying the same planted effect do not disagree about it."""
    agreed = _two_batches(_cohort(1, 12), _cohort(2, 12))
    result = run(
        agreed, tmp_path, permutations=499, factor_columns=["batch"], test_interactions=True
    )
    factor = result.factors[0]
    assert factor.interaction_p_value is not None
    assert factor.interaction_p_value > 0.05
    assert not any("not the same difference" in item for item in result.warnings)
    # No disagreement, so no follow-up: the comparison already describes both runs.
    assert result.within_levels == []
    # Without the setting the question is not asked at all, rather than answered as "no".
    quiet = run(agreed, tmp_path, permutations=99, factor_columns=["batch"])
    assert quiet.factors[0].interaction_p_value is None
    assert "Interaction p" not in MicrobiomeEngine().render_report(
        quiet.model_dump(), agreed.manifest, _provenance()
    )


def _two_factors(seed: int, *, interacting: bool, shift: float = 3.0) -> SyntheticMicrobiome:
    """Site by diet, where fibre raises ten taxa. With `interacting`, only in the north."""
    data = generate_microbiome(
        SyntheticMicrobiomeConfig(samples=96, taxa=120, cohort_seed=seed, affected_taxa=6)
    )
    counts = data.counts.copy()
    metadata = data.metadata.copy()
    site = np.where(np.arange(len(counts)) % 2 == 0, "north", "south")
    diet = np.where((np.arange(len(counts)) // 2) % 2 == 0, "fibre", "none")
    metadata["site"] = site
    metadata["diet"] = diet
    moved = counts.columns[20:30]
    raised = (diet == "fibre") & (site == "north") if interacting else (diet == "fibre")
    block = counts.loc[raised, moved].to_numpy(dtype=float) * shift
    counts.loc[raised, moved] = np.asarray(np.round(block), dtype=counts.to_numpy().dtype)
    return SyntheticMicrobiome(data.manifest, counts, metadata, data.true_effects)


def test_two_factors_that_do_not_act_apart_are_found_crossed(tmp_path: Path) -> None:
    """Fibre raises ten taxa in the north and nowhere else, so site and diet interact."""
    data = _two_factors(1, interacting=True)
    result = run(
        data,
        tmp_path,
        permutations=999,
        factor_columns=["site", "diet"],
        cross_factors=["site*diet"],
    )
    pair = result.crossed_factors[0]
    assert (pair.first, pair.second) == ("site", "diet")
    assert pair.p_value < 0.05
    assert pair.r_squared > 0.01
    assert (pair.cells, pair.filled_cells, pair.smallest_cell) == (4, 4, 24)
    # The crossing is tested on top of both factors' own effects, which are reported beside it.
    assert pair.adjusted_for[-2:] == ["site", "diet"]
    report = MicrobiomeEngine().render_report(result.model_dump(), data.manifest, _provenance())
    assert "## Two factors against each other" in report
    assert "site x diet" in report


def test_the_same_effect_on_both_sites_leaves_the_crossing_quiet(tmp_path: Path) -> None:
    """A diet effect that is the same everywhere is a diet effect, not an interaction."""
    data = _two_factors(1, interacting=False)
    result = run(
        data,
        tmp_path,
        permutations=999,
        factor_columns=["site", "diet"],
        cross_factors=["site*diet"],
    )
    pair = result.crossed_factors[0]
    assert pair.p_value > 0.05
    # The diet itself is found, and more strongly than when only half the samples moved.
    diet = next(item for item in result.factors if item.column == "diet")
    assert diet.p_value < 0.05
    assert diet.r_squared > pair.r_squared
    # Without the setting the question is not asked at all.
    quiet = run(data, tmp_path, permutations=99, factor_columns=["site", "diet"])
    assert quiet.crossed_factors == []
    assert "Two factors against each other" not in MicrobiomeEngine().render_report(
        quiet.model_dump(), data.manifest, _provenance()
    )


def test_two_factors_that_vary_together_cannot_be_crossed(tmp_path: Path) -> None:
    """Every north sample is a fibre sample: there is no combination left to compare."""
    data = _two_factors(1, interacting=False)
    data.metadata["diet"] = np.where(data.metadata["site"] == "north", "fibre", "none")
    with pytest.raises(InvalidInputError, match="vary together"):
        run(
            data,
            tmp_path,
            permutations=99,
            factor_columns=["site", "diet"],
            cross_factors=["site*diet"],
        )


@pytest.mark.parametrize(
    ("pair", "message"),
    [
        ("site", "pair of columns"),
        ("site*site", "pair of columns"),
        ("site*where", "not one of them"),
    ],
)
def test_a_crossing_is_refused_before_it_is_run(pair: str, message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        MicrobiomeConfig.model_validate(
            {
                "group_column": "condition",
                "first_group": "case",
                "second_group": "control",
                "factor_columns": ["site", "diet"],
                "cross_factors": [pair],
            }
        )


def _gower_spread(distances: NDArray[np.float64], members: NDArray[np.int64]) -> float:
    """The mean distance to a group's centre, straight from the dissimilarities.

    Gower's identity: the squared distance from a sample to its group's centroid is the mean
    of its squared dissimilarities to the group less half the group's mean squared
    dissimilarity. It needs no eigenvectors, so it is an independent check of the layout the
    dispersion test builds — and it is the full space, imaginary axes included.
    """
    block = distances[np.ix_(members, members)] ** 2
    squared = block.mean(axis=1) - block.sum() / (2 * len(members) ** 2)
    return float(np.sqrt(np.abs(squared)).mean())


def test_keeping_the_imaginary_axes_matches_the_identity_that_needs_no_axes() -> None:
    """Bray-Curtis is not a Euclidean distance: part of it sits on negative eigenvalues."""
    generator = np.random.default_rng(3)
    counts = generator.poisson(8, size=(40, 30)).astype(float)
    counts[:20, :5] *= 4
    shares = counts / counts.sum(axis=1, keepdims=True)
    distances = squareform(pdist(shares, metric="braycurtis"))
    groups = np.asarray([0] * 20 + [1] * 20, dtype=np.int64)
    by_hand = [_gower_spread(distances, np.flatnonzero(groups == level)) for level in (0, 1)]

    _, _, kept, negative, _ = dispersion(distances, groups, 99, 0, keep_negative=True)
    assert negative == pytest.approx(0.052, abs=0.001)
    assert list(kept) == pytest.approx(by_hand, abs=1e-9)

    # The real axes alone overstate the spread, because the imaginary part is subtracted.
    _, _, real_only, *_ = dispersion(distances, groups, 99, 0, keep_negative=False)
    assert all(real > full for real, full in zip(real_only, kept, strict=True))


def test_a_euclidean_dissimilarity_is_the_same_measurement_either_way() -> None:
    generator = np.random.default_rng(5)
    points = generator.normal(0.0, 1.0, (30, 4))
    distances = squareform(pdist(points))
    groups = np.asarray([0] * 15 + [1] * 15, dtype=np.int64)
    real = dispersion(distances, groups, 99, 0, keep_negative=False)
    both = dispersion(distances, groups, 99, 0, keep_negative=True)
    assert both[3] == 0.0
    assert both[0] == pytest.approx(real[0])
    assert list(both[2]) == pytest.approx(list(real[2]))


def test_the_run_says_which_axes_the_spread_was_measured_over(tmp_path: Path) -> None:
    data = generate_microbiome(SyntheticMicrobiomeConfig(samples=40, taxa=80))
    real = run(data, tmp_path, permutations=99)
    assert real.dispersion is not None
    assert real.dispersion.keeps_negative is False
    assert real.dispersion.negative_share > 0  # Bray-Curtis, so there is an imaginary part
    assert "over the real axes" in real.dispersion.test

    both = run(data, tmp_path, permutations=99, dispersion_space="with_negative")
    assert both.dispersion is not None
    assert both.dispersion.keeps_negative is True
    assert "real and imaginary axes both" in both.dispersion.test
    assert both.dispersion.negative_share == pytest.approx(real.dispersion.negative_share)
    # The same dissimilarities, measured differently: the spread is smaller in the full space.
    for group, value in both.dispersion.group_spread.items():
        assert value < real.dispersion.group_spread[group]


def _with_lineages(data: SyntheticMicrobiome, species_per_genus: int = 3) -> SyntheticMicrobiome:
    """Rename the generated taxa as lineages, several species to each genus."""
    counts = data.counts.copy()
    names = []
    for index, _ in enumerate(counts.columns):
        genus = index // species_per_genus
        names.append(
            f"sk__Bacteria;p__Firmicutes;f__Family{genus // 4};g__Genus{genus};s__species{index}"
        )
    counts.columns = pd.Index(names, name=counts.columns.name)
    effects = {
        names[list(data.counts.columns).index(taxon)]: value
        for taxon, value in data.true_effects.items()
    }
    return SyntheticMicrobiome(data.manifest, counts, data.metadata, effects)


def test_a_run_summed_to_a_genus_measures_genera(tmp_path: Path) -> None:
    """The planted species sit in known genera, and the summed run finds those genera."""
    data = _with_lineages(
        generate_microbiome(SyntheticMicrobiomeConfig(samples=60, taxa=90, affected_taxa=6))
    )
    result = run(data, tmp_path, permutations=199, aggregate_rank="genus")
    assert result.rank_summary is not None
    assert (result.rank_summary.taxa_before, result.rank_summary.taxa_after) == (90, 30)
    assert result.rank_summary.unplaced_taxa == 0
    assert result.taxon_count == 30

    planted = {name.split("g__")[1].split(";")[0] for name in data.true_effects}
    found = {item.taxon_id for item in result.differences if item.q_value < 0.05}
    assert found <= planted  # nothing else is claimed
    assert found  # and the planted genera are not all lost in the summing
    report = MicrobiomeEngine().render_report(result.model_dump(), data.manifest, _provenance())
    assert "## Summed to genus" in report
    assert "90 taxa in the table were summed to 30 genus groups" in report


def test_summing_keeps_every_read_and_says_what_it_could_not_place(tmp_path: Path) -> None:
    data = _with_lineages(
        generate_microbiome(SyntheticMicrobiomeConfig(samples=40, taxa=60, affected_taxa=4))
    )
    # Three taxa the reference could not name below the family.
    names = list(data.counts.columns)
    for index in (0, 1, 2):
        # Distinct names, as a real table has, but none of them named at the genus.
        names[index] = f"sk__Bacteria;p__Firmicutes;f__Family9;g__;s__unknown{index}"
    data.counts.columns = pd.Index(names, name=data.counts.columns.name)
    result = run(data, tmp_path, permutations=99, aggregate_rank="genus")
    assert result.rank_summary is not None
    assert result.rank_summary.unplaced_taxa == 3
    assert result.rank_summary.unplaced_groups == ["unplaced Family9 (genus)"]
    assert result.rank_summary.unplaced_share > 0
    report = MicrobiomeEngine().render_report(result.model_dump(), data.manifest, _provenance())
    assert "unplaced Family9 (genus)" in report


def test_a_table_of_plain_names_cannot_be_summed_to_a_rank(tmp_path: Path) -> None:
    data = generate_microbiome(SyntheticMicrobiomeConfig(samples=20, taxa=20))
    with pytest.raises(InvalidInputError, match="not lineages"):
        run(data, tmp_path, permutations=99, aggregate_rank="genus")


def test_the_monte_carlo_test_recovers_the_affected_taxa(tmp_path: Path) -> None:
    """Deeply sequenced samples leave little counting uncertainty, so the draws agree."""
    data = generate_microbiome(
        SyntheticMicrobiomeConfig(samples=80, taxa=150, minimum_depth=20_000, maximum_depth=50_000)
    )
    result = run(data, tmp_path, permutations=99, taxon_test="monte_carlo", monte_carlo_draws=32)
    assert result.taxon_test == "monte_carlo"
    assert result.monte_carlo_draws == 32
    significant = {item.taxon_id for item in result.differences if item.q_value < 0.05}
    assert set(data.true_effects) <= significant
    # Every taxon carries how much the answer moved between draws, and at this depth that is
    # a small fraction of a log2 unit.
    spreads = [item.draw_spread for item in result.differences]
    assert all(spread is not None for spread in spreads)
    assert np.median([spread for spread in spreads if spread is not None]) < 0.5


def test_the_monte_carlo_test_is_more_cautious_than_the_plain_one(tmp_path: Path) -> None:
    """At 150-400 reads a sample the drawn compositions disagree, and the test says so."""
    shallow = SyntheticMicrobiomeConfig(
        samples=60, taxa=150, affected_taxa=10, minimum_depth=150, maximum_depth=400
    )
    data = generate_microbiome(shallow)
    plain = run(data, tmp_path / "plain", permutations=99, minimum_depth=100)
    drawn = run(
        data,
        tmp_path / "drawn",
        permutations=99,
        minimum_depth=100,
        taxon_test="monte_carlo",
        monte_carlo_draws=32,
    )
    called_plain = {item.taxon_id for item in plain.differences if item.q_value < 0.05}
    called_drawn = {item.taxon_id for item in drawn.differences if item.q_value < 0.05}
    # Nothing new appears: the draws only ever take findings away.
    assert called_drawn <= called_plain
    assert len(called_drawn) < len(called_plain)
    deep = generate_microbiome(
        SyntheticMicrobiomeConfig(
            samples=60, taxa=150, affected_taxa=10, minimum_depth=20_000, maximum_depth=50_000
        )
    )
    deeper = run(
        deep, tmp_path / "deep", permutations=99, taxon_test="monte_carlo", monte_carlo_draws=32
    )
    shallow_spread = np.median(
        [item.draw_spread for item in drawn.differences if item.draw_spread is not None]
    )
    deep_spread = np.median(
        [item.draw_spread for item in deeper.differences if item.draw_spread is not None]
    )
    assert shallow_spread > 1.5 * deep_spread


def test_the_monte_carlo_test_says_it_pooled_a_subject_samples(tmp_path: Path) -> None:
    """Several samples of one person are reads of one community, so they are added up."""
    data = generate_microbiome(
        SyntheticMicrobiomeConfig(samples=48, taxa=80, samples_per_subject=3)
    )
    result = run(
        data,
        tmp_path,
        permutations=99,
        subject_column="subject_id",
        taxon_test="monte_carlo",
        monte_carlo_draws=16,
    )
    assert any("pools each subject" in warning for warning in result.warnings)


def test_the_monte_carlo_test_refuses_a_design_it_cannot_run() -> None:
    """Groups of subjects, with covariates if there are any; a paired design is not one."""
    with pytest.raises(ValidationError, match="use clr for a paired design"):
        MicrobiomeConfig.model_validate(
            {
                "group_column": "condition",
                "first_group": "case",
                "second_group": "control",
                "subject_column": "subject_id",
                "taxon_test": "monte_carlo",
                "design": "paired",
            }
        )
    # A covariate is allowed, because the model is fitted inside every draw.
    MicrobiomeConfig.model_validate(
        {
            "group_column": "condition",
            "first_group": "case",
            "second_group": "control",
            "taxon_test": "monte_carlo",
            "numeric_covariates": ["age"],
        }
    )
    # So are more groups, which ask whether the groups differ at all inside every draw.
    MicrobiomeConfig.model_validate(
        {
            "group_column": "condition",
            "first_group": "case",
            "second_group": "control",
            "additional_groups": ["recovered"],
            "taxon_test": "monte_carlo",
        }
    )


def test_the_draws_are_seeded_and_the_tables_have_to_match() -> None:
    """A run repeated on the same table gives the same answer, and asks for the same taxa."""
    generator = np.random.default_rng(3)
    first = frame(generator.poisson(40, size=(6, 5)).tolist())
    second = frame(generator.poisson(40, size=(6, 5)).tolist())
    once = monte_carlo_clr(first, second, draws=16, seed=7)
    again = monte_carlo_clr(first, second, draws=16, seed=7)
    pd.testing.assert_frame_equal(once, again)
    differently = monte_carlo_clr(first, second, draws=16, seed=8)
    assert not np.allclose(once["p_value"], differently["p_value"])
    with pytest.raises(ValueError, match="same taxa in the same order"):
        monte_carlo_clr(first, second[list(reversed(second.columns))], draws=4)


def test_the_report_says_the_comparison_ran_over_draws(tmp_path: Path) -> None:
    """A reader has to be told the p-value is a median over drawn compositions."""
    data = generate_microbiome(SyntheticMicrobiomeConfig(samples=30, taxa=40))
    result = run(data, tmp_path, permutations=99, taxon_test="monte_carlo", monte_carlo_draws=16)
    provenance = {
        "run_id": "11111111-1111-4111-8111-111111111111",
        "dataset": {"version": 1, "files": [{"name": TABLE_NAME, "sha256": "a" * 64}]},
        "code": {"version": "0.1.0", "git_commit": None, "uncommitted_changes": False},
        "environment": {"python": "3.13.0", "platform": "linux", "packages": {"numpy": "2.5.5"}},
        "config": {"group_column": "condition"},
    }
    report = MicrobiomeEngine().render_report(result.model_dump(), data.manifest, provenance)
    assert "16 compositions drawn from each sample's own counts" in report
    assert "median p-value" in report
    assert "less powerful" in report


def test_the_separation_holds_as_the_cohort_grows_where_a_p_value_does_not() -> None:
    """ALDEx2's effect size answers how far apart, not how sure, so samples do not inflate it."""
    measured = {}
    for samples in (20, 200):
        data = generate_microbiome(
            SyntheticMicrobiomeConfig(
                samples=samples,
                taxa=120,
                affected_taxa=8,
                log2_fold_change=2.0,
                minimum_depth=5000,
                maximum_depth=20_000,
            )
        )
        table = data.counts
        groups = data.metadata.loc[table.index, "condition"]
        names = sorted(groups.unique())
        result = monte_carlo_clr(
            table[groups == names[0]], table[groups == names[1]], draws=32, seed=0
        )
        planted = list(data.true_effects)
        measured[samples] = (
            float(np.median(result.loc[planted, "p_value"])),
            float(np.median(np.abs(result.loc[planted, "sample_separation"]))),
            float(
                np.median(
                    np.abs(
                        result.loc[[t for t in result.index if t not in planted]][
                            "sample_separation"
                        ]
                    )
                )
            ),
        )
    small, large = measured[20], measured[200]
    # Ten times the samples drives the p-value down by orders of magnitude.
    assert large[0] < small[0] / 1000
    # The separation of the same planted change stays where it was.
    assert 1.0 < small[1] < 2.5
    assert abs(large[1] - small[1]) < 0.5
    # Taxa that did not change sit near zero, and nearer it as the cohort grows: with ten
    # samples a group the random pairing inside each draw is itself noisy.
    assert small[2] < 0.8
    assert large[2] < small[2] / 1.5


def test_the_separation_is_not_reported_by_the_other_taxon_tests() -> None:
    """It is a statistic of the draws, so a single transform has nothing to report."""
    generator = np.random.default_rng(5)
    first = frame(generator.poisson(60, size=(8, 6)).tolist())
    second = frame(generator.poisson(60, size=(8, 6)).tolist())
    assert "sample_separation" in monte_carlo_clr(first, second, draws=8).columns
    assert "sample_separation" not in welch(first, second).columns


def test_the_drawn_test_adjusts_inside_the_draws(tmp_path: Path) -> None:
    """A batch the groups are unbalanced in is removed, and the draws are still drawn."""
    data = confounded(11)
    batch_driven = set(data.true_effects)

    plain = run(
        data, tmp_path / "plain", permutations=99, taxon_test="monte_carlo", monte_carlo_draws=24
    )
    unadjusted = {item.taxon_id for item in plain.differences if item.q_value < 0.05}
    # Nothing differs between the conditions here, so whatever it finds comes from the batch.
    assert unadjusted & batch_driven

    adjusted = run(
        data,
        tmp_path / "adjusted",
        permutations=99,
        taxon_test="monte_carlo",
        monte_carlo_draws=24,
        categorical_covariates=["batch"],
    )
    kept = {item.taxon_id for item in adjusted.differences if item.q_value < 0.05}
    assert kept & batch_driven == set()
    assert adjusted.adjusted_for == ["batch"]
    # The spread across draws is still reported, because the draws still happened.
    assert all(item.draw_spread is not None for item in adjusted.differences)
    # The separation pairs samples across the groups, which the adjustment makes meaningless.
    assert all(item.sample_separation is None for item in adjusted.differences)


def test_a_real_difference_survives_the_adjusted_draws(tmp_path: Path) -> None:
    """Adjusting for a covariate that is balanced takes nothing real away."""
    data = generate_microbiome(
        SyntheticMicrobiomeConfig(samples=80, taxa=120, minimum_depth=20_000, maximum_depth=50_000)
    )
    generator = np.random.default_rng(2)
    metadata = data.metadata.copy()
    metadata["age"] = generator.normal(50, 12, len(metadata)).round(1)
    cohort = SyntheticMicrobiome(
        manifest=data.manifest,
        counts=data.counts,
        metadata=metadata,
        true_effects=data.true_effects,
    )
    result = run(
        cohort,
        tmp_path,
        permutations=99,
        taxon_test="monte_carlo",
        monte_carlo_draws=24,
        numeric_covariates=["age"],
    )
    found = {item.taxon_id for item in result.differences if item.q_value < 0.05}
    planted = set(data.true_effects)
    # Not every one: the draws cost power, which is the trade decision 166 measured. What
    # matters is that the adjustment does not take the planted taxa away wholesale.
    assert len(found & planted) >= len(planted) - 2
    assert len(found - planted) <= 2


def test_the_separation_carries_a_span_that_says_how_firm_it_is() -> None:
    """In a small cohort the separation's span dwarfs the separation, and it should say so."""
    rng = np.random.default_rng(7)
    taxa, planted = 40, 6
    names = [f"taxon_{index:03d}" for index in range(taxa)]
    base = rng.dirichlet(np.full(taxa, 0.6))
    lifted = base.copy()
    lifted[:planted] *= 2.0
    lifted /= lifted.sum()

    def cohort(per_group: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
        generator = np.random.default_rng(seed)
        drawn = []
        for share in (base, lifted):
            rows = []
            for _ in range(per_group):
                person = generator.dirichlet(share * 60)
                rows.append(generator.multinomial(int(generator.integers(8_000, 20_000)), person))
            drawn.append(pd.DataFrame(rows, columns=names))
        return drawn[0], drawn[1]

    measured = {}
    for per_group in (10, 80):
        first, second = cohort(per_group, 11 + per_group)
        table = monte_carlo_clr(first, second, draws=64, seed=3)
        rows = table.iloc[:planted]
        measured[per_group] = (
            float(rows["sample_separation"].median()),
            float((rows["separation_high"] - rows["separation_low"]).median()),
            float(rows["p_value"].median()),
        )

    small_separation, small_span, small_p = measured[10]
    large_separation, large_span, large_p = measured[80]
    assert small_span > small_separation, "ten samples a group cannot pin this number down"
    assert large_span < small_span / 2, "the span is the part that shrinks with samples"
    assert large_p < small_p / 100, "the p-value moves orders of magnitude over the same data"
    # ...while the separation itself stays in the same place, which is the point of it.
    assert abs(large_separation - small_separation) < 0.6
    assert table["separation_low"].le(table["sample_separation"]).all()
    assert table["separation_high"].ge(table["sample_separation"]).all()


def _multi_group_cohort(
    per_group: int, depth: tuple[int, int], seed: int, lift: float
) -> list[pd.DataFrame]:
    """Four groups; the last one carries the planted taxa, where lift is not one."""
    taxa, planted, groups = 80, 8, 4
    names = [f"taxon_{index:03d}" for index in range(taxa)]
    base = np.random.default_rng(5).dirichlet(np.full(taxa, 0.6))
    generator = np.random.default_rng(seed)
    frames = []
    for index in range(groups):
        share = base.copy()
        if lift != 1.0 and index == groups - 1:
            share[:planted] *= lift
        share /= share.sum()
        rows = [
            generator.multinomial(int(generator.integers(*depth)), generator.dirichlet(share * 80))
            for _ in range(per_group)
        ]
        frames.append(pd.DataFrame(rows, columns=names))
    return frames


def _plain_one_way(frames: list[pd.DataFrame]) -> pd.DataFrame:
    joined = pd.concat(frames, keys=range(len(frames)))
    transformed = centred_log_ratio(joined)
    per_group = [pd.DataFrame(transformed.loc[index]) for index in range(len(frames))]
    return one_way(per_group)


def test_the_drawn_one_way_test_is_the_cautious_one_at_shallow_depth() -> None:
    """Over several groups the drawn test behaves as it does over two: insurance, not a fix."""
    planted = {f"taxon_{index:03d}" for index in range(8)}
    recovered = {}
    for depth, label in (((20_000, 50_000), "deep"), ((150, 400), "shallow")):
        drawn_found = plain_found = 0
        for repeat in range(3):
            frames = _multi_group_cohort(20, depth, 100 + repeat, 2.5)
            drawn = monte_carlo_one_way(frames, draws=32, seed=repeat)
            plain = _plain_one_way(frames)
            drawn_called = set(drawn.index[drawn["q_value"] < 0.05])
            plain_called = set(plain.index[plain["q_value"] < 0.05])
            assert not drawn_called - plain_called, "the drawn test calls a subset, as over two"
            # Raising eight taxa pushes the rest down, so the odd extra hit is real.
            assert len(drawn_called - planted) <= 1
            drawn_found += len(drawn_called & planted)
            plain_found += len(plain_called & planted)
        recovered[label] = (drawn_found, plain_found)
    deep_drawn, deep_plain = recovered["deep"]
    shallow_drawn, shallow_plain = recovered["shallow"]
    # Measured on these cohorts: 9 of the plain test's 12 when read deeply, 1 of its 11 when
    # read shallowly. The draws cost something either way and almost everything at 150 reads.
    assert deep_drawn >= deep_plain * 0.6, "read deeply the draws cost a little"
    assert shallow_drawn < shallow_plain / 4, "read shallowly they cost nearly all of it"


def test_the_drawn_one_way_test_calls_nothing_where_the_groups_are_alike() -> None:
    for repeat in range(3):
        frames = _multi_group_cohort(20, (500, 1500), 400 + repeat, 1.0)
        drawn = monte_carlo_one_way(frames, draws=32, seed=repeat)
        assert int((drawn["q_value"] < 0.05).sum()) == 0
        # The spread of the explained share is what a reader has in place of draw_spread.
        assert drawn["explained_spread"].notna().all()
        assert "sample_separation" not in drawn.columns


def test_the_drawn_one_way_test_needs_three_groups() -> None:
    frames = _multi_group_cohort(6, (5_000, 6_000), 9, 1.0)
    with pytest.raises(ValueError, match="at least three groups"):
        monte_carlo_one_way(frames[:2], draws=4)


def test_the_engine_runs_the_drawn_test_over_three_groups(tmp_path: Path) -> None:
    """Three groups and drawn compositions together, end to end through the engine."""
    data = generate_microbiome(SyntheticMicrobiomeConfig(samples=90, taxa=80, cohort_seed=21))
    result = run(
        three_labelled(data, split_controls=True),
        tmp_path,
        permutations=99,
        first_group="case",
        second_group="control_a",
        additional_groups=["control_b"],
        taxon_test="monte_carlo",
        monte_carlo_draws=24,
    )
    assert result.groups == ["case", "control_a", "control_b"]
    found = [item for item in result.differences if item.q_value < 0.05]
    assert found, "the case arm really differs, and the drawn test should still see it"
    # The one-way answer: an F and a share of variance, not a difference between two means.
    assert all(item.statistic is not None for item in found)
    assert all(item.explained_spread is not None for item in found)
    # No pairing across groups, so no separation: with three groups there is no one pairing.
    assert all(item.sample_separation is None for item in result.differences)


def test_the_drawn_follow_up_is_as_cautious_as_the_test_it_follows() -> None:
    """A drawn omnibus followed by a plain pairwise test would give the caution straight back."""
    frames = _multi_group_cohort(20, (150, 400), 77, 2.5)
    names = ["one", "two", "three", "four"]
    by_count = dict(zip(names, frames, strict=True))
    followed = [f"taxon_{index:03d}" for index in range(8)]

    drawn = monte_carlo_pairwise(by_count, followed, draws=32, seed=1)
    joined = pd.concat(frames, keys=names)
    transformed = centred_log_ratio(joined)
    plain = pairwise({name: pd.DataFrame(transformed.loc[name]) for name in names}, followed)

    assert set(drawn["taxon_id"]) == set(followed)
    assert len(drawn) == len(plain), "every pair of every followed taxon, as before"
    drawn_called = int((drawn["q_value"] < 0.05).sum())
    plain_called = int((plain["q_value"] < 0.05).sum())
    assert drawn_called < plain_called, "read at 150 reads the draws should cost findings"
    # Where the plain test is sure of a pair, the draws agree about which way it goes; a pair
    # that barely differs can read either way in the median of the draws, which is the point.
    together = drawn.merge(
        plain, on=["taxon_id", "first_group", "second_group"], suffixes=("", "_plain")
    )
    sure = together[together["q_value_plain"] < 0.05]
    assert not sure.empty
    assert (np.sign(sure["difference"]) == np.sign(sure["difference_plain"])).all()


def test_the_engine_follows_a_drawn_omnibus_with_a_drawn_pairwise_test(tmp_path: Path) -> None:
    data = generate_microbiome(SyntheticMicrobiomeConfig(samples=90, taxa=80, cohort_seed=21))
    result = run(
        three_labelled(data, split_controls=True),
        tmp_path,
        permutations=99,
        first_group="case",
        second_group="control_a",
        additional_groups=["control_b"],
        taxon_test="monte_carlo",
        monte_carlo_draws=16,
        post_hoc=True,
    )
    assert result.pairwise, "the follow-up still runs after a drawn omnibus"
    pairs = {(item.first_group, item.second_group) for item in result.pairwise}
    assert ("case", "control_a") in pairs


def test_the_drawn_test_calls_the_same_taxa_with_a_fraction_of_the_draws() -> None:
    """128 draws is the default; the cohorts here would be answered the same by 16."""
    taxa, planted = 100, 10
    names = [f"taxon_{index:03d}" for index in range(taxa)]
    base = np.random.default_rng(5).dirichlet(np.full(taxa, 0.6))
    lifted = base.copy()
    lifted[:planted] *= 2.5
    lifted /= lifted.sum()
    generator = np.random.default_rng(42)
    frames = []
    for share in (base, lifted):
        rows = [
            generator.multinomial(
                int(generator.integers(5_000, 20_000)), generator.dirichlet(share * 80)
            )
            for _ in range(25)
        ]
        frames.append(pd.DataFrame(rows, columns=names))

    called = {
        draws: set(
            monte_carlo_clr(frames[0], frames[1], draws=draws, seed=0).pipe(
                lambda table: table.index[table["q_value"] < 0.05]
            )
        )
        for draws in (16, 128)
    }
    assert called[16], "the planted taxa are found"
    assert called[16] == called[128]


def test_the_bias_corrected_difference_is_in_log2_counts(tmp_path: Path) -> None:
    """A log of a log is still monotone, so nothing failed — only every difference reported
    was about five times too small, and that is the number a reader acts on."""
    data = generate_microbiome(
        SyntheticMicrobiomeConfig(samples=60, taxa=120, affected_taxa=20, cohort_seed=41)
    )
    ratio = run(data, tmp_path / "clr", permutations=99)
    corrected = run(data, tmp_path / "bc", permutations=99, taxon_test="bias_corrected")
    planted = set(data.true_effects)

    def sizes(result: MicrobiomeResult) -> float:
        return float(
            np.median(
                [abs(item.difference) for item in result.differences if item.taxon_id in planted]
            )
        )

    # Both report log2 of something per taxon, so they belong within a factor of two of each
    # other. Taking the log twice made the bias-corrected one about five times smaller.
    assert 0.5 < sizes(corrected) / sizes(ratio) < 2.0


def test_the_bias_corrected_test_adjusts_for_an_unbalanced_batch(tmp_path: Path) -> None:
    """The sampling fraction as a term of the model, which is what makes covariates reachable."""
    data = confounded(11)
    batch_driven = set(data.true_effects)

    plain = run(data, tmp_path / "plain", permutations=99, taxon_test="bias_corrected")
    found = {item.taxon_id for item in plain.differences if item.q_value < 0.05}
    # Nothing differs between the conditions here, so what it calls it has got from the batch.
    assert found & batch_driven
    assert plain.sampling_fraction_spread is None

    adjusted = run(
        data,
        tmp_path / "adjusted",
        permutations=99,
        taxon_test="bias_corrected",
        categorical_covariates=["batch"],
    )
    kept = {item.taxon_id for item in adjusted.differences if item.q_value < 0.05}
    assert kept & batch_driven == set()
    assert adjusted.adjusted_for == ["batch"]
    # One fraction per sample now, and the run says how far apart they were.
    assert adjusted.sampling_fraction_spread is not None
    assert adjusted.sampling_fraction_spread > 0.0
    assert len(adjusted.sampling_fraction_by_sample) == adjusted.sample_count
    drawn = {figure.key for figure in figures_for("microbiome_profile", adjusted.model_dump())}
    assert "sampling_fraction" in drawn
    assert "sampling_fraction" not in {
        figure.key for figure in figures_for("microbiome_profile", plain.model_dump())
    }


def test_the_bias_corrected_test_reaches_more_than_two_groups(tmp_path: Path) -> None:
    """Over three groups there is no difference to take a median of, so each sample carries one."""
    data = generate_microbiome(
        SyntheticMicrobiomeConfig(samples=90, taxa=150, affected_taxa=0, cohort_seed=12)
    )
    result = run(
        three_labelled(data, split_controls=False),
        tmp_path,
        permutations=99,
        taxon_test="bias_corrected",
        first_group="one",
        second_group="two",
        additional_groups=["three"],
    )
    # Three arbitrary thirds of one population: nothing should come out.
    assert [item for item in result.differences if item.q_value < 0.05] == []
    assert result.sampling_fraction_spread is not None
    # The omnibus question was asked, not the pair's.
    assert all(item.statistic is not None for item in result.differences)


def _lifted_majority(per_group: int, seed: int, lift: float) -> list[pd.DataFrame]:
    """Four groups, with the three commonest taxa raised in the last one. A quarter of the
    reads move, which is where compositionality is worst."""
    taxa, planted = 80, 3
    names = [f"taxon_{index:03d}" for index in range(taxa)]
    base = np.sort(np.random.default_rng(5).dirichlet(np.full(taxa, 0.6)))[::-1]
    generator = np.random.default_rng(seed)
    frames = []
    for index in range(4):
        share = base.copy()
        if index == 3:
            share[:planted] *= lift
        share /= share.sum()
        frames.append(
            pd.DataFrame(
                [
                    generator.multinomial(
                        int(generator.integers(20_000, 50_000)), generator.dirichlet(share * 80)
                    )
                    for _ in range(per_group)
                ],
                columns=names,
            )
        )
    return frames


def test_the_per_sample_fraction_is_not_a_cure_for_compositionality() -> None:
    """What the fraction buys is designs, not accuracy. Where a quarter of the reads move both
    tests call taxa that never changed, and claiming otherwise is the easy mistake here."""
    for seed in range(3):
        frames = _lifted_majority(per_group=20, seed=seed, lift=6.0)
        corrected, fractions = bias_corrected_one_way(frames)
        ratio = _plain_one_way(frames)
        wrong = {
            name: int(
                sum(
                    1 for taxon in table.index[table["q_value"] < 0.05] if int(str(taxon)[-3:]) >= 3
                )
            )
            for name, table in (("corrected", corrected), ("ratio", ratio))
        }
        assert wrong["corrected"] > 5
        assert wrong["ratio"] > 5
        # The group that moved is where the fractions differ, which the run reports.
        moved = float(fractions[60:].mean() - fractions[:60].mean())
        assert moved < -0.5


def test_a_samples_fraction_is_the_scale_it_was_read_at() -> None:
    """Multiply one sample's counts and its fraction rises by the same log2 amount."""
    frames = _lifted_majority(per_group=10, seed=0, lift=1.0)
    counts = pd.concat(frames, ignore_index=True)
    before = sampling_fractions(counts)
    deeper = counts.copy()
    deeper.iloc[3] = deeper.iloc[3] * 4
    after = sampling_fractions(deeper)

    # Not quite 2: the cohort it is measured against holds this sample too, so one of forty
    # samples moving drags the reference with it. A larger cohort recovers the whole amount.
    assert float(after.iloc[3] - before.iloc[3]) == pytest.approx(1.86, abs=0.05)
    # Nobody else moves much, because each sample's fraction is its own.
    others = [index for index in range(len(counts)) if index != 3]
    assert float(np.abs(after.iloc[others].to_numpy() - before.iloc[others].to_numpy()).max()) < 0.2

    wide = pd.concat([*_lifted_majority(per_group=40, seed=1, lift=1.0)], ignore_index=True)
    deeper_wide = wide.copy()
    deeper_wide.iloc[3] = deeper_wide.iloc[3] * 4
    moved = float((sampling_fractions(deeper_wide) - sampling_fractions(wide)).iloc[3])
    assert moved == pytest.approx(2.0, abs=0.05)


def _covariate_cohort(
    seed: int,
    *,
    share_one: float,
    share_two: float,
    shift: float = 2.0,
    spread: tuple[float, float] = (1.0, 1.0),
    per_group: int = 30,
    taxa: int = 60,
) -> tuple[NDArray[np.float64], NDArray[np.int64], NDArray[np.int64]]:
    """Two groups, a covariate held by different shares of each, and the covariate moving where a
    sample sits rather than how spread it is. Returns the distances, the groups and the covariate.
    """
    generator = np.random.default_rng(seed)
    groups, covariate, rows = [], [], []
    base = generator.normal(4.0, 1.0, taxa)
    moved = base + shift * generator.normal(0.0, 1.0, taxa)
    for group, share in ((0, share_one), (1, share_two)):
        for _ in range(per_group):
            marked = generator.random() < share
            centre = moved if marked else base
            row = np.exp(centre + generator.normal(0.0, spread[group], taxa))
            rows.append(generator.poisson(row / row.sum() * 20000))
            groups.append(group)
            covariate.append(int(marked))
    counts = pd.DataFrame(rows, columns=[f"t{index}" for index in range(taxa)])
    return bray_curtis(counts), np.asarray(groups), np.asarray(covariate)


def test_an_unbalanced_covariate_is_read_as_spread_until_it_is_held_still() -> None:
    free, held = [], []
    for seed in range(1, 21):
        distances, groups, covariate = _covariate_cohort(seed, share_one=0.95, share_two=0.05)
        free.append(dispersion(distances, groups, 199, seed)[1])
        held.append(
            dispersion(distances, groups, 199, seed, strata=covariate, cell_centres=True)[1]
        )
    # Nothing is planted in either: the covariate moves where samples sit, and a free draw reads
    # that as spread. Measured 9 of 40 against 2 of 40 over twice as many cohorts.
    assert sum(value < 0.05 for value in free) >= 3
    assert sum(value < 0.05 for value in held) <= 1


def test_holding_a_balanced_covariate_still_does_not_cost_the_spread_test() -> None:
    free, held = [], []
    for seed in range(1, 13):
        distances, groups, covariate = _covariate_cohort(
            seed, share_one=0.5, share_two=0.5, spread=(0.88, 1.12)
        )
        free.append(dispersion(distances, groups, 199, seed)[1])
        held.append(
            dispersion(distances, groups, 199, seed, strata=covariate, cell_centres=True)[1]
        )
    called_free = sum(value < 0.05 for value in free)
    assert called_free >= 9
    assert sum(value < 0.05 for value in held) >= called_free


def test_a_covariate_and_subjects_cannot_both_hold_the_spread_test_still() -> None:
    distances, groups, covariate = _covariate_cohort(1, share_one=0.5, share_two=0.5)
    with pytest.raises(ValueError, match="within subjects or within a covariate"):
        dispersion(distances, groups, 9, 1, blocks=covariate, strata=covariate)
    with pytest.raises(ValueError, match="needs the strata"):
        dispersion(distances, groups, 9, 1, cell_centres=True)


def _batch_moved(
    seed: int, *, share: float, taxa: int = 50, shift: float = 2.0
) -> SyntheticMicrobiome:
    """A cohort with nothing differing between the conditions, and a batch that lifts half the
    taxa and is held by `share` of one condition and 1 - share of the other.
    """
    data = generate_microbiome(
        SyntheticMicrobiomeConfig(
            samples=60, taxa=80, biology_seed=seed, cohort_seed=seed, affected_taxa=0
        )
    )
    generator = np.random.default_rng(seed + 500)
    case = data.metadata["condition"].to_numpy() == "case"
    marked = np.where(
        case, generator.random(len(case)) < share, generator.random(len(case)) < 1 - share
    )
    counts = data.counts.copy()
    affected = list(counts.columns[:taxa])
    counts.loc[marked, affected] = (
        counts.loc[marked, affected].to_numpy(dtype=float) * 2**shift
    ).astype(int)
    metadata = data.metadata.copy()
    metadata["batch"] = np.where(marked, "first", "second")
    return SyntheticMicrobiome(
        manifest=data.manifest, counts=counts, metadata=metadata, true_effects={}
    )


def test_a_run_holds_an_unbalanced_batch_still_in_the_spread_test(tmp_path: Path) -> None:
    data = _batch_moved(5, share=0.95)
    plain = run(data, tmp_path, permutations=199)
    assert plain.dispersion is not None
    assert plain.dispersion.p_value < 0.05  # and nothing differs between the conditions
    assert plain.dispersion.adjusted_for == []

    adjusted = run(data, tmp_path, permutations=199, categorical_covariates=["batch"])
    assert adjusted.dispersion is not None
    assert adjusted.dispersion.p_value > 0.05
    assert adjusted.dispersion.adjusted_for == ["batch"]
    # At 0.95 against 0.05 the smaller cells hold one or two samples, which have no spread of
    # their own, so the distance stays the group's.
    assert adjusted.dispersion.cell_centres is False
    assert "drawing labels within batch" in adjusted.dispersion.test


def test_a_cell_with_enough_samples_gets_its_own_centre(tmp_path: Path) -> None:
    data = _batch_moved(6, share=0.8)
    adjusted = run(data, tmp_path, permutations=99, categorical_covariates=["batch"])
    assert adjusted.dispersion is not None
    assert adjusted.dispersion.cell_centres is True
    assert "each group's and covariate's centre" in adjusted.dispersion.test


def test_a_covariate_that_nearly_follows_the_grouping_is_warned_about(tmp_path: Path) -> None:
    data = _batch_moved(5, share=0.95)
    adjusted = run(data, tmp_path, permutations=99, categorical_covariates=["batch"])
    assert any("nearly follows the grouping" in warning for warning in adjusted.warnings)

    balanced = _batch_moved(5, share=0.5)
    even = run(balanced, tmp_path, permutations=99, categorical_covariates=["batch"])
    assert not any("nearly follows the grouping" in warning for warning in even.warnings)


def test_the_widest_gap_between_two_groups_in_one_level_is_what_is_measured() -> None:
    groups = np.array([0] * 10 + [1] * 10)
    alone = np.array([0] * 10 + [1] * 10)
    assert stratum_imbalance(groups, alone) == pytest.approx(1.0)
    even = np.array([0, 1] * 10)
    assert stratum_imbalance(groups, even) == pytest.approx(0.0)


def _contamination_scores(seed: int, landed: float) -> tuple[set[str], pd.DataFrame]:
    """Both of decontam's pieces of evidence, for a contaminant that lands in some samples."""
    from nexus.engines.microbiome.analysis import concentration_contamination, contamination

    data = generate_microbiome(
        SyntheticMicrobiomeConfig(
            dataset_id=f"synthetic-contaminated-{seed}",
            biology_seed=seed,
            cohort_seed=seed,
            taxa=150,
            samples=80,
            affected_taxa=0,
            minimum_depth=5_000,
            maximum_depth=20_000,
            blank_samples=6,
            contaminant_taxa=5,
            measure_concentration=True,
            contaminated_share=landed,
        )
    )
    counts = data.counts
    real = counts.loc[[name for name in counts.index if "-M" in name]]
    blanks = counts.loc[[name for name in counts.index if "-B" in name]]
    concentrations = data.metadata.loc[real.index, "dna_concentration"].astype(float)
    by_blank = contamination(real, blanks)
    by_concentration = concentration_contamination(real, concentrations)
    scores = pd.DataFrame(
        {
            "prevalence": by_blank["prevalence_score"].astype(float),
            "frequency": by_concentration["frequency_score"]
            .reindex(by_blank.index)
            .astype(float)
            .fillna(1.0),
            "share_ratio": by_blank["share_ratio"].astype(float),
        }
    )
    return set(data.contaminants), scores


def test_a_sporadic_contaminant_is_the_case_the_two_screens_swap_places_on() -> None:
    """Which piece of evidence works depends on how much of the cohort the kit reached."""
    everywhere, wide = _contamination_scores(1, 1.0)
    sometimes, narrow = _contamination_scores(1, 0.3)

    def called(planted: set[str], scores: pd.DataFrame, column: str) -> int:
        return len(set(scores.index[scores[column] < 0.1]) & planted)

    # Reagent contamination is in every sample, so there is no prevalence to compare.
    assert called(everywhere, wide, "prevalence") == 0
    assert called(everywhere, wide, "frequency") >= 3
    # Handled into a third of them, the falling line has too few points and prevalence sees it.
    # Over eight cohorts the frequency test finds 1 of 40 at this level, so 1 here is not 0.
    assert called(sometimes, narrow, "prevalence") >= 1
    assert called(sometimes, narrow, "frequency") <= 1
    # The share of the reads finds it either way, which is why the engine reports it beside them.
    for planted, scores in ((everywhere, wide), (sometimes, narrow)):
        assert set(scores.index[scores["share_ratio"] > 2.0]) == planted


def test_joining_the_two_contamination_scores_is_never_better_than_the_better_one() -> None:
    """Why decision 234 reports them separately: Fisher's method dilutes whichever one works."""
    totals = dict.fromkeys(("prevalence", "frequency", "either", "combined"), 0)
    planted_total = 0
    for seed in (1, 2, 3, 4):
        for landed in (1.0, 0.5, 0.3):
            planted, scores = _contamination_scores(seed, landed)
            planted_total += len(planted)
            scores = scores.copy()
            scores["either"] = scores[["prevalence", "frequency"]].min(axis=1)
            together = -2.0 * (
                np.log(scores["prevalence"].clip(lower=1e-12))
                + np.log(scores["frequency"].clip(lower=1e-12))
            )
            scores["combined"] = stats.chi2.sf(together, 4)
            for rule in totals:
                totals[rule] += len(set(scores.index[scores[rule] < 0.1]) & planted)

    assert totals["either"] >= totals["combined"], (
        "the minimum of the two is at least as good everywhere, so one fused number buys nothing"
    )
    assert totals["either"] >= max(totals["prevalence"], totals["frequency"])
