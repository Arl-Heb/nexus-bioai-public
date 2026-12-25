"""Superposition against Biopython and against known rotations, and folds with a known answer."""

from dataclasses import replace
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest
from Bio.PDB.Atom import Atom
from Bio.PDB.Superimposer import Superimposer
from numpy.typing import NDArray

from nexus.core.errors import InvalidInputError
from nexus.datasets.secondary import STRAND
from nexus.datasets.structures import StructureChain, load_structures
from nexus.datasets.synthetic_structures import (
    SyntheticStructureConfig,
    SyntheticStructures,
    generate_structures,
)
from nexus.engines.base import EngineInputs
from nexus.engines.structures import alignment
from nexus.engines.structures.alignment import (
    _agreed,
    align_pairs,
    distance_scale,
    permuted_alignment,
    structural_alignment,
    superpose,
    tm_score,
)
from nexus.engines.structures.analysis import (
    _in_register,
    _runs,
    compare_all,
    helix_fraction,
    radius_of_gyration,
    secondary_seed,
    stated_helix_disagreements,
    unpaired_strands,
)
from nexus.engines.structures.engine import ProteinStructureEngine
from nexus.engines.structures.schemas import StructureConfig, StructureResult

pytestmark = pytest.mark.scientific

_PROVENANCE = {
    "run_id": "11111111-1111-4111-8111-111111111111",
    "dataset": {"version": 1, "files": [{"name": "a.cif", "sha256": "a" * 64}]},
    "code": {"version": "0.1.0", "git_commit": None, "uncommitted_changes": False},
    "environment": {"python": "3.13.0", "platform": "linux", "packages": {"biopython": "1.89"}},
    "config": {"max_rmsd": 4.0},
}


def rotation(axis: str, degrees: float) -> np.ndarray:
    angle = np.deg2rad(degrees)
    cos, sin = np.cos(angle), np.sin(angle)
    matrices = {
        "x": [[1, 0, 0], [0, cos, -sin], [0, sin, cos]],
        "y": [[cos, 0, sin], [0, 1, 0], [-sin, 0, cos]],
        "z": [[cos, -sin, 0], [sin, cos, 0], [0, 0, 1]],
    }
    return np.array(matrices[axis], dtype=float)


def trace(count: int = 40, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).normal(0, 10, (count, 3))


def test_a_rigid_motion_is_undone_exactly() -> None:
    original = trace()
    moved = original @ rotation("y", 37.0).T + np.array([12.0, -4.0, 30.0])
    recovered, translation, deviation = superpose(original, moved)
    assert deviation == pytest.approx(0, abs=1e-9)
    assert np.allclose(moved @ recovered + translation, original, atol=1e-9)
    # The rotation is the inverse of the one applied, and it is a rotation, not a reflection.
    assert np.linalg.det(recovered) == pytest.approx(1)
    assert np.allclose(recovered, rotation("y", 37.0), atol=1e-9)


def test_the_deviation_matches_biopython() -> None:
    """Biopython's Superimposer solves the same problem; the two must agree."""
    original, other = trace(seed=1), trace(seed=2)

    def atoms(coordinates: np.ndarray) -> list[Atom]:
        return [
            Atom("CA", coordinate, 20.0, 1.0, " ", "CA", index, "C")
            for index, coordinate in enumerate(coordinates)
        ]

    reference = Superimposer()
    reference.set_atoms(atoms(original), atoms(other))
    _, _, deviation = superpose(original, other)
    assert reference.rms is not None
    assert deviation == pytest.approx(reference.rms, rel=1e-6)


def test_a_mirror_image_is_not_treated_as_the_same_shape() -> None:
    original = trace(seed=3)
    mirrored = original * np.array([1.0, 1.0, -1.0])
    _, _, deviation = superpose(original, mirrored)
    assert deviation > 5
    # The best rotation is still a rotation, never a reflection.
    recovered, _, _ = superpose(original, mirrored)
    assert np.linalg.det(recovered) == pytest.approx(1)


def test_noise_of_a_known_size_shows_up_in_the_deviation() -> None:
    original = trace(count=500, seed=4)
    noise = np.random.default_rng(5).normal(0, 0.5, original.shape)
    _, _, deviation = superpose(original, original + noise)
    # Three coordinates each with standard deviation 0.5 give an expected deviation of
    # 0.5 * sqrt(3) = 0.87 angstrom, less whatever the fitted rotation absorbs.
    assert deviation == pytest.approx(0.5 * np.sqrt(3), rel=0.05)


def test_an_ideal_helix_is_recognised_and_a_random_coil_is_not() -> None:
    angle = np.deg2rad(100) * np.arange(30)
    helix = np.stack([2.3 * np.cos(angle), 2.3 * np.sin(angle), 1.5 * np.arange(30)], axis=1)
    assert helix_fraction(helix) == pytest.approx(1)
    # A 30-residue helix is a rod 43.5 angstrom long, so its radius of gyration is about
    # length / sqrt(12) = 12.6, a little more once the 2.3 angstrom radius is included.
    assert radius_of_gyration(helix) == pytest.approx(13.2, abs=0.3)
    coil = helix_fraction(trace(seed=6))
    assert coil is not None
    assert coil < 0.3


def test_a_chain_shorter_than_the_window_has_no_helix_fraction() -> None:
    assert helix_fraction(trace(count=4)) is None


def _strands_called_paired(data: SyntheticStructures, directory: Path) -> tuple[int, int]:
    """(strands stated, strands pairing with another of the same chain)."""
    data.write(directory)
    chains = load_structures(data.manifest, {name: directory / name for name in data.documents})
    stated = sum(len(_runs(chain.secondary or "", STRAND)) for chain in chains)
    lone = sum(len(unpaired_strands(chain)[0]) for chain in chains)
    return stated, stated - lone


def test_a_planted_sheet_is_found_and_a_lone_strand_is_not(tmp_path: Path) -> None:
    """Hairpins are two strands side by side; the rest of a fold's strands pair with nothing."""
    paired = generate_structures(
        SyntheticStructureConfig(
            families=3,
            members=2,
            segments=5,
            segment_length=10,
            hairpins=2,
            displacement=0.5,
            seed=2,
            cohort_seed=3,
        )
    )
    alone = generate_structures(
        SyntheticStructureConfig(
            families=3,
            members=2,
            segments=5,
            segment_length=10,
            hairpins=0,
            displacement=0.5,
            seed=2,
            cohort_seed=3,
        )
    )

    stated, called = _strands_called_paired(paired, tmp_path / "paired")
    # Six chains, two hairpins each: 24 of the stated strands were planted as pairs.
    assert stated >= 24
    assert called >= 24

    stated_alone, called_alone = _strands_called_paired(alone, tmp_path / "alone")
    assert stated_alone > 0
    assert called_alone == 0, "a fold's own strands do not lie alongside one another"


def test_the_pairing_rule_asks_for_residues_in_order_not_merely_close() -> None:
    """Two strands crossing at a right angle come close without pairing."""
    along = np.stack([np.zeros(10), np.zeros(10), np.arange(10) * 3.4], axis=1)
    across = np.stack([np.arange(10) * 3.4 - 15.0, np.full(10, 4.8), np.full(10, 15.0)], axis=1)
    assert _in_register(along, across) < 3
    beside = along + np.array([0.0, 4.8, 0.0])
    assert _in_register(along, beside) >= 3


def run(data: SyntheticStructures, directory: Path, **changes: object) -> StructureResult:
    data.write(directory)
    inputs = EngineInputs(data.manifest, {name: directory / name for name in data.documents})
    result = ProteinStructureEngine().run(StructureConfig.model_validate(changes), inputs).result
    assert isinstance(result, StructureResult)
    return result


def test_a_deviation_limit_that_decides_nothing_says_so(tmp_path: Path) -> None:
    """max_rmsd only decides the fold where residues are paired by sequence.

    Paired by shape, which is the default, the TM-score decides it, so the setting moves no
    answer at all. A run that was given one now says that rather than leaving the reader to
    find out by changing it and seeing nothing happen.
    """
    data = generate_structures(SyntheticStructureConfig(families=3, members=2, seed=2))
    said = [item for item in run(data, tmp_path, max_rmsd=1.0).warnings if "max_rmsd" in item]
    assert len(said) == 1
    assert "decided nothing" in said[0]
    quiet = run(data, tmp_path, max_rmsd=1.0, pairing="sequence").warnings
    assert not [item for item in quiet if "max_rmsd" in item]
    assert not [item for item in run(data, tmp_path).warnings if "max_rmsd" in item]


def test_the_engine_recovers_the_known_folds(tmp_path: Path) -> None:
    """With residues paired by sequence, the families are exactly the clusters."""
    data = generate_structures(SyntheticStructureConfig(families=3, members=3, seed=2))
    result = run(data, tmp_path, pairing="sequence")
    assert result.chain_count == 9
    families: dict[int, set[str]] = {}
    for name, family in data.folds.items():
        families.setdefault(family, set()).add(f"{name}:A")
    assert {frozenset(group.split(", ")) for group in result.clusters} == {
        frozenset(members) for members in families.values()
    }
    within = [
        pair.rmsd
        for pair in result.pairs
        if data.folds[pair.first.split(":")[0]] == data.folds[pair.second.split(":")[0]]
    ]
    assert within
    assert max(within) < 3, "members of one family differ only by noise and a rigid motion"
    # A recovered family is called the same fold all ways round, so the chain warning stays quiet.
    assert result.chained_clusters == 0
    assert all(entry.pairs_linked == entry.pairs for entry in result.cluster_linkage)


def test_copies_of_one_fold_superpose_to_the_noise_level(tmp_path: Path) -> None:
    data = generate_structures(
        SyntheticStructureConfig(families=1, members=2, displacement=0.0, substitution_rate=0.0)
    )
    result = run(data, tmp_path, pairing="sequence")
    assert len(result.pairs) == 1
    pair = result.pairs[0]
    assert pair.sequence_identity == pytest.approx(1)
    assert pair.coverage == pytest.approx(1)
    assert pair.rmsd == pytest.approx(0, abs=1e-3)
    assert pair.same_fold


def test_unrelated_folds_are_not_called_the_same(tmp_path: Path) -> None:
    data = generate_structures(SyntheticStructureConfig(families=4, members=1, seed=8))
    result = run(data, tmp_path, pairing="sequence")
    assert all(not pair.same_fold for pair in result.pairs)
    assert len(result.clusters) == 4


def test_a_pair_that_barely_aligns_is_not_reported(tmp_path: Path) -> None:
    data = generate_structures(SyntheticStructureConfig(families=2, members=1, seed=9))
    result = run(data, tmp_path, pairing="sequence", min_coverage=1.0, min_aligned_residues=1000)
    assert result.pairs == []
    assert result.compared_pairs == 1
    assert any("too little" in warning for warning in result.warnings)


def test_the_report_names_what_was_measured(tmp_path: Path) -> None:
    data = generate_structures(SyntheticStructureConfig(families=1, members=2))
    result = run(data, tmp_path, pairing="sequence")
    provenance = _PROVENANCE
    report = ProteinStructureEngine().render_report(result.model_dump(), data.manifest, provenance)
    assert "Kabsch" in report
    assert "Only alpha carbons are compared" in report
    assert "RMSD" in report


def test_a_dataset_of_peptides_is_refused(tmp_path: Path) -> None:
    """Ten residues is a peptide. Superposing two of those would mean nothing."""
    data = generate_structures(
        SyntheticStructureConfig(families=2, members=1, segments=2, segment_length=5)
    )
    data.write(tmp_path)
    with pytest.raises(InvalidInputError) as refusal:
        load_structures(data.manifest, {name: tmp_path / name for name in data.documents})
    assert refusal.value.details is not None
    assert any(issue["code"] == "no_usable_chain" for issue in refusal.value.details)


def walk(count: int = 120, seed: int = 0) -> np.ndarray:
    """A chain of alpha carbons at a plausible spacing, going nowhere in particular."""
    return np.cumsum(np.random.default_rng(seed).normal(0, 3.8, (count, 3)), axis=0)


def test_a_rotated_copy_is_paired_residue_for_residue() -> None:
    original = walk()
    moved = original @ rotation("z", 112.0).T + np.array([40.0, -15.0, 5.0])
    pairs, score = structural_alignment(original, moved)
    assert len(pairs) == len(original)
    assert np.array_equal(pairs[:, 0], pairs[:, 1])
    assert score == pytest.approx(1.0, abs=1e-6)


def test_a_fragment_is_found_at_its_place_in_a_longer_chain() -> None:
    """Nothing says where the shorter chain sits; the alignment has to find the offset."""
    original = walk()
    fragment = original[30:90] @ rotation("x", 61.0).T
    pairs, score = structural_alignment(original, fragment)
    assert len(pairs) == 60
    assert set((pairs[:, 0] - pairs[:, 1]).tolist()) == {30}
    assert score == pytest.approx(1.0, abs=1e-6)


def test_unrelated_shapes_score_far_below_the_fold_threshold() -> None:
    scores = [structural_alignment(walk(seed=seed), walk(seed=seed + 50))[1] for seed in range(8)]
    assert max(scores) < 0.3, "two chains going nowhere in particular share no fold"


def test_the_score_follows_its_published_definition() -> None:
    """``d0`` and the weighting are Zhang and Skolnick's, and are checked by hand."""
    assert distance_scale(120) == pytest.approx(1.24 * (105 ** (1 / 3)) - 1.8)
    assert distance_scale(10) == 0.5, "the formula turns negative on short chains"
    # Every pair exactly d0 apart counts for half, over the length it is normalised by.
    scale = distance_scale(100)
    assert tm_score(np.full(100, scale), 100) == pytest.approx(0.5)
    assert tm_score(np.zeros(80), 100) == pytest.approx(0.8), "a perfect partial match"


def test_the_pairing_maximises_the_score_it_is_given() -> None:
    """The dynamic programme is checked against every alignment of a small pair of chains."""
    generator = np.random.default_rng(3)
    for _ in range(5):
        score = generator.random((6, 5))
        pairs = align_pairs(score, gap=-0.6)
        total = sum(score[row, column] for row, column in pairs) - 0.6 * (
            # Gaps inside the alignment, in both chains. Ends are free.
            (pairs[-1][0] - pairs[0][0] + pairs[-1][1] - pairs[0][1]) - 2 * (len(pairs) - 1)
        )
        best = max(
            sum(score[row, column] for row, column in candidate)
            - 0.6
            * (
                (candidate[-1][0] - candidate[0][0] + candidate[-1][1] - candidate[0][1])
                - 2 * (len(candidate) - 1)
            )
            for candidate in _every_alignment(6, 5)
        )
        assert total == pytest.approx(best)


def _every_alignment(rows: int, columns: int) -> list[list[tuple[int, int]]]:
    """Every order-preserving, one-to-one pairing of two short chains."""
    alignments: list[list[tuple[int, int]]] = []

    def extend(current: list[tuple[int, int]], row: int, column: int) -> None:
        if current:
            alignments.append(list(current))
        for next_row in range(row, rows):
            for next_column in range(column, columns):
                current.append((next_row, next_column))
                extend(current, next_row + 1, next_column + 1)
                current.pop()

    extend([], 0, 0)
    return alignments


def test_a_reversed_chain_is_not_matched_to_itself() -> None:
    """The alignment keeps the order of both chains, so a mirror in sequence is not found."""
    original = walk(count=80)
    pairs, score = structural_alignment(original, original[::-1])
    assert score < 0.3
    assert np.all(np.diff(pairs[:, 0]) > 0)
    assert np.all(np.diff(pairs[:, 1]) > 0)


def test_the_fold_is_found_when_the_sequences_are_unrelated(tmp_path: Path) -> None:
    """The reason this exists: one shape, three members, every residue substituted."""
    data = generate_structures(
        SyntheticStructureConfig(families=1, members=3, segments=8, substitution_rate=1.0, seed=5)
    )
    by_sequence = run(data, tmp_path, pairing="sequence")
    assert by_sequence.pairs == [], "no two of these sequences align well enough to compare"
    assert len(by_sequence.clusters) == 3

    by_shape = run(data, tmp_path, pairing="structure")
    assert len(by_shape.pairs) == 3
    assert len(by_shape.clusters) == 1, "all three are one fold"
    for pair in by_shape.pairs:
        assert pair.sequence_identity < 0.15
        assert pair.coverage == pytest.approx(1.0)
        assert pair.tm_score is not None
        assert pair.tm_score > 0.85
        assert pair.tm_score_longer == pytest.approx(pair.tm_score), "the chains are the same size"
        assert pair.same_fold


def test_short_chains_are_flagged_against_the_threshold(tmp_path: Path) -> None:
    """At 48 residues two of these generated folds superpose well enough to reach 0.5."""
    data = generate_structures(SyntheticStructureConfig(families=2, members=1, seed=2))
    result = run(data, tmp_path, pairing="structure")
    assert any("calibrated on whole domains" in warning for warning in result.warnings)
    report = ProteinStructureEngine().render_report(result.model_dump(), data.manifest, _PROVENANCE)
    assert "TM (short)" in report
    assert "circular permutation" in report


def test_the_short_chain_warning_is_given_whichever_way_residues_were_paired(
    tmp_path: Path,
) -> None:
    """Sequence pairing is judged on the same TM-score threshold, so it needs the same warning.

    A run that raises max_rmsd calls unrelated folds the same from a sequence alignment too: over
    five cohorts of four generated folds, 2 of 12 reported pairs at max_rmsd 6.
    """
    data = generate_structures(SyntheticStructureConfig(families=2, members=1, seed=2))
    result = run(data, tmp_path, pairing="sequence")
    assert any("calibrated on whole domains" in warning for warning in result.warnings)


def test_the_stated_helices_are_reported_beside_the_inferred_ones(tmp_path: Path) -> None:
    data = generate_structures(SyntheticStructureConfig(families=2, members=2, segments=8, seed=3))
    result = run(data, tmp_path)
    for chain in result.chains:
        assert chain.stated_helix_fraction is not None
        assert chain.stated_strand_fraction is not None
        assert chain.stated_helix_fraction + chain.stated_strand_fraction == pytest.approx(1.0), (
            "every residue of a generated chain belongs to an element"
        )
        # The distance rule misses the residues at each end of a helix, where the window
        # it uses straddles the junction, so it understates a fraction it cannot overstate.
        assert chain.helix_fraction is not None
        assert chain.helix_fraction < chain.stated_helix_fraction
    report = ProteinStructureEngine().render_report(result.model_dump(), data.manifest, _PROVENANCE)
    assert "Helical (stated)" in report
    assert "Strand (stated)" in report


def test_a_run_says_when_nothing_states_its_helices(tmp_path: Path) -> None:
    data = generate_structures(
        SyntheticStructureConfig(families=1, members=2, state_secondary=False)
    )
    result = run(data, tmp_path)
    assert all(chain.stated_helix_fraction is None for chain in result.chains)
    assert any("No file states" in warning for warning in result.warnings)


def test_the_stated_elements_give_a_starting_pairing(tmp_path: Path) -> None:
    """Two chains built from the same layout line up on their elements alone."""
    data = generate_structures(SyntheticStructureConfig(families=1, members=2, segments=6, seed=4))
    data.write(tmp_path)
    chains = load_structures(data.manifest, {name: tmp_path / name for name in data.documents})
    seed = secondary_seed(chains[0], chains[1])
    assert seed is not None
    assert len(seed) == len(chains[0])
    assert np.array_equal(seed[:, 0], seed[:, 1]), "the layouts are identical, so is the pairing"
    # A chain whose file states nothing cannot seed anything.
    silent = StructureChain(
        structure="S",
        chain="A",
        sequence=chains[0].sequence,
        residue_numbers=chains[0].residue_numbers,
        coordinates=chains[0].coordinates,
    )
    assert secondary_seed(chains[0], silent) is None


def test_the_starting_pairing_works_on_chains_of_different_length(tmp_path: Path) -> None:
    """Every real comparison is between chains of different length: 2HHB's own A is 141, B 146."""
    data = generate_structures(SyntheticStructureConfig(families=1, members=2, segments=6, seed=4))
    data.write(tmp_path)
    chains = load_structures(data.manifest, {name: tmp_path / name for name in data.documents})
    whole, shorter = chains[0], chains[1]
    cut = len(shorter) - 11
    trimmed = StructureChain(
        structure=shorter.structure,
        chain=shorter.chain,
        sequence=shorter.sequence[:cut],
        residue_numbers=shorter.residue_numbers[:cut],
        coordinates=shorter.coordinates[:cut],
        secondary=None if shorter.secondary is None else shorter.secondary[:cut],
    )
    assert len(trimmed) != len(whole)
    seed = secondary_seed(whole, trimmed)
    assert seed is not None
    assert len(seed) <= len(trimmed)
    # Pairs are in order and inside both chains, which is what a seed has to promise.
    assert list(seed[:, 0]) == sorted(seed[:, 0])
    assert list(seed[:, 1]) == sorted(seed[:, 1])
    assert seed[:, 0].max() < len(whole)
    assert seed[:, 1].max() < len(trimmed)
    # The alignment that uses the seed runs to a score rather than raising.
    _, score = structural_alignment(whole.coordinates, trimmed.coordinates, extra_seeds=(seed,))
    assert 0.0 < score <= 1.0


def test_a_stated_helix_the_coordinates_do_not_show_is_reported() -> None:
    """The annotation and the coordinates come from one file, so a disagreement is a fault."""
    generator = np.random.default_rng(0)
    # Twelve residues of a real helix, then twelve of an extended strand.
    angles = np.arange(12) * 100 * np.pi / 180
    helix = np.stack([2.3 * np.cos(angles), 2.3 * np.sin(angles), 1.5 * np.arange(12)], axis=1)
    strand = np.stack(
        [3.4 * np.arange(18), np.zeros(18), np.full(18, 20.0)], axis=1
    ) + generator.normal(0, 0.05, (18, 3))
    chain = StructureChain(
        structure="made_up",
        chain="A",
        sequence="A" * 30,
        residue_numbers=tuple(range(1, 31)),
        coordinates=np.vstack([helix, strand]),
        # The file claims the whole chain is one helix; only its first third is.
        secondary="H" * 30,
    )
    reported = stated_helix_disagreements(chain)
    assert [(item.first_residue, item.last_residue) for item in reported] == [(1, 30)]
    assert reported[0].confirmed_fraction == pytest.approx(12 / 30, abs=0.05)

    honest = replace(chain, secondary="H" * 12 + "-" * 18)
    assert stated_helix_disagreements(honest) == []
    assert stated_helix_disagreements(replace(chain, secondary=None)) == []


def test_each_stated_helix_is_judged_on_its_own() -> None:
    angles = np.arange(14) * 100 * np.pi / 180
    helix = np.stack([2.3 * np.cos(angles), 2.3 * np.sin(angles), 1.5 * np.arange(14)], axis=1)
    strand = np.stack([3.4 * np.arange(14), np.zeros(14), np.full(14, 30.0)], axis=1)
    chain = StructureChain(
        structure="made_up",
        chain="A",
        sequence="A" * 28,
        residue_numbers=tuple(range(101, 129)),
        coordinates=np.vstack([helix, strand]),
        secondary="H" * 14 + "H" * 14,
    )
    # One run of 28, so one report; split it and only the second half is reported.
    split = replace(chain, secondary="H" * 14 + "-" + "H" * 13)
    reported = stated_helix_disagreements(split)
    assert [(item.first_residue, item.last_residue) for item in reported] == [(116, 128)]


def two_lobes(seed: int) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """One shape in two pieces, and the same shape with the pieces the other way round."""
    generator = np.random.default_rng(seed)
    first = np.cumsum(generator.normal(0, 3.8, (60, 3)), axis=0)
    second = np.cumsum(generator.normal(0, 3.8, (60, 3)), axis=0) + np.array([25.0, 0.0, 0.0])
    return np.vstack([first, second]), np.vstack([second, first])


def test_an_order_preserving_alignment_cannot_match_a_permuted_fold() -> None:
    chain, permuted = two_lobes(1)
    _, straight = structural_alignment(chain, permuted)
    pairs, score, cut = permuted_alignment(chain, permuted)
    assert straight < 0.6
    assert score > 0.95
    assert cut == 60
    assert len(pairs) == 120
    # Every residue of each chain is used once, and the pairing does not run in order.
    assert sorted(pairs[:, 0]) == list(range(120))
    assert sorted(pairs[:, 1]) == list(range(120))
    assert not np.all(np.diff(pairs[:, 1]) > 0)


def test_the_permutation_search_finds_nothing_in_two_unrelated_shapes() -> None:
    generator = np.random.default_rng(7)
    first = np.cumsum(generator.normal(0, 3.8, (90, 3)), axis=0)
    second = np.cumsum(generator.normal(0, 3.8, (90, 3)), axis=0)
    _, straight = structural_alignment(first, second)
    _, score, _ = permuted_alignment(first, second)
    # Cutting gives the search more freedom, so it may score a little higher; the engine only
    # believes a gain of 0.1, and two unrelated traces do not reach it.
    assert score - straight < 0.1


def lobed_chain(name: str, coordinates: NDArray[np.float64]) -> StructureChain:
    return StructureChain(
        structure=name,
        chain="A",
        sequence="A" * len(coordinates),
        residue_numbers=tuple(range(1, len(coordinates) + 1)),
        coordinates=coordinates,
    )


def test_the_engine_finds_a_permutation_only_when_it_is_asked_to() -> None:
    chain, permuted = two_lobes(3)
    chains = [lobed_chain("straight", chain), lobed_chain("permuted", permuted)]
    # Half of one chain superposes on half of the other, which reaches a TM-score of exactly
    # 0.5, so the threshold has to be above that for the straight alignment to have failed.
    settings = {"min_coverage": 0.5, "min_aligned_residues": 30, "min_tm_score": 0.7}

    quiet = compare_all(chains, StructureConfig(**settings)).pairs
    assert quiet[0].circular_permutation_at is None
    assert not quiet[0].same_fold

    searched = compare_all(
        chains, StructureConfig(**settings, find_circular_permutations=True)
    ).pairs
    assert searched[0].circular_permutation_at == 61
    assert searched[0].same_fold
    assert searched[0].tm_score is not None
    assert searched[0].tm_score > 0.95


def test_the_map_places_the_chains_by_their_superposition(tmp_path: Path) -> None:
    """Chains of one family sit closer to each other on the map than to another family's."""
    data = generate_structures(SyntheticStructureConfig(families=3, members=3, seed=2))
    result = run(data, tmp_path, pairing="structure")
    placed = result.similarity_map
    assert placed is not None
    assert placed.label_name == "Fold"
    points = dict(zip(placed.names, placed.coordinates, strict=True))
    # A chain is named for its entry and its chain: "SYNS00001000:A" comes from SYNS00001000.
    fold = {name: data.folds[name.split(":")[0]] for name in placed.names}
    assert len(set(fold.values())) == 3
    for name, point in points.items():
        mine = [
            _apart(point, points[other])
            for other in points
            if other != name and fold[other] == fold[name]
        ]
        theirs = [_apart(point, points[other]) for other in points if fold[other] != fold[name]]
        assert max(mine) < min(theirs), f"{name} sits nearer another family than its own"


def test_no_map_where_the_pairing_gives_no_score(tmp_path: Path) -> None:
    """A sequence pairing has no TM-score, so there is no distance to place a chain by."""
    data = generate_structures(SyntheticStructureConfig(families=3, members=2, seed=2))
    assert run(data, tmp_path, pairing="sequence").similarity_map is None


def _apart(first: list[float], second: list[float]) -> float:
    return float(sum((a - b) ** 2 for a, b in zip(first, second, strict=True)) ** 0.5)


def test_what_two_pairings_agree_on_is_a_seed_of_its_own() -> None:
    first = np.array([[0, 0], [1, 1], [2, 5], [3, 6]], dtype=np.int64)
    second = np.array([[0, 0], [1, 1], [2, 2], [3, 6]], dtype=np.int64)
    shared = _agreed(first, second)
    assert shared.tolist() == [[0, 0], [1, 1], [3, 6]]
    assert _agreed(first, np.zeros((0, 2), dtype=np.int64)).shape == (0, 2)


def test_combining_the_seeds_never_makes_a_pairing_worse(tmp_path: Path) -> None:
    """The combination is only accepted when it beats every seed refined on its own."""
    data = generate_structures(
        SyntheticStructureConfig(
            families=3, members=2, seed=7, displacement=1.6, substitution_rate=0.6
        )
    )
    data.write(tmp_path)
    chains = load_structures(data.manifest, {name: tmp_path / name for name in data.documents})
    saved = alignment._COMBINED_SEEDS
    for first, second in combinations(chains, 2):
        with_combination = structural_alignment(first.coordinates, second.coordinates)[1]
        alignment._COMBINED_SEEDS = 0
        try:
            alone = structural_alignment(first.coordinates, second.coordinates)[1]
        finally:
            alignment._COMBINED_SEEDS = saved
        assert with_combination >= alone - 1e-9


def _permuted_set(tmp_path: Path, displacement: float) -> tuple[SyntheticStructures, list[Path]]:
    data = generate_structures(
        SyntheticStructureConfig(
            families=2,
            members=1,
            permuted_members=1,
            segments=5,
            segment_length=14,
            displacement=displacement,
            seed=11,
        )
    )
    data.write(tmp_path)
    return data, [tmp_path / name for name in data.documents]


def test_the_generator_builds_a_fold_its_chain_visits_in_another_order(tmp_path: Path) -> None:
    data, _ = _permuted_set(tmp_path, 0.3)
    chains = {
        chain.name: chain
        for chain in load_structures(
            data.manifest, {name: tmp_path / name for name in data.documents}
        )
    }
    assert len(data.permutation_cuts) == 2
    for name, join in data.permutation_cuts.items():
        plain, permuted = chains[f"{name[:-3]}000:A"], chains[f"{name}:A"]
        assert len(plain) == len(permuted)
        straight_pairs, straight = structural_alignment(plain.coordinates, permuted.coordinates)
        _, rotated, cut = permuted_alignment(plain.coordinates, permuted.coordinates)
        # An ordered alignment leaves the displaced piece out; cutting the chain recovers it.
        assert len(straight_pairs) / len(plain) < 0.9
        assert rotated > straight + 0.1
        assert abs(permuted.residue_numbers[cut] - join) <= 3


def test_a_permutation_is_reported_even_where_the_ordered_alignment_scored_well(
    tmp_path: Path,
) -> None:
    """The gap this closes: a straight alignment over 0.5 used to stop the search being run."""
    data, _ = _permuted_set(tmp_path, 0.3)
    searched = run(data, tmp_path, pairing="structure", find_circular_permutations=True)
    quiet = run(data, tmp_path, pairing="structure")
    found = {
        frozenset((pair.first, pair.second)): pair
        for pair in searched.pairs
        if pair.circular_permutation_at is not None
    }
    for name in data.permutation_cuts:
        pair = found[frozenset((f"{name[:-3]}000:A", f"{name}:A"))]
        # What used to stop the search: the ordered alignment was already good enough to call
        # the two the same fold, so nothing looked for a cut.
        assert pair.tm_score is not None
        assert pair.tm_score >= 0.5
        assert pair.same_fold
    assert all(pair.circular_permutation_at is None for pair in quiet.pairs)


def test_a_permutant_carrying_a_linker_is_still_found_and_still_named(tmp_path: Path) -> None:
    """Decision 214 left the easy end: a permutant whose residues are only rearranged.

    A real one joins its old termini with a stretch belonging to neither half. With a linker the
    chain is longer than its parent and holds residues that pair with nothing, and the cut the
    engine names is the linker's first residue, because nothing marks a linker as a linker.

    Measured over ten seeds at each of three linker lengths: every permutant is
    found, and the named residue sits four residues late wherever there is a linker at
    all, against one residue early with none. The offset does not grow with the
    linker, so it is the alignment's window and not the linker being swallowed.
    """
    for linker in (3, 6, 12):
        data = generate_structures(
            SyntheticStructureConfig(
                families=1,
                members=1,
                permuted_members=1,
                segments=5,
                segment_length=14,
                displacement=0.3,
                seed=11,
                permutation_linker=linker,
            )
        )
        data.write(tmp_path / str(linker))
        result = run(
            data, tmp_path / f"run{linker}", pairing="structure", find_circular_permutations=True
        )
        name, join = next(iter(data.permutation_cuts.items()))
        pair = next(
            item
            for item in result.pairs
            if {item.first, item.second} == {f"{name[:-3]}000:A", f"{name}:A"}
        )
        assert pair.circular_permutation_at is not None
        assert abs(pair.circular_permutation_at - join) <= 6, linker


def test_a_cohort_asking_for_no_linker_is_the_one_it_always_was() -> None:
    """The option draws nothing when it is 0, so every earlier cohort is unchanged."""
    import hashlib

    settings = {"families": 2, "members": 1, "permuted_members": 2, "seed": 5}
    digests = []
    for linker in (0, 6):
        data = generate_structures(SyntheticStructureConfig(**settings, permutation_linker=linker))
        digest = hashlib.sha256()
        for key in sorted(data.documents):
            digest.update(key.encode())
            digest.update(data.documents[key].encode())
        digests.append(digest.hexdigest())
    # Pinned from the generator as it stood before the linker was added.
    assert digests[0].startswith("67c8ab09b3d7e803")
    assert digests[1] != digests[0]


def _split_family(seed: int) -> SyntheticStructures:
    """One family written twice: once as a single chain, once cut into two at an element
    boundary. The coordinates are the same, so the sheet is the same sheet.
    """
    return generate_structures(
        SyntheticStructureConfig(
            families=1,
            members=1,
            split_members=1,
            segments=6,
            hairpins=2,
            seed=seed,
            cohort_seed=seed,
        )
    )


def test_a_sheet_cut_between_two_chains_is_still_found(tmp_path: Path) -> None:
    lone_on_their_own = lone_with_siblings = across = chains_seen = 0
    for seed in range(1, 7):
        data = _split_family(seed)
        directory = tmp_path / f"s{seed}"
        data.write(directory)
        chains = load_structures(data.manifest, {name: directory / name for name in data.documents})
        groups: dict[str, list[StructureChain]] = {}
        for chain in chains:
            groups.setdefault(chain.structure, []).append(chain)
        for group in groups.values():
            if len(group) < 2:
                continue
            for chain in group:
                others = [other for other in group if other.chain != chain.chain]
                lone_on_their_own += len(unpaired_strands(chain)[0])
                found, beside = unpaired_strands(chain, others)
                lone_with_siblings += len(found)
                across += beside
                chains_seen += 1

    assert chains_seen == 12
    # Measured: 7 strands look lone when their chain is read on its own, and 6 of them are
    # one half of a hairpin whose other half is now the sibling chain's first strand.
    assert lone_on_their_own >= 6
    assert across >= 5
    assert lone_with_siblings == lone_on_their_own - across


def test_a_split_member_holds_the_same_residues_in_two_chains(tmp_path: Path) -> None:
    data = _split_family(1)
    data.write(tmp_path)
    chains = load_structures(data.manifest, {name: tmp_path / name for name in data.documents})
    whole = [chain for chain in chains if len(_structure_chains(chains, chain.structure)) == 1]
    split = _structure_chains(chains, sorted({c.structure for c in chains})[-1])
    assert len(split) == 2
    assert {chain.chain for chain in split} == {"A", "B"}
    assert sum(len(chain) for chain in split) == len(whole[0])
    # Each half numbers its own residues from one, as a deposited chain does.
    assert all(chain.residue_numbers[0] == 1 for chain in split)


def _structure_chains(chains: list[StructureChain], structure: str) -> list[StructureChain]:
    return [chain for chain in chains if chain.structure == structure]


def test_a_run_says_when_a_sheet_is_held_between_two_chains(tmp_path: Path) -> None:
    result = run(_split_family(3), tmp_path, pairing="sequence")
    across = sum(item.strands_paired_across_chains for item in result.chains)
    assert across >= 1
    assert any("another chain of their own structure" in warning for warning in result.warnings)
    # The strands that found a partner next door are not also named as lone ones.
    lone = sum(len(item.unpaired_strands) for item in result.chains)
    assert all(
        str(lone) in warning
        for warning in result.warnings
        if "pair with no other strand of their own structure" in warning
    )


def test_a_fold_cluster_says_how_much_of_it_was_called_the_same_fold(tmp_path: Path) -> None:
    # Five planted families of three, paired by shape. Measured over four seeds: the engine joins
    # chains from several families into one cluster at every seed, and at seed 0 all fifteen end up
    # together with only 49 of their 105 pairs called the same fold. That is partly the generator,
    # whose unrelated folds are more alike than real ones (decision 257), but a reader cannot tell
    # a family from a chain unless the run says so.
    data = generate_structures(SyntheticStructureConfig(families=5, members=3, seed=0, segments=4))
    result = run(data, tmp_path)
    assert result.chained_clusters == 1
    (loosest,) = [entry for entry in result.cluster_linkage if entry.members > 1]
    assert (loosest.members, loosest.pairs, loosest.pairs_linked) == (15, 105, 49)
    assert any("not called the same fold" in note for note in result.warnings)


def test_families_built_to_their_own_plan_are_told_apart(tmp_path: Path) -> None:
    """`vary_shapes` is what makes this generator a usable null for fold identity.

    Measured over six seeds at each of three sizes, four families of two members, residues paired
    by shape. Unrelated pairs at or above the 0.5 threshold, built to one plan against built to
    their own: 47 of 168 compared pairs against 4 at four elements, 27 against 0 at seven, 14
    against 0 at ten. Planted families are untouched: 24 of 24 called at every size either way,
    median TM-score 0.905 to 0.973.
    """
    data = generate_structures(
        SyntheticStructureConfig(families=4, members=2, segments=7, seed=3, vary_shapes=True)
    )
    result = run(data, tmp_path)
    families = dict(data.folds)
    for pair in result.pairs:
        related = families[pair.first.split(":")[0]] == families[pair.second.split(":")[0]]
        if pair.same_fold:
            assert related, f"{pair.first} and {pair.second} are different folds"
    called = {frozenset((pair.first, pair.second)) for pair in result.pairs if pair.same_fold}
    assert len(called) == 4, "each family of two should still be called the same fold"
