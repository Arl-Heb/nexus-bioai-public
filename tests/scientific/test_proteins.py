"""Protein analysis against published values, an independent aligner and known families."""

from pathlib import Path

import numpy as np
import pytest
from Bio.Align import substitution_matrices

from nexus.core.errors import InvalidInputError
from nexus.datasets.manifest import DatasetManifest
from nexus.datasets.sequences import ProteinSequence
from nexus.datasets.synthetic_proteins import (
    FASTA_NAME,
    SyntheticProteinConfig,
    SyntheticProteins,
    generate_proteins,
)
from nexus.engines.base import EngineInputs
from nexus.engines.proteins.analysis import (
    alignment_cells,
    cluster,
    describe,
    find_similar,
    how_linked,
    make_aligner,
)
from nexus.engines.proteins.engine import ProteinSequenceEngine
from nexus.engines.proteins.schemas import ProteinConfig, ProteinResult, SimilarityHit

pytestmark = pytest.mark.scientific

UBIQUITIN = "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG"
RESIDUES = np.array(list("ACDEFGHIKLMNPQRSTVWY"))


def protein(name: str, residues: str) -> ProteinSequence:
    return ProteinSequence(name, "", residues)


def run(tmp_path: Path, data: SyntheticProteins, **changes: object) -> ProteinResult:
    data.write(tmp_path)
    inputs = EngineInputs(data.manifest, {FASTA_NAME: tmp_path / FASTA_NAME})
    result = ProteinSequenceEngine().run(ProteinConfig.model_validate(changes), inputs).result
    assert isinstance(result, ProteinResult)
    return result


def reference_score(a: str, b: str) -> float:
    """A direct transcription of the Smith-Waterman-Gotoh recurrences."""
    matrix = substitution_matrices.load("BLOSUM62")
    best = 0.0
    match = np.zeros((len(a) + 1, len(b) + 1))
    gap_a = np.full_like(match, -np.inf)
    gap_b = np.full_like(match, -np.inf)
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            gap_a[i, j] = max(match[i - 1, j] - 12, gap_a[i - 1, j] - 1)
            gap_b[i, j] = max(match[i, j - 1] - 12, gap_b[i, j - 1] - 1)
            diagonal = match[i - 1, j - 1] + matrix[a[i - 1], b[j - 1]]
            match[i, j] = max(0, diagonal, gap_a[i, j], gap_b[i, j])
            best = max(best, match[i, j])
    return best


def test_descriptors_of_ubiquitin_match_published_values() -> None:
    """Human ubiquitin is 76 residues, 8.56 kDa, with a theoretical pI of 6.56."""
    result = describe(protein("ubiquitin", UBIQUITIN))
    assert result.length == 76
    assert result.molecular_weight == pytest.approx(8564.8, abs=0.5)
    assert result.isoelectric_point == pytest.approx(6.56, abs=0.02)
    assert sum(result.composition.values()) == pytest.approx(1)


def test_descriptors_are_withheld_when_residues_are_unknown() -> None:
    result = describe(protein("p", "MKXU"))
    assert result.molecular_weight is None
    assert result.composition["X"] == 0.25


def test_alignment_scores_match_an_independent_implementation() -> None:
    generator = np.random.default_rng(0)
    aligner = make_aligner()
    for _ in range(10):
        a = "".join(generator.choice(RESIDUES, 40))
        b = a[5:15] + a[18:35] + "".join(generator.choice(RESIDUES, 8))
        assert aligner.score(a, b) == reference_score(a, b)


def test_identity_and_coverage_by_hand() -> None:
    (hit,) = find_similar([protein("a", "GG" + UBIQUITIN), protein("b", UBIQUITIN)], 1e-3)
    assert (hit.identity, hit.coverage_b, hit.alignment_columns) == (1, 1, 76)
    assert hit.coverage_a == pytest.approx(76 / 78)
    # Deleting three residues leaves 73 identical positions in 76 columns.
    shorter = UBIQUITIN[:40] + UBIQUITIN[43:]
    (gapped,) = find_similar([protein("a", UBIQUITIN), protein("b", shorter)], 1e-3)
    assert gapped.identity == pytest.approx(73 / 76)
    assert gapped.coverage_a == gapped.coverage_b == 1


def test_unknown_residues_do_not_count_as_identical() -> None:
    masked = UBIQUITIN[:30] + "XXXXUUUU" + UBIQUITIN[38:]
    (hit,) = find_similar([protein("a", masked), protein("b", masked)], 1e-3)
    assert hit.identity == pytest.approx(68 / 76)


def test_unrelated_sequences_are_not_reported_as_similar() -> None:
    generator = np.random.default_rng(0)
    weights = np.array(
        [8.3, 1.4, 5.5, 6.7, 3.9, 7.1, 2.3, 5.9, 5.8, 9.7, 2.4, 4.1, 4.7, 3.9, 5.5, 6.6, 5.4,
         6.9, 1.1, 2.9]
    )  # fmt: skip
    chance = weights / weights.sum()
    unrelated = [
        protein(str(i), "".join(generator.choice(RESIDUES, 200, p=chance))) for i in range(60)
    ]
    assert find_similar(unrelated, 1e-3) == []
    # The E-value is the number of chance matches to expect over the whole comparison. Measured
    # over 10 cohorts like this one: 0.0 hits at E<=0.1, 0.4 at E<=1, 5.3 at E<=10, so the number
    # is honest and errs low by about half. The same holds at 100 and at 400 residues.
    assert 3 <= len(find_similar(unrelated, 10)) <= 15
    assert len(find_similar(unrelated, 1.0)) <= 2


def test_families_are_recovered(tmp_path: Path) -> None:
    data = generate_proteins(SyntheticProteinConfig(families=6, members=4))
    result = run(tmp_path, data)
    expected: dict[int, list[str]] = {}
    for name, family in data.families.items():
        expected.setdefault(family, []).append(name)
    assert sorted(result.clusters) == sorted(expected.values())
    assert result.compared_pairs == 24 * 23 // 2
    # A real family is linked all ways round, so the chain warning stays quiet.
    assert result.chained_clusters == 0
    assert all(entry.pairs_linked == entry.pairs for entry in result.cluster_linkage)
    assert run(tmp_path, data) == result


def test_clusters_respect_identity_and_coverage() -> None:
    def hit(a: str, b: str, identity: float, coverage: float) -> SimilarityHit:
        return SimilarityHit(
            sequence_a=a, sequence_b=b, identity=identity, coverage_a=1, coverage_b=coverage,
            alignment_columns=1, raw_score=1, bit_score=1, e_value=0,
        )  # fmt: skip

    hits = [hit("a", "b", 0.9, 1), hit("b", "c", 0.5, 0.9), hit("c", "d", 0.2, 1),
            hit("c", "e", 0.9, 0.1)]  # fmt: skip
    assert cluster(hits, ProteinConfig()) == [["a", "b", "c"]]


def test_excessive_comparisons_are_refused(tmp_path: Path) -> None:
    assert alignment_cells([protein("a", "MKT"), protein("b", "MK"), protein("c", "M")]) == 11
    data = generate_proteins(SyntheticProteinConfig())
    with pytest.raises(InvalidInputError, match="alignment cells"):
        run(tmp_path, data, max_alignment_cells=1000)
    without = run(tmp_path, data, max_alignment_cells=1000, similarity=False)
    assert (without.compared_pairs, without.hits) == (0, [])
    assert len(without.descriptors) == 20


def test_the_map_gathers_each_family_into_a_tight_group(tmp_path: Path) -> None:
    """Members of a family sit far closer to each other than to anything else."""
    data = generate_proteins(SyntheticProteinConfig(families=6, members=5, seed=5))
    result = run(tmp_path, data)
    placed = result.similarity_map
    assert placed is not None
    assert sorted(placed.names) == sorted(data.families)
    points = np.array(placed.coordinates)
    families = np.array([data.families[name] for name in placed.names])
    for family in sorted(set(families)):
        mine, theirs = points[families == family], points[families != family]
        within = np.linalg.norm(mine[:, None] - mine[None], axis=2).mean()
        between = np.linalg.norm(mine[:, None] - theirs[None], axis=2).mean()
        assert between > 10 * within

    # Two of the six families overlap in 2D, so allow a few in the wrong place.
    centres = {family: points[families == family].mean(axis=0) for family in set(families)}
    nearest = [
        min(centres, key=lambda other: float(np.linalg.norm(point - centres[other])))
        for point in points
    ]
    assert sum(
        found == family for found, family in zip(nearest, families, strict=True)
    ) >= 0.8 * len(families)


def test_the_map_measures_every_pair_including_the_unrelated_ones(tmp_path: Path) -> None:
    """A pair too weak to report still has a distance, or it could not be placed at all."""
    data = generate_proteins(SyntheticProteinConfig(families=4, members=3, seed=11))
    result = run(tmp_path, data)
    placed = result.similarity_map
    assert placed is not None
    assert len(placed.names) == result.sequence_count
    assert result.compared_pairs > len(result.hits), "some pairs are too weak to report"
    assert all(label.startswith("Cluster") or label == "No cluster" for label in placed.labels)
    # Two sequences of different families have no reported hit between them, and the map
    # still has to place them, further apart than two members of one family.
    points = {
        name: np.array(point) for name, point in zip(placed.names, placed.coordinates, strict=True)
    }
    first = [name for name in placed.names if data.families[name] == 0]
    second = [name for name in placed.names if data.families[name] == 1]
    within = np.linalg.norm(points[first[0]] - points[first[1]])
    between = np.linalg.norm(points[first[0]] - points[second[0]])
    assert between > within


def test_no_map_is_drawn_without_the_comparison(tmp_path: Path) -> None:
    data = generate_proteins(SyntheticProteinConfig(families=3, members=3, seed=2))
    assert run(tmp_path, data, similarity=False).similarity_map is None


def test_a_run_carries_what_the_reading_noticed(tmp_path: Path) -> None:
    """An engine's warnings start with the dataset check's own, which used to be dropped."""
    data = generate_proteins(SyntheticProteinConfig(families=2, members=2))
    data.write(tmp_path)
    # Repeat one sequence under another name, which the reading warns about.
    text = (tmp_path / FASTA_NAME).read_text()
    first = text.split(">")[1]
    (tmp_path / FASTA_NAME).write_text(text + ">copy_of_" + first)
    document = data.manifest.model_dump(mode="json")
    document["study"]["sample_count"] = None
    manifest = DatasetManifest.model_validate(document)

    output = ProteinSequenceEngine().run(
        ProteinConfig(), EngineInputs(manifest, {FASTA_NAME: tmp_path / FASTA_NAME})
    )
    result = output.result
    assert isinstance(result, ProteinResult)
    assert any("repeat another one under a different name" in notice for notice in result.warnings)


def test_the_sequence_report_carries_what_the_run_measured(tmp_path: Path) -> None:
    """The last engine report nothing had rendered in a test."""
    data = generate_proteins(SyntheticProteinConfig())
    data.write(tmp_path)
    inputs = EngineInputs(data.manifest, {FASTA_NAME: tmp_path / FASTA_NAME})
    output = ProteinSequenceEngine().run(ProteinConfig(), inputs)
    result = ProteinResult.model_validate(output.result.model_dump())
    report = ProteinSequenceEngine().render_report(
        output.result.model_dump(),
        data.manifest,
        {
            "run_id": "11111111-1111-4111-8111-111111111111",
            "dataset": {"version": 1, "files": [{"name": FASTA_NAME, "sha256": "a" * 64}]},
            "code": {"version": "0.1.0", "git_commit": None, "uncommitted_changes": False},
            "environment": {"python": "3.12.3", "platform": "linux", "packages": {}},
            "config": {},
        },
    )
    assert f"{result.sequence_count}" in report
    assert "## Limitations" in report
    for limitation in result.limitations:
        assert limitation in report
    first = result.descriptors[0]
    assert first.identifier in report


def _ladder(rungs: int, length: int, step: float, seed: int) -> list[ProteinSequence]:
    """Each rung a mutated copy of the one before, so neighbours match and the ends do not."""
    generator = np.random.default_rng(seed)
    current = generator.choice(RESIDUES, size=length)
    sequences = [protein("rung0", "".join(current))]
    for rung in range(1, rungs):
        current = current.copy()
        where = generator.choice(length, size=int(step * length), replace=False)
        current[where] = generator.choice(RESIDUES, size=where.size)
        sequences.append(protein(f"rung{rung}", "".join(current)))
    return sequences


def test_a_chained_cluster_says_how_little_of_it_met_the_rule(tmp_path: Path) -> None:
    # Six rungs 42% apart: neighbours clear the 30% identity rule and the far ends share nothing,
    # so single linkage puts all six in one cluster. Measured over four seeds: 9 of 15 pairs met
    # the rule every time, and the weakest pair in it ran from 0% to 27% identity.
    sequences = _ladder(6, 220, 0.42, 1)
    config = ProteinConfig()
    hits = find_similar(sequences, 10.0)
    (group,) = cluster(hits, config)
    assert len(group) == 6
    met, missing, weakest = how_linked(group, hits, config)
    assert met == 9
    assert missing == 1
    assert weakest < config.cluster_identity


def test_the_run_warns_that_a_cluster_is_a_chain(tmp_path: Path) -> None:
    data = generate_proteins(SyntheticProteinConfig(families=3, members=2))
    data.write(tmp_path)
    ladder = _ladder(6, 220, 0.42, 1)
    (tmp_path / FASTA_NAME).write_text(
        "".join(f">{item.identifier}\n{item.residues}\n" for item in ladder),
        encoding="utf-8",
        newline="\n",
    )
    inputs = EngineInputs(data.manifest, {FASTA_NAME: tmp_path / FASTA_NAME})
    result = ProteinSequenceEngine().run(ProteinConfig(max_e_value=10), inputs).result
    assert isinstance(result, ProteinResult)
    assert result.chained_clusters == 1
    (entry,) = result.cluster_linkage
    assert (entry.members, entry.pairs, entry.pairs_linked, entry.pairs_unmatched) == (6, 15, 9, 1)
    assert any("no significant match between them turned up" in note for note in result.warnings)
