"""Sequence descriptors and pairwise similarity."""

import math
from collections import Counter
from collections.abc import Sequence
from itertools import combinations, pairwise

import numpy as np
from Bio.Align import Alignment, PairwiseAligner, substitution_matrices
from Bio.SeqUtils.ProtParam import ProteinAnalysis
from numpy.typing import NDArray

from nexus.datasets.sequences import ProteinSequence
from nexus.engines.clustering import pairs_within, single_linkage
from nexus.engines.proteins.schemas import ProteinConfig, SequenceDescriptors, SimilarityHit

# Karlin-Altschul parameters that BLAST uses for BLOSUM62 with gap costs 11 and 1.
_LAMBDA = 0.267
_K = 0.041
# BLOSUM62 has no row for these residues.
_TO_UNKNOWN = str.maketrans("JOU", "XXX")


def describe(sequence: ProteinSequence) -> SequenceDescriptors:
    length = len(sequence.residues)
    composition = {
        residue: count / length for residue, count in sorted(Counter(sequence.residues).items())
    }
    values: dict[str, float | None] = dict.fromkeys(
        ("molecular_weight", "isoelectric_point", "gravy", "aromaticity", "instability_index")
    )
    if sequence.is_standard:
        analysis = ProteinAnalysis(sequence.residues)
        values = {
            "molecular_weight": analysis.molecular_weight(),
            "isoelectric_point": analysis.isoelectric_point(),
            "gravy": analysis.gravy(),
            "aromaticity": analysis.aromaticity(),
            "instability_index": analysis.instability_index(),
        }
    return SequenceDescriptors(
        identifier=sequence.identifier,
        description=sequence.description,
        length=length,
        composition=composition,
        **values,
    )


def make_aligner() -> PairwiseAligner:
    """Smith-Waterman with BLAST's default protein scoring."""
    return PairwiseAligner(
        mode="local",
        substitution_matrix=substitution_matrices.load("BLOSUM62"),
        # The first gap position pays for opening and extending: 11 + 1.
        open_gap_score=-12,
        extend_gap_score=-1,
    )


def alignment_cells(sequences: Sequence[ProteinSequence]) -> int:
    """Total work for all pairs: the sum of the length products."""
    lengths = [len(item.residues) for item in sequences]
    return (sum(lengths) ** 2 - sum(length**2 for length in lengths)) // 2


def _hit(
    a: ProteinSequence,
    b: ProteinSequence,
    alignment: Alignment,
    raw_score: float,
    bit_score: float,
    e_value: float,
) -> SimilarityHit:
    path = list(zip(*alignment.coordinates.tolist(), strict=True))
    identical = columns = 0
    for (a_start, b_start), (a_end, b_end) in pairwise(path):
        columns += max(a_end - a_start, b_end - b_start)
        if a_end > a_start and b_end > b_start:
            pairs = zip(alignment.target[a_start:a_end], alignment.query[b_start:b_end],
                        strict=True)  # fmt: skip
            # Two unknown residues are not evidence of identity.
            identical += sum(x == y != "X" for x, y in pairs)
    (a_first, b_first), (a_last, b_last) = path[0], path[-1]
    return SimilarityHit(
        sequence_a=a.identifier,
        sequence_b=b.identifier,
        identity=identical / columns,
        coverage_a=(a_last - a_first) / len(a.residues),
        coverage_b=(b_last - b_first) / len(b.residues),
        alignment_columns=columns,
        raw_score=raw_score,
        bit_score=bit_score,
        e_value=e_value,
    )


def compare_all(
    sequences: Sequence[ProteinSequence], max_e_value: float
) -> tuple[list[SimilarityHit], NDArray[np.float64]]:
    """Align every pair. Returns the significant hits, and a distance for every pair.

    Distance is 1 - score / sqrt(self_a * self_b). Not a true metric, but fine for drawing a map.
    """
    aligner = make_aligner()
    pairs = len(sequences) * (len(sequences) - 1) // 2
    hits = []
    residues = [item.residues.translate(_TO_UNKNOWN) for item in sequences]
    own = np.array([aligner.score(item, item) for item in residues], dtype=float)
    distances = np.zeros((len(sequences), len(sequences)))
    for i, j in combinations(range(len(sequences)), 2):
        # Scoring alone is much faster than also recovering the alignment.
        score = aligner.score(residues[i], residues[j])
        reference = math.sqrt(own[i] * own[j])
        gap = 1.0 - score / reference if reference > 0 else 1.0
        distances[i, j] = distances[j, i] = max(0.0, min(1.0, gap))
        search_space = len(residues[i]) * len(residues[j]) * pairs
        e_value = _K * search_space * math.exp(-_LAMBDA * score)
        if e_value <= max_e_value:
            bit_score = (_LAMBDA * score - math.log(_K)) / math.log(2)
            alignment = aligner.align(residues[i], residues[j])[0]
            hits.append(_hit(sequences[i], sequences[j], alignment, score, bit_score, e_value))
    return sorted(hits, key=lambda hit: -hit.bit_score), distances


def find_similar(sequences: Sequence[ProteinSequence], max_e_value: float) -> list[SimilarityHit]:
    """Just the hits."""
    return compare_all(sequences, max_e_value)[0]


def _links(hit: SimilarityHit, config: ProteinConfig) -> bool:
    return (
        hit.identity >= config.cluster_identity
        and min(hit.coverage_a, hit.coverage_b) >= config.cluster_coverage
    )


def cluster(hits: Sequence[SimilarityHit], config: ProteinConfig) -> list[list[str]]:
    """Single linkage. Singletons are left out."""
    close = [(hit.sequence_a, hit.sequence_b) for hit in hits if _links(hit, config)]
    return [group for group in single_linkage(close) if len(group) > 1]


def how_linked(
    group: Sequence[str], hits: Sequence[SimilarityHit], config: ProteinConfig
) -> tuple[int, int, float]:
    """Of a group's pairs: how many met the linking rule, how many have no significant match at
    all, and the weakest identity among them.

    Single linkage only needs a path, so a group can hold two sequences whose own comparison was
    never significant; those count as zero identity.
    """
    identities = {tuple(sorted((hit.sequence_a, hit.sequence_b))): hit.identity for hit in hits}
    linked = {
        tuple(sorted((hit.sequence_a, hit.sequence_b))) for hit in hits if _links(hit, config)
    }
    pairs = pairs_within(group)
    met = sum(pair in linked for pair in pairs)
    missing = sum(pair not in identities for pair in pairs)
    return met, missing, min((identities.get(pair, 0.0) for pair in pairs), default=0.0)
