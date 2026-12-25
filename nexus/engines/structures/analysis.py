"""Superposition and shape descriptors for alpha carbon traces."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from Bio.Align import PairwiseAligner
from numpy.typing import NDArray

from nexus.datasets.secondary import HELIX, OTHER, STRAND
from nexus.datasets.structures import StructureChain
from nexus.engines.clustering import single_linkage
from nexus.engines.proteins.analysis import make_aligner
from nexus.engines.structures.alignment import (
    align_pairs,
    permuted_alignment,
    structural_alignment,
    superpose,
    tm_score,
)
from nexus.engines.structures.schemas import (
    ChainDescription,
    StatedElement,
    StructureConfig,
    StructurePair,
)

# i to i+4 is about 6.2 angstrom in a helix and 13 in a strand.
# A permuted alignment has more freedom, so it has to win by this much.
_PERMUTATION_GAIN = 0.1
# A same-fold pair that is not permuted pairs up end to end; a permuted one leaves a fifth to two
# fifths of the shorter chain out, because one piece is in the wrong place for an ordered match.
_PERMUTATION_LEFT_OUT = 0.1
_HELIX_SPAN = (5.0, 7.5)
_HELIX_OFFSET = 4
# Alpha carbons facing each other across a sheet sit about 4.8 angstrom apart, and a pairing is
# only a pairing if several residues in a row find their partner in order.
_SHEET_SPAN = (4.0, 6.2)
_PAIRED_RUN = 3


def radius_of_gyration(coordinates: NDArray[np.float64]) -> float:
    centred = coordinates - coordinates.mean(axis=0)
    return float(np.sqrt((centred**2).sum() / len(coordinates)))


def helix_fraction(coordinates: NDArray[np.float64]) -> float | None:
    """Share of residues with a helix-like distance to i+4."""
    if len(coordinates) <= _HELIX_OFFSET:
        return None
    spans = np.linalg.norm(coordinates[_HELIX_OFFSET:] - coordinates[:-_HELIX_OFFSET], axis=1)
    return float(np.mean((spans > _HELIX_SPAN[0]) & (spans < _HELIX_SPAN[1])))


def helical_residues(coordinates: NDArray[np.float64]) -> NDArray[np.bool_]:
    """Which residues sit inside a helix-like span."""
    inside = np.zeros(len(coordinates), dtype=bool)
    if len(coordinates) <= _HELIX_OFFSET:
        return inside
    spans = np.linalg.norm(coordinates[_HELIX_OFFSET:] - coordinates[:-_HELIX_OFFSET], axis=1)
    helical = (spans > _HELIX_SPAN[0]) & (spans < _HELIX_SPAN[1])
    for offset in range(_HELIX_OFFSET + 1):
        inside[offset : offset + len(helical)] |= helical
    return inside


def _runs(marks: str, code: str) -> list[tuple[int, int]]:
    """First and last index of each run of `code`."""
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for index, mark in enumerate(marks):
        if mark == code and start is None:
            start = index
        elif mark != code and start is not None:
            runs.append((start, index - 1))
            start = None
    if start is not None:
        runs.append((start, len(marks) - 1))
    return runs


def stated_helix_disagreements(
    chain: StructureChain, confirmed_above: float = 0.5
) -> list[StatedElement]:
    """Helices the file claims but its own coordinates don't show. Usually a renumbered chain or
    copied annotation.
    """
    if chain.secondary is None:
        return []
    inside = helical_residues(chain.coordinates)
    disagreeing: list[StatedElement] = []
    for start, end in _runs(chain.secondary, HELIX):
        if end >= len(inside):
            break
        confirmed = float(inside[start : end + 1].mean())
        if confirmed < confirmed_above:
            disagreeing.append(
                StatedElement(
                    element="helix",
                    first_residue=chain.residue_numbers[start],
                    last_residue=chain.residue_numbers[end],
                    residues=end - start + 1,
                    confirmed_fraction=confirmed,
                )
            )
    return disagreeing


def _in_register(left: NDArray[np.float64], right: NDArray[np.float64]) -> int:
    """Longest run of residues of one stretch whose partner in the other follows in order.

    A sheet is two strands side by side, so the test is not that some residues are close but
    that consecutive ones pair with consecutive ones, forward or backward.
    """
    if not len(left) or not len(right):
        return 0
    gaps = np.linalg.norm(left[:, None, :] - right[None, :, :], axis=2)
    nearest = gaps.argmin(axis=1)
    close = (gaps.min(axis=1) > _SHEET_SPAN[0]) & (gaps.min(axis=1) < _SHEET_SPAN[1])
    longest = run = 0
    for index in range(len(left)):
        if not close[index]:
            run = 0
            continue
        step = int(nearest[index] - nearest[index - 1]) if run else 0
        run = run + 1 if (not run or abs(step) == 1) else 1
        longest = max(longest, run)
    return longest


def _strand_stretches(chain: StructureChain) -> list[NDArray[np.float64]]:
    """The coordinates of each stated strand, for pairing against another chain's."""
    if chain.secondary is None:
        return []
    return [
        chain.coordinates[start : end + 1]
        for start, end in _runs(chain.secondary, STRAND)
        if end < len(chain.coordinates)
    ]


def unpaired_strands(
    chain: StructureChain, neighbours: Sequence[StructureChain] = ()
) -> tuple[list[StatedElement], int]:
    """Strands the file states that pair with no other strand anywhere it was given.

    A sheet is held together by its strands pairing, so a stated strand with no partner in the
    coordinates is worth naming. `neighbours` are the other chains of the same structure, where
    a strand's partner commonly is. Returns the lone ones, and how many found their partner only
    in another chain.
    """
    if chain.secondary is None:
        return [], 0
    runs = _runs(chain.secondary, STRAND)
    elsewhere = [stretch for other in neighbours for stretch in _strand_stretches(other)]
    lone: list[StatedElement] = []
    across = 0
    for index, (start, end) in enumerate(runs):
        if end >= len(chain.coordinates):
            break
        here = chain.coordinates[start : end + 1]
        best = max(
            (
                _in_register(here, chain.coordinates[other[0] : other[1] + 1])
                for position, other in enumerate(runs)
                if position != index
            ),
            default=0,
        )
        if best < _PAIRED_RUN and elsewhere:
            beside = max((_in_register(here, stretch) for stretch in elsewhere), default=0)
            if beside >= _PAIRED_RUN:
                across += 1
            best = max(best, beside)
        if best < _PAIRED_RUN:
            lone.append(
                StatedElement(
                    element="strand",
                    first_residue=chain.residue_numbers[start],
                    last_residue=chain.residue_numbers[end],
                    residues=end - start + 1,
                    confirmed_fraction=best / max(end - start + 1, 1),
                )
            )
    return lone, across


def stated_fraction(chain: StructureChain, code: str) -> float | None:
    """Share of residues the file puts in helices, or strands."""
    if chain.secondary is None:
        return None
    return chain.secondary.count(code) / len(chain.secondary)


def secondary_seed(first: StructureChain, second: StructureChain) -> NDArray[np.int64] | None:
    """Starting pairing from the stated secondary structure. None if either file has none."""
    if first.secondary is None or second.secondary is None:
        return None
    left = np.frombuffer(first.secondary.encode(), dtype="S1")
    right = np.frombuffer(second.secondary.encode(), dtype="S1")
    # Has to be a 2D mask, because the chains are different lengths.
    same = left[:, None] == right[None, :]
    score = (same & (left[:, None] != OTHER.encode())).astype(float)
    if not score.any():
        return None
    return align_pairs(score)


def describe(chain: StructureChain, neighbours: Sequence[StructureChain] = ()) -> ChainDescription:
    ends = float(np.linalg.norm(chain.coordinates[-1] - chain.coordinates[0]))
    lone, across = unpaired_strands(chain, neighbours)
    return ChainDescription(
        stated_helix_fraction=stated_fraction(chain, HELIX),
        stated_strand_fraction=stated_fraction(chain, STRAND),
        name=chain.name,
        structure=chain.structure,
        chain=chain.chain,
        length=len(chain),
        radius_of_gyration=radius_of_gyration(chain.coordinates),
        end_to_end_distance=ends,
        helix_fraction=helix_fraction(chain.coordinates),
        unconfirmed_helices=stated_helix_disagreements(chain),
        unpaired_strands=lone,
        strands_paired_across_chains=across,
    )


def paired_residues(
    first: StructureChain, second: StructureChain, aligner: PairwiseAligner
) -> NDArray[np.int64]:
    """Residue pairs from a global sequence alignment."""
    alignment = aligner.align(first.sequence, second.sequence)[0]
    pairs = [
        np.stack([np.arange(start, end), np.arange(other_start, other_start + end - start)], axis=1)
        for (start, end), (other_start, _) in zip(*alignment.aligned, strict=True)
    ]
    if not pairs:
        return np.zeros((0, 2), dtype=np.int64)
    return np.asarray(np.vstack(pairs), dtype=np.int64)


def compare(
    first: StructureChain,
    second: StructureChain,
    aligner: PairwiseAligner,
    config: StructureConfig,
) -> tuple[StructurePair | None, float | None]:
    """Pair, superpose, measure.

    The pair is None when too little aligns, the score is None when pairing by sequence.
    """
    by_sequence = paired_residues(first, second, aligner)
    shorter, longer = min(len(first), len(second)), max(len(first), len(second))
    score: float | None = None
    by_length: float | None = None
    permutation: int | None = None
    if config.pairing == "structure":
        seeds = [by_sequence]
        stated = secondary_seed(first, second)
        if stated is not None:
            seeds.append(stated)
        pairs, score = structural_alignment(
            first.coordinates, second.coordinates, extra_seeds=seeds
        )
        # Either where the straight alignment failed, or where it scored well but left a chunk
        # of the shorter chain unmatched: a fold whose pieces come in another order still
        # matches most of the way, and the score alone then hides the permutation entirely.
        # The search costs seconds, which is why it is not simply run on every pair.
        left_out = 1.0 - len(pairs) / shorter
        if (
            config.find_circular_permutations
            and (score < config.min_tm_score or left_out > _PERMUTATION_LEFT_OUT)
            and longer <= config.permutation_length_limit
        ):
            rotated, rotated_score, cut = permuted_alignment(first.coordinates, second.coordinates)
            if rotated_score >= score + _PERMUTATION_GAIN and len(rotated):
                pairs, score, permutation = rotated, rotated_score, cut
    else:
        pairs = by_sequence
    if len(pairs) < config.min_aligned_residues or len(pairs) < config.min_coverage * shorter:
        return None, score
    left, right = first.coordinates[pairs[:, 0]], second.coordinates[pairs[:, 1]]
    rotation, translation, deviation = superpose(left, right)
    if score is not None:
        gaps = np.linalg.norm(left - (right @ rotation + translation), axis=1)
        by_length = tm_score(gaps, longer)
    identical = sum(first.sequence[a] == second.sequence[b] for a, b in pairs)
    return StructurePair(
        first=first.name,
        second=second.name,
        aligned_residues=len(pairs),
        coverage=len(pairs) / shorter,
        sequence_identity=identical / len(pairs),
        rmsd=deviation,
        tm_score=score,
        tm_score_longer=by_length,
        circular_permutation_at=(
            int(second.residue_numbers[permutation]) if permutation is not None else None
        ),
        same_fold=(
            score >= config.min_tm_score if score is not None else deviation <= config.max_rmsd
        ),
    ), score


@dataclass(frozen=True)
class Comparison:
    pairs: list[StructurePair]
    compared: int
    distances: NDArray[np.float64] | None = None
    """One minus the TM-score of every pair, when every pair has one. A pair that matched
    over too little of the shorter chain is still placed: its superposition has a TM-score,
    which is what makes the matrix complete, and only the pair table drops it."""


def compare_all(chains: Sequence[StructureChain], config: StructureConfig) -> Comparison:
    aligner = make_aligner()
    aligner.mode = "global"
    # Ends of a chain that cannot be paired should not be penalised; the fold is inside.
    aligner.end_gap_score = 0.0
    pairs = []
    compared = 0
    scores = np.zeros((len(chains), len(chains)))
    every = True
    for index, first in enumerate(chains):
        for offset, second in enumerate(chains[index + 1 :], start=index + 1):
            if compared >= config.max_pairs:
                every = False
                break
            compared += 1
            result, score = compare(first, second, aligner, config)
            if result is not None:
                pairs.append(result)
            if score is None:
                every = False
            else:
                gap = max(0.0, min(1.0, 1.0 - score))
                scores[index, offset] = scores[offset, index] = gap
    distances = scores if every and len(chains) > 2 else None
    if config.pairing == "structure":
        pairs.sort(key=lambda pair: -(pair.tm_score or 0.0))
    else:
        pairs.sort(key=lambda pair: pair.rmsd)
    return Comparison(pairs=pairs, compared=compared, distances=distances)


def cluster(pairs: Sequence[StructurePair], names: Sequence[str]) -> list[str]:
    """Single linkage under the threshold. A chain that matches nothing gets its own cluster."""
    same = [(pair.first, pair.second) for pair in pairs if pair.same_fold]
    return [", ".join(group) for group in single_linkage(same, names)]
