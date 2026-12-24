"""Align structures by shape, roughly the way TM-align does.

Not a port: the seeds are gapless threadings, the sequence alignment and any stated secondary
structure.
"""

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

# TM-score's distance scale, from Zhang and Skolnick (2004). Below about 20 residues the
# published formula turns negative, and the convention is to hold it at this floor.
_MIN_SCALE = 0.5
_SCALE_OFFSET = 15.0
_SCALE_FACTOR = 1.24
_SCALE_SHIFT = 1.8
# The gap cost of the dynamic programme, in units of the per-pair score, which is at most
# one. TM-align uses -0.6; a pair must be worth more than this to be worth opening a gap.
_GAP = -0.6
_REFINEMENTS = 30
# Seeds: every gapless threading is scored, and this many of the best are refined.
_REFINED_SEEDS = 6
_MIN_SEED_PAIRS = 5
# How many of the next-best refined pairings are combined with the best one.
_COMBINED_SEEDS = 3


def superpose(
    first: NDArray[np.float64], second: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64], float]:
    """Kabsch: rotation, translation and RMSD. No reflections, so mirror images don't match."""
    first_centre, second_centre = first.mean(axis=0), second.mean(axis=0)
    left, right = first - first_centre, second - second_centre
    u, _, vt = np.linalg.svd(right.T @ left)
    correction = np.diag([1.0, 1.0, float(np.sign(np.linalg.det(u @ vt)))])
    rotation = np.asarray(u @ correction @ vt, dtype=float)
    moved = right @ rotation
    deviation = float(np.sqrt(((moved - left) ** 2).sum() / len(left)))
    return rotation, np.asarray(first_centre - second_centre @ rotation, dtype=float), deviation


def distance_scale(length: int) -> float:
    """TM-score's d0."""
    if length <= _SCALE_OFFSET:
        return _MIN_SCALE
    scale = _SCALE_FACTOR * (length - _SCALE_OFFSET) ** (1.0 / 3.0) - _SCALE_SHIFT
    return max(_MIN_SCALE, float(scale))


def tm_score(distances: NDArray[np.float64], length: int) -> float:
    """For pairs that are already superposed."""
    scale = distance_scale(length)
    return float(np.sum(1.0 / (1.0 + (distances / scale) ** 2)) / length)


def _align_rows(score: NDArray[np.float64], gap: float) -> NDArray[np.float64]:
    """Fill the DP matrix row by row, with free end gaps.

    The best cell along a row is a running maximum: max over k <= j of value[k] + (j - k) * gap, so
    no inner loop.
    """
    rows, columns = score.shape
    matrix = np.zeros((rows + 1, columns + 1))
    offsets = np.arange(columns + 1) * gap
    for row in range(1, rows + 1):
        diagonal = np.maximum(matrix[row - 1, :-1], 0.0) + score[row - 1]
        best = np.maximum(diagonal, matrix[row - 1, 1:] + gap)
        candidates = np.concatenate(([0.0], best))
        matrix[row] = np.maximum.accumulate(candidates - offsets) + offsets
    return matrix


def align_pairs(score: NDArray[np.float64], gap: float = _GAP) -> NDArray[np.int64]:
    """Best-scoring pairing with free end gaps. Keeps the order of both chains."""
    matrix = _align_rows(score, gap)
    flat = int(np.argmax(matrix))
    row, column = divmod(flat, matrix.shape[1])
    pairs = []
    # Plain floats and numpy's own tolerances: the walk back is tens of thousands of scalar
    # comparisons over a run, and np.isclose on a scalar costs more than the comparison.
    cells, scores = matrix.tolist(), score.tolist()
    while row > 0 and column > 0:
        value = cells[row][column]
        behind = max(cells[row - 1][column - 1], 0.0)
        if _close(value, behind + scores[row - 1][column - 1]):
            pairs.append((row - 1, column - 1))
            if cells[row - 1][column - 1] <= 0.0:
                break
            row, column = row - 1, column - 1
        elif _close(value, cells[row - 1][column] + gap):
            row -= 1
        else:
            column -= 1
    return np.asarray(pairs[::-1], dtype=np.int64).reshape(-1, 2)


def _close(first: float, second: float) -> bool:
    """np.isclose for two plain floats. The numpy one is slow in a tight loop."""
    return abs(first - second) <= 1e-8 + 1e-5 * abs(second)


def _superposed(
    first: NDArray[np.float64], second: NDArray[np.float64], pairs: NDArray[np.int64]
) -> NDArray[np.float64]:
    rotation, translation, _ = superpose(first[pairs[:, 0]], second[pairs[:, 1]])
    return np.asarray(second @ rotation + translation, dtype=float)


def _score_of(
    first: NDArray[np.float64],
    second: NDArray[np.float64],
    pairs: NDArray[np.int64],
    length: int,
) -> float:
    moved = _superposed(first, second, pairs)
    gaps = np.linalg.norm(first[pairs[:, 0]] - moved[pairs[:, 1]], axis=1)
    return tm_score(gaps, length)


def _threadings(rows: int, columns: int) -> list[NDArray[np.int64]]:
    """Every gapless offset of one chain along the other."""
    seeds = []
    for offset in range(-(rows - 1), columns):
        start = max(0, -offset)
        stop = min(rows, columns - offset)
        if stop - start >= _MIN_SEED_PAIRS:
            index = np.arange(start, stop)
            seeds.append(np.stack([index, index + offset], axis=1))
    return seeds


def _refine(
    first: NDArray[np.float64],
    second: NDArray[np.float64],
    seed: NDArray[np.int64],
    length: int,
) -> tuple[NDArray[np.int64], float]:
    """Superpose, re-pair, repeat until it settles."""
    scale = distance_scale(length)
    pairs, best = seed, _score_of(first, second, seed, length)
    current = seed
    for _ in range(_REFINEMENTS):
        moved = _superposed(first, second, current)
        gaps = np.linalg.norm(first[:, None, :] - moved[None, :, :], axis=2)
        proposal = align_pairs(1.0 / (1.0 + (gaps / scale) ** 2))
        if len(proposal) < _MIN_SEED_PAIRS:
            break
        if len(proposal) == len(current) and np.array_equal(proposal, current):
            break
        current = proposal
        score = _score_of(first, second, current, length)
        if score > best:
            pairs, best = current, score
    return pairs, best


def structural_alignment(
    first: NDArray[np.float64],
    second: NDArray[np.float64],
    extra_seeds: Sequence[NDArray[np.int64]] = (),
) -> tuple[NDArray[np.int64], float]:
    """Pairs and TM-score, normalised by the shorter chain."""
    length = min(len(first), len(second))
    seeds = _threadings(len(first), len(second))
    scored = sorted(
        ((_score_of(first, second, seed, length), index) for index, seed in enumerate(seeds)),
        reverse=True,
    )
    chosen = [seeds[index] for _, index in scored[:_REFINED_SEEDS]]
    chosen.extend(seed for seed in extra_seeds if len(seed) >= _MIN_SEED_PAIRS)
    refined = []
    for seed in chosen:
        pairs, score = _refine(first, second, seed, length)
        refined.append((score, pairs))
    refined.sort(key=lambda item: -item[0])
    best_score, best_pairs = refined[0] if refined else (0.0, np.zeros((0, 2), dtype=np.int64))
    # Start again from what two good pairings agree on, like TM-align does.
    for _, other in refined[1 : _COMBINED_SEEDS + 1]:
        shared = _agreed(best_pairs, other)
        if len(shared) < _MIN_SEED_PAIRS or len(shared) == len(best_pairs):
            continue
        pairs, score = _refine(first, second, shared, length)
        if score > best_score:
            best_pairs, best_score = pairs, score
    return best_pairs, best_score


def _agreed(first: NDArray[np.int64], second: NDArray[np.int64]) -> NDArray[np.int64]:
    """Pairs that both pairings contain."""
    if not len(first) or not len(second):
        return np.zeros((0, 2), dtype=np.int64)
    known = {(int(row[0]), int(row[1])) for row in second}
    kept = [row for row in first if (int(row[0]), int(row[1])) in known]
    return np.asarray(kept, dtype=np.int64).reshape(-1, 2)


# Cut points tried when looking for a circular permutation: enough to land near a real
# junction on a domain of a few hundred residues, few enough that the search costs seconds.
_PERMUTATION_CUTS = 12


def permuted_alignment(
    first: NDArray[np.float64],
    second: NDArray[np.float64],
    cuts: int = _PERMUTATION_CUTS,
) -> tuple[NDArray[np.int64], float, int]:
    """Try cutting the second chain and rejoining it, to catch circular permutations.

    Returns pairs in the original numbering, the TM-score and the cut. The caller decides if the
    gain is worth it.
    """
    residues = len(second)
    best_pairs, best_score, best_cut = np.zeros((0, 2), dtype=np.int64), 0.0, 0
    step = max(1, residues // max(1, cuts))
    for cut in range(step, residues, step):
        order = np.concatenate([np.arange(cut, residues), np.arange(cut)])
        pairs, score = structural_alignment(first, second[order])
        if score > best_score and len(pairs):
            mapped = pairs.copy()
            mapped[:, 1] = order[pairs[:, 1]]
            best_pairs, best_score, best_cut = mapped, score, cut
    return best_pairs, best_score, best_cut
