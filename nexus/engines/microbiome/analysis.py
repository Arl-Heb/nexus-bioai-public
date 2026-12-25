"""Diversity, dissimilarity, ordination and differential abundance, from a count table."""

import itertools
import warnings
from collections.abc import Callable, Mapping, Sequence

import numpy as np
import pandas as pd
from numpy.random import Generator
from numpy.typing import NDArray
from scipy import stats
from scipy.spatial.distance import pdist, squareform

from nexus.core.errors import InvalidInputError
from nexus.engines.linearmodel import effect_table

Floats = NDArray[np.float64]


def rarefy(counts: pd.DataFrame, depth: int, seed: int) -> pd.DataFrame:
    """Subsample every sample to the same depth. A deeper sample shows more taxa just for being
    deeper.
    """
    generator = np.random.default_rng(seed)
    values = counts.to_numpy(dtype=np.int64)
    rarefied = np.zeros_like(values)
    for row, sample in enumerate(values):
        total = int(sample.sum())
        if total <= depth:
            rarefied[row] = sample
            continue
        # Draw `depth` reads from the sample's own reads, each read keeping its taxon.
        rarefied[row] = generator.multivariate_hypergeometric(sample, depth)
    return pd.DataFrame(rarefied, counts.index, counts.columns)


def proportions(counts: pd.DataFrame) -> pd.DataFrame:
    """Each sample's reads as shares of its own total. An empty sample stays all zero."""
    values = counts.to_numpy(dtype=float)
    totals = values.sum(axis=1, keepdims=True)
    shares = np.zeros_like(values)
    np.divide(values, totals, out=shares, where=totals > 0)
    return pd.DataFrame(shares, counts.index, counts.columns)


def _shares(counts: Floats) -> Floats:
    totals = counts.sum(axis=1, keepdims=True)
    shares = np.zeros_like(counts, dtype=float)
    np.divide(counts, totals, out=shares, where=totals > 0)
    return shares


def shannon(counts: Floats) -> Floats:
    """Shannon entropy, in nats."""
    shares = _shares(counts)
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(shares > 0, shares * np.log(shares), 0.0)
    return np.asarray(-terms.sum(axis=1), dtype=float)


def simpson(counts: Floats) -> Floats:
    """Gini-Simpson: the chance that two reads come from different taxa."""
    shares = _shares(counts)
    return np.asarray(1 - (shares**2).sum(axis=1), dtype=float)


def observed(counts: Floats) -> Floats:
    return np.asarray((counts > 0).sum(axis=1), dtype=float)


def evenness(counts: Floats) -> Floats:
    """Pielou's evenness."""
    richness = observed(counts)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.asarray(np.where(richness > 1, shannon(counts) / np.log(richness), 0.0), float)


def bray_curtis(counts: pd.DataFrame) -> Floats:
    """Bray-Curtis on proportions, so read depth doesn't count as a difference."""
    values = proportions(counts).to_numpy(dtype=float)
    # pdist keeps one value per pair. The full difference array ran to gigabytes. Empty samples
    # give 0/0, read as 0.
    condensed = pdist(values, metric="braycurtis")
    dissimilarity = squareform(np.nan_to_num(condensed, nan=0.0))
    return np.asarray(dissimilarity, dtype=float)


def _sum_of_squares(distances: Floats, groups: NDArray[np.int64]) -> tuple[float, float]:
    """Total and within-group."""
    samples = len(distances)
    squared = distances**2
    total = squared.sum() / (2 * samples)
    within = 0.0
    for group in np.unique(groups):
        members = groups == group
        size = int(members.sum())
        if size:
            within += squared[np.ix_(members, members)].sum() / (2 * size)
    return total, within


def permanova(
    distances: Floats,
    groups: NDArray[np.int64],
    permutations: int,
    seed: int,
    blocks: NDArray[np.int64] | None = None,
    within_blocks: bool = False,
) -> tuple[float, float, float]:
    """Anderson's PERMANOVA. Returns pseudo-F, the permutation p-value and R squared.

    `blocks` is the subject behind each sample: labels are shuffled a whole subject at a time, since
    repeats of one person aren't independent. `within_blocks` shuffles inside each subject instead,
    for paired designs.
    """
    samples = len(distances)
    levels = len(np.unique(groups))
    total, within = _sum_of_squares(distances, groups)
    between = total - within

    def statistic(assignment: NDArray[np.int64]) -> float:
        _, inside = _sum_of_squares(distances, assignment)
        return float((total - inside) / (levels - 1) / (inside / (samples - levels)))

    draw = _free_draw(groups)
    if blocks is not None:
        draw = _within_draw(groups, blocks) if within_blocks else _block_draw(groups, blocks)
    observed_f = statistic(groups)
    generator = np.random.default_rng(seed)
    extreme = 1
    for _ in range(permutations):
        if statistic(draw(generator)) >= observed_f:
            extreme += 1
    return observed_f, extreme / (permutations + 1), float(between / total)


def _gower(distances: Floats) -> Floats:
    """Gower-centred matrix; its trace is the total sum of squares."""
    samples = len(distances)
    centring = np.eye(samples) - np.ones((samples, samples)) / samples
    return np.asarray(-0.5 * centring @ (distances**2) @ centring, dtype=float)


def _hat(design: Floats) -> Floats:
    """Projection onto the design. Pseudo-inverse, because the design can be rank deficient."""
    return np.asarray(design @ np.linalg.pinv(design), dtype=float)


def _permutation_of(
    samples: int, blocks: NDArray[np.int64] | None
) -> Callable[[Generator], NDArray[np.int64]]:
    """A free shuffle, or whole subjects swapped for whole subjects."""
    if blocks is None:
        return lambda generator: np.asarray(generator.permutation(samples), dtype=np.int64)
    positions = [np.flatnonzero(blocks == subject) for subject in np.unique(blocks)]
    sizes = {len(index) for index in positions}
    if len(sizes) > 1:
        raise InvalidInputError(
            "Adjusting the separation test for covariates needs the same number of samples "
            "from every subject; a subject read more often than another cannot be swapped "
            "for it without changing what is permuted"
        )

    def draw(generator: Generator) -> NDArray[np.int64]:
        order = generator.permutation(len(positions))
        return np.concatenate([positions[index] for index in order]).astype(np.int64)

    return draw


def _explained_by(hat: Floats, matrix: Floats) -> float:
    """trace(HMH), which is trace(HM) for a projection. Quadratic instead of cubic, so 1000
    permutations stay cheap.
    """
    return float(np.sum(hat * matrix))


def added_term(
    distances: Floats,
    term: Floats,
    nuisance: Floats,
    degrees: int,
    permutations: int,
    seed: int,
    blocks: NDArray[np.int64] | None = None,
) -> tuple[float, float, float]:
    """What one block of the design adds on top of the rest.

    McArdle and Anderson (2001) sums of squares, with a Freedman-Lane permutation: shuffle what the
    other terms leave over, not the term itself, or the test is too optimistic when they are
    related. Returns pseudo-F, p and the share of the total.
    """
    gram = _gower(distances)
    samples = len(gram)
    full_design = np.column_stack([nuisance, term])
    nuisance_hat, full_hat = _hat(nuisance), _hat(full_design)
    rank = int(np.linalg.matrix_rank(full_design))

    def statistic(matrix: Floats) -> float:
        whole = _explained_by(full_hat, matrix)
        added = whole - _explained_by(nuisance_hat, matrix)
        left = float(np.trace(matrix)) - whole
        return float((added / degrees) / (left / (samples - rank)))

    observed = statistic(gram)
    residual = np.eye(samples) - nuisance_hat
    residuals = residual @ gram @ residual
    fitted = gram - residuals
    draw = _permutation_of(samples, blocks)
    generator = np.random.default_rng(seed)
    extreme = 1
    for _ in range(permutations):
        order = draw(generator)
        if statistic(fitted + residuals[np.ix_(order, order)]) >= observed:
            extreme += 1
    added = _explained_by(full_hat, gram) - _explained_by(nuisance_hat, gram)
    total = float(np.trace(gram))
    return observed, extreme / (permutations + 1), added / total if total else 0.0


def partial_permanova(
    distances: Floats,
    groups: NDArray[np.int64],
    covariates: Floats,
    permutations: int,
    seed: int,
    blocks: NDArray[np.int64] | None = None,
) -> tuple[float, float, float]:
    """PERMANOVA for the grouping, with the covariates already in the model."""
    indicator = np.eye(len(np.unique(groups)))[np.searchsorted(np.unique(groups), groups)]
    return added_term(
        distances,
        indicator,
        covariates,
        degrees=indicator.shape[1] - 1,
        permutations=permutations,
        seed=seed,
        blocks=blocks,
    )


def gradient_permanova(
    distances: Floats,
    values: Floats,
    nuisance: Floats,
    permutations: int,
    seed: int,
    blocks: NDArray[np.int64] | None = None,
) -> tuple[float, float, float]:
    """PERMANOVA for a number instead of a grouping. Scaling the column only helps the conditioning;
    it doesn't change the p-value.
    """
    centred = np.asarray(values, dtype=float) - float(np.mean(values))
    spread = float(np.std(centred))
    column = (centred / spread if spread else centred).reshape(-1, 1)
    return added_term(
        distances,
        column,
        nuisance,
        degrees=1,
        permutations=permutations,
        seed=seed,
        blocks=blocks,
    )


def _free_draw(groups: NDArray[np.int64]) -> Callable[[Generator], NDArray[np.int64]]:
    def draw(generator: Generator) -> NDArray[np.int64]:
        return np.asarray(generator.permutation(groups), dtype=np.int64)

    return draw


def _block_draw(
    groups: NDArray[np.int64], blocks: NDArray[np.int64]
) -> Callable[[Generator], NDArray[np.int64]]:
    """Shuffle the group labels between subjects, keeping each subject's samples together."""
    subjects, positions = np.unique(blocks, return_inverse=True)
    labels = np.asarray(
        [int(np.unique(groups[positions == index])[0]) for index in range(len(subjects))],
        dtype=np.int64,
    )

    def draw(generator: Generator) -> NDArray[np.int64]:
        return np.asarray(generator.permutation(labels)[positions], dtype=np.int64)

    return draw


def _within_draw(
    groups: NDArray[np.int64], blocks: NDArray[np.int64]
) -> Callable[[Generator], NDArray[np.int64]]:
    """Shuffle the group labels inside each subject, keeping every subject's own labels."""
    positions = [np.flatnonzero(blocks == subject) for subject in np.unique(blocks)]

    def draw(generator: Generator) -> NDArray[np.int64]:
        drawn = groups.copy()
        for index in positions:
            drawn[index] = generator.permutation(groups[index])
        return np.asarray(drawn, dtype=np.int64)

    return draw


def paired(first: pd.DataFrame, second: pd.DataFrame) -> pd.DataFrame:
    """Paired t-test per taxon. Rows are subjects, in the same order in both frames.

    The effect size is Cohen's dz, so it measures how consistent the change is, not how big.
    """
    if len(first) != len(second):
        raise ValueError("a paired comparison needs the same subjects on both sides")
    differences = first.to_numpy(dtype=float) - second.to_numpy(dtype=float)
    count = len(differences)
    mean = differences.mean(axis=0)
    spread = differences.std(axis=0, ddof=1)
    testable = spread > 0
    error = np.where(testable, spread / np.sqrt(count), np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        statistic = np.where(testable, mean / error, np.nan)
        effect = np.where(testable, mean / spread, np.nan)
    table = pd.DataFrame(
        {
            "mean_first": first.mean().to_numpy(),
            "mean_second": second.mean().to_numpy(),
            "difference": mean,
            "effect_size": effect,
            "statistic": statistic,
            "p_value": 2 * stats.t.sf(np.abs(statistic), count - 1),
        },
        index=first.columns,
    )
    tested = table["p_value"].notna()
    table["q_value"] = np.nan
    table.loc[tested, "q_value"] = stats.false_discovery_control(table.loc[tested, "p_value"])
    return table


def repeated_measures(
    frames: Sequence[pd.DataFrame], *, order: Sequence[int] | None = None
) -> pd.DataFrame:
    """Repeated-measures F per taxon, for three or more conditions on the same subjects.

    Greenhouse-Geisser corrected, because taxa rarely satisfy sphericity. The effect size is partial
    eta squared, which isn't comparable with the plain one from `one_way`.

    `order` gives the positions of the frames in the order the conditions were measured, which
    lets the difference be split into a trend along that order and whatever is left of it. A
    drift with time and a difference between treatments look identical without that split, and
    the caller has to say what the order is because nothing in the counts carries it.
    """
    if len(frames) < 3:
        raise ValueError("repeated_measures needs at least three conditions")
    counts = {len(frame) for frame in frames}
    if len(counts) != 1:
        raise ValueError("a repeated-measures comparison needs the same subjects in every frame")
    columns = frames[0].columns
    values = np.stack([frame.to_numpy(dtype=float) for frame in frames], axis=1)
    subjects, conditions = values.shape[0], values.shape[1]
    if subjects < 3:
        raise ValueError("a repeated-measures comparison needs at least three subjects")
    grand = values.mean(axis=(0, 1))
    condition_means = values.mean(axis=0)
    subject_means = values.mean(axis=1)
    between = subjects * ((condition_means - grand) ** 2).sum(axis=0)
    by_subject = conditions * ((subject_means - grand) ** 2).sum(axis=0)
    total = ((values - grand) ** 2).sum(axis=(0, 1))
    error = total - between - by_subject
    # Floating point can leave a residual of -1e-18 on a taxon that varies not at all.
    error = np.where(error < 0, 0.0, error)
    degrees = conditions - 1
    error_degrees = (subjects - 1) * degrees
    with np.errstate(divide="ignore", invalid="ignore"):
        statistic = (between / degrees) / (error / error_degrees)
        explained = between / (between + error)
    epsilon = _sphericity(values)
    testable = error > 0
    p_values = np.where(
        testable,
        stats.f.sf(statistic, epsilon * degrees, epsilon * error_degrees),
        np.nan,
    )
    table = pd.DataFrame(
        {
            "statistic": np.where(testable, statistic, np.nan),
            "explained_fraction": np.where(testable, explained, np.nan),
            "epsilon": np.where(testable, epsilon, np.nan),
            "p_value": p_values,
        },
        index=columns,
    )
    if order is not None:
        if sorted(order) != list(range(conditions)):
            raise ValueError("the order has to name every condition exactly once")
        table = table.join(
            _trend_terms(values[:, list(order), :], between, error, error_degrees, epsilon, columns)
        )
    tested = table["p_value"].notna()
    table["q_value"] = np.nan
    table.loc[tested, "q_value"] = stats.false_discovery_control(table.loc[tested, "p_value"])
    return table


def crossover(
    frames: Sequence[pd.DataFrame],
    periods: Sequence[Sequence[int]] | NDArray[np.int64],
    *,
    carry_over: bool = True,
    carry_over_periods: int = 1,
) -> pd.DataFrame:
    """Condition effects in a crossover, with what the period before left behind.

    `frames` are the conditions, rows lined up by subject, as `repeated_measures` takes them.
    `periods` says, per subject, which period they were in that condition: row `s`, column `c`
    is the place of condition `c` in subject `s`'s own sequence. That is what makes a crossover
    different from a plain repeated-measures design, where everybody follows one order and a
    carry-over cannot be separated from the condition at all.

    The model is subject, condition and the condition that came immediately before, fitted by
    least squares per taxon; the first period of each subject carries nothing. Without
    `carry_over` it is subject and condition alone, which is the same comparison
    `repeated_measures` makes without its sphericity correction.

    `carry_over_periods=2` also holds what the period before that left behind, for an effect
    that outlasts one period. It needs four conditions: with three, only the last period of a
    subject has a condition two places back, and the term is estimated from almost nothing
    (decision 226).
    """
    if len(frames) < 3:
        raise ValueError("a crossover comparison needs at least three conditions")
    if carry_over_periods not in (1, 2):
        raise ValueError("a carry-over is held for one period or two")
    if carry_over_periods == 2 and len(frames) < 4:
        raise ValueError(
            "holding a carry-over for two periods needs at least four conditions: with three, "
            "only each subject's last period has a condition two places back"
        )
    counts = {len(frame) for frame in frames}
    if len(counts) != 1:
        raise ValueError("a crossover comparison needs the same subjects in every condition")
    values = np.stack([frame.to_numpy(dtype=float) for frame in frames], axis=1)
    subjects, conditions = values.shape[0], values.shape[1]
    places = np.asarray(periods, dtype=int)
    if places.shape != (subjects, conditions):
        raise ValueError("periods needs one place per subject per condition")
    for row in places:
        if sorted(row.tolist()) != list(range(conditions)):
            raise ValueError("each subject's periods have to name every condition exactly once")
    if len(np.unique(places, axis=0)) < 2:
        raise ValueError(
            "every subject followed the same order, so nothing separates a carry-over from the "
            "condition itself; this is a repeated-measures design, not a crossover"
        )
    before = _preceding(places)
    subject_terms = _dummies(np.repeat(np.arange(subjects), conditions), subjects)
    condition_terms = _dummies(np.tile(np.arange(conditions), subjects), conditions)
    # -1 is the first period, which nothing precedes, so it is the level left out.
    carried = _dummies(before.reshape(-1) + 1, conditions + 1)
    observations = values.reshape(subjects * conditions, -1)
    constant = np.ones((subjects * conditions, 1))
    without_condition = [constant, subject_terms]
    full = [constant, subject_terms, condition_terms]
    if carry_over:
        without_condition.append(carried)
        full.append(carried)
        if carry_over_periods == 2:
            lingering = _dummies(_two_back(places).reshape(-1) + 1, conditions + 1)
            without_condition.append(lingering)
            full.append(lingering)
    rss_full, rank_full = _residuals(np.hstack(full), observations)
    rss_plain, rank_plain = _residuals(np.hstack(without_condition), observations)
    if carry_over and rank_full - rank_plain < conditions - 1:
        # A cyclic rotation does this: every subject meets condition c after the same one, so
        # the two terms are the same column and no arithmetic can tell them apart.
        raise ValueError(
            "these sequences do not separate a carry-over from the condition itself: a "
            "condition has to follow more than one other condition across the subjects"
        )
    error_degrees = subjects * conditions - rank_full
    table = _effect_rows(
        rss_plain, rss_full, rank_full - rank_plain, error_degrees, frames[0].columns
    )
    if carry_over:
        rss_no_carry, rank_no_carry = _residuals(
            np.hstack([constant, subject_terms, condition_terms]), observations
        )
        table = table.join(
            _effect_rows(
                rss_no_carry,
                rss_full,
                rank_full - rank_no_carry,
                error_degrees,
                frames[0].columns,
            ).add_prefix("carry_over_")
        )
    tested = table["p_value"].notna()
    table["q_value"] = np.nan
    table.loc[tested, "q_value"] = stats.false_discovery_control(table.loc[tested, "p_value"])
    return table


def carry_over_confounding(periods: Sequence[Sequence[int]] | NDArray[np.int64]) -> float:
    """How much of a condition the sequences let the carry-over explain, at worst.

    A design can be estimable and still useless: in a rotation of one order every condition
    follows the same one for all but the first subject, which leaves the two terms almost the
    same column. Measured on that design, the condition is called in 1% of planted taxa against
    52% with sequences drawn per subject, so it is worth saying rather than discovering.
    """
    places = np.asarray(periods, dtype=int)
    subjects, conditions = places.shape
    subject_terms = _dummies(np.repeat(np.arange(subjects), conditions), subjects)
    condition_terms = _dummies(np.tile(np.arange(conditions), subjects), conditions)
    carried = _dummies(_preceding(places).reshape(-1) + 1, conditions + 1)
    others = np.hstack([np.ones((subjects * conditions, 1)), subject_terms, carried])
    worst = 0.0
    for column in range(condition_terms.shape[1]):
        target = condition_terms[:, column : column + 1]
        left, _ = _residuals(others, target)
        spread = float(((target - target.mean()) ** 2).sum())
        if spread > 0:
            worst = max(worst, 1.0 - float(left[0]) / spread)
    return worst


def _preceding(places: NDArray[np.int64]) -> NDArray[np.int64]:
    """Which condition each subject had in the period before this one, or -1 for the first."""
    subjects, conditions = places.shape
    before = np.full((subjects, conditions), -1, dtype=int)
    for subject in range(subjects):
        order = np.argsort(places[subject])
        for place in range(1, conditions):
            before[subject, order[place]] = int(order[place - 1])
    return before


def _two_back(places: NDArray[np.int64]) -> NDArray[np.int64]:
    """Which condition each subject had two periods ago, or -1 where there was none."""
    subjects, conditions = places.shape
    back = np.full((subjects, conditions), -1, dtype=int)
    for subject in range(subjects):
        order = np.argsort(places[subject])
        for place in range(2, conditions):
            back[subject, order[place]] = int(order[place - 2])
    return back


def _dummies(levels: NDArray[np.int64], count: int) -> NDArray[np.float64]:
    """Indicator columns with the first level left out, so the design keeps its rank."""
    columns = np.zeros((len(levels), max(count - 1, 0)))
    for index in range(1, count):
        columns[:, index - 1] = levels == index
    return columns


def _residuals(
    design: NDArray[np.float64], observations: NDArray[np.float64]
) -> tuple[NDArray[np.float64], int]:
    """Residual sum of squares per column, and the rank the fit actually used."""
    solution, _, rank, _ = np.linalg.lstsq(design, observations, rcond=None)
    left = observations - design @ solution
    return np.asarray((left**2).sum(axis=0), dtype=float), int(rank)


def _effect_rows(
    restricted: NDArray[np.float64],
    full: NDArray[np.float64],
    degrees: int,
    error_degrees: int,
    columns: pd.Index,
) -> pd.DataFrame:
    """An F per taxon for what the extra terms account for."""
    testable = (full > 0) & (degrees > 0) & (error_degrees > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        statistic = ((restricted - full) / max(degrees, 1)) / (full / max(error_degrees, 1))
        explained = (restricted - full) / np.where(restricted > 0, restricted, np.nan)
    statistic = np.where(testable, np.maximum(statistic, 0.0), np.nan)
    return pd.DataFrame(
        {
            "statistic": statistic,
            "explained_fraction": np.where(testable, explained, np.nan),
            "p_value": np.where(
                testable, stats.f.sf(statistic, max(degrees, 1), max(error_degrees, 1)), np.nan
            ),
        },
        index=columns,
    )


def _trend_terms(
    values: NDArray[np.float64],
    between: NDArray[np.float64],
    error: NDArray[np.float64],
    error_degrees: int,
    epsilon: NDArray[np.float64],
    columns: pd.Index,
) -> pd.DataFrame:
    """A straight line along the conditions, and the difference that is not that line.

    The trend is a contrast, so each subject contributes one number and the test is a one-sample
    t on those. That needs no sphericity correction: a single contrast has one variance and
    nothing to be unequal with. What is left of the difference is tested the corrected way, on
    the same error term as the whole comparison.
    """
    subjects, conditions = values.shape[0], values.shape[1]
    scores = np.arange(conditions, dtype=float)
    scores -= scores.mean()
    per_subject = np.einsum("i,sit->st", scores, values)
    spread = per_subject.std(axis=0, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        trend = per_subject.mean(axis=0) / (spread / np.sqrt(subjects))
    trend_p = np.where(spread > 0, 2.0 * stats.t.sf(np.abs(trend), subjects - 1), np.nan)
    # The straight line's share of the difference between the conditions.
    trend_sum_of_squares = subjects * per_subject.mean(axis=0) ** 2 / (scores**2).sum()
    left = np.clip(between - trend_sum_of_squares, 0.0, None)
    remaining_degrees = conditions - 2
    with np.errstate(divide="ignore", invalid="ignore"):
        beyond = (left / remaining_degrees) / (error / error_degrees)
    beyond_p = np.where(
        error > 0,
        stats.f.sf(beyond, epsilon * remaining_degrees, epsilon * error_degrees),
        np.nan,
    )
    return pd.DataFrame(
        {
            "trend_statistic": np.where(spread > 0, trend, np.nan),
            "trend_p_value": trend_p,
            "trend_fraction": np.where(
                between > 0, np.clip(trend_sum_of_squares / between, 0.0, 1.0), np.nan
            ),
            "beyond_trend_statistic": np.where(error > 0, beyond, np.nan),
            "beyond_trend_p_value": beyond_p,
        },
        index=columns,
    )


def _sphericity(values: NDArray[np.float64]) -> NDArray[np.float64]:
    """Greenhouse-Geisser epsilon for each column of a (subjects, conditions, columns) array. Never
    below 1/(k-1).
    """
    subjects, conditions = values.shape[0], values.shape[1]
    centred = values - values.mean(axis=0)
    covariance = np.einsum("sit,sjt->ijt", centred, centred) / (subjects - 1)
    diagonal = np.einsum("iit->t", covariance) / conditions
    grand = covariance.mean(axis=(0, 1))
    rows = covariance.mean(axis=1)
    numerator = conditions**2 * (diagonal - grand) ** 2
    denominator = (conditions - 1) * (
        (covariance**2).sum(axis=(0, 1))
        - 2 * conditions * (rows**2).sum(axis=0)
        + conditions**2 * grand**2
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        epsilon = numerator / denominator
    lowest = 1.0 / (conditions - 1)
    return np.asarray(np.clip(np.nan_to_num(epsilon, nan=lowest), lowest, 1.0), dtype=float)


def paired_difference(first: Sequence[float], second: Sequence[float]) -> tuple[float, float]:
    differences = np.asarray(first, dtype=float) - np.asarray(second, dtype=float)
    spread = float(differences.std(ddof=1)) if len(differences) > 1 else 0.0
    mean = float(differences.mean())
    if spread == 0.0:
        return mean, float("nan")
    statistic = mean / (spread / np.sqrt(len(differences)))
    return mean, float(2 * stats.t.sf(abs(statistic), len(differences) - 1))


def centred_log_ratio(counts: pd.DataFrame) -> pd.DataFrame:
    """CLR in log2, with zeros replaced by half a read."""
    values = counts.to_numpy(dtype=float)
    values = np.where(values > 0, values, 0.5)
    logs = np.log2(values)
    return pd.DataFrame(logs - logs.mean(axis=1, keepdims=True), counts.index, counts.columns)


def welch(first: pd.DataFrame, second: pd.DataFrame) -> pd.DataFrame:
    """Welch's t-test per taxon, with Hedges' g and a false discovery rate."""
    n1, n2 = len(first), len(second)
    m1, m2 = first.mean(), second.mean()
    v1, v2 = first.var(ddof=1), second.var(ddof=1)
    testable = v1 + v2 > 0
    se1, se2 = v1 / n1, v2 / n2
    error = np.sqrt(se1 + se2).where(testable)
    freedom = (se1 + se2) ** 2 / (se1**2 / (n1 - 1) + se2**2 / (n2 - 1))
    difference = m1 - m2
    pooled = np.sqrt(((n1 - 1) * v1 + (n2 - 1) * v2) / (n1 + n2 - 2))
    correction = 1 - 3 / (4 * (n1 + n2) - 9)
    table = pd.DataFrame(
        {
            "mean_first": m1,
            "mean_second": m2,
            "difference": difference,
            "effect_size": (difference / pooled * correction).where(testable),
            "p_value": 2 * stats.t.sf((difference / error).abs(), freedom),
        }
    )
    tested = table["p_value"].notna()
    table["q_value"] = np.nan
    table.loc[tested, "q_value"] = stats.false_discovery_control(table.loc[tested, "p_value"])
    return table


LOG_COUNTS_FLOOR = 0.5
"""A zero count becomes half a read before the logarithm, as the CLR does."""


def log_counts(counts: pd.DataFrame) -> pd.DataFrame:
    """Log2 counts with zeros floored. No CLR here."""
    values = counts.to_numpy(dtype=float)
    return pd.DataFrame(
        np.log2(np.where(values > 0, values, LOG_COUNTS_FLOOR)), counts.index, counts.columns
    )


def bias_corrected(first: pd.DataFrame, second: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """Compare log counts after removing the difference in sampling fraction, as in ANCOM-BC.

    The shift is the median of the per-taxon differences, so it assumes most taxa didn't change.
    If most did, this is worse than no correction. The paper's own three-normal mixture was built
    and measured against this median and is not here; decision 201 says what it did. Returns the
    table and the shift in log2 units.
    """
    first_logs, second_logs = log_counts(first), log_counts(second)
    table = welch(first_logs, second_logs)
    shift = float(np.nanmedian(table["difference"].to_numpy()))
    n1, n2 = len(first_logs), len(second_logs)
    v1, v2 = first_logs.var(ddof=1), second_logs.var(ddof=1)
    se1, se2 = v1 / n1, v2 / n2
    testable = v1 + v2 > 0
    error = np.sqrt(se1 + se2).where(testable)
    freedom = (se1 + se2) ** 2 / (se1**2 / (n1 - 1) + se2**2 / (n2 - 1))
    corrected = table["difference"] - shift
    pooled = np.sqrt(((n1 - 1) * v1 + (n2 - 1) * v2) / (n1 + n2 - 2))
    table["difference"] = corrected
    table["effect_size"] = (corrected / pooled).where(testable)
    table["p_value"] = 2 * stats.t.sf((corrected / error).abs(), freedom)
    tested = table["p_value"].notna()
    table["q_value"] = np.nan
    table.loc[tested, "q_value"] = stats.false_discovery_control(table.loc[tested, "p_value"])
    return table, shift


FRACTION_TAXA = 10
"""Taxa a sample must have reads for before its sampling fraction is estimated at all."""


def sampling_fractions(counts: pd.DataFrame) -> pd.Series:
    """Each sample's own sampling fraction, in log2, as the median of how far its log counts sit
    from the cohort's.
    """
    values = counts.to_numpy(dtype=float)
    present = values > 0
    with np.errstate(divide="ignore"):
        logs = np.where(present, np.log2(np.where(present, values, 1.0)), np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        middle = np.nanmedian(logs, axis=0)
        fractions = np.nanmedian(logs - middle, axis=1)
    # The median of a handful of taxa is the handful, not the sample.
    enough = present.sum(axis=1) >= FRACTION_TAXA
    return pd.Series(np.where(enough & np.isfinite(fractions), fractions, 0.0), counts.index)


def bias_corrected_model(
    counts: pd.DataFrame, design: pd.DataFrame, *, label: str = "label"
) -> tuple[pd.DataFrame, pd.Series]:
    """The bias-corrected test with covariates: the sampling fraction as a term of the model."""
    if len(counts) != len(design):
        raise ValueError("the counts and the design have to hold the same samples")
    fractions = sampling_fractions(counts)
    adjusted = log_counts(counts).sub(fractions, axis=0)
    return effect_table(adjusted, design, label), fractions


def bias_corrected_one_way(frames: Sequence[pd.DataFrame]) -> tuple[pd.DataFrame, pd.Series]:
    """The bias-corrected test over three or more groups, by the same offset."""
    if len(frames) < 3:
        raise ValueError("bias_corrected_one_way needs at least three groups")
    everything = pd.concat(frames)
    fractions = sampling_fractions(everything)
    adjusted = log_counts(everything).sub(fractions, axis=0)
    pieces = []
    start = 0
    for frame in frames:
        pieces.append(adjusted.iloc[start : start + len(frame)])
        start += len(frame)
    return one_way(pieces), fractions


MONTE_CARLO_DRAWS = 128
"""Compositions drawn per sample. ALDEx2 uses 128 by default and so does this."""


def _separation(first: Floats, second: Floats, generator: np.random.Generator) -> Floats:
    """ALDEx2's effect size: the median gap between random cross-group pairs, over the within-group
    spread. Unlike a p-value it doesn't grow with the cohort.
    """
    rows = min(len(first), len(second))
    if rows < 2:
        return np.full(first.shape[1], np.nan)
    left = first[generator.permutation(len(first))[:rows]]
    right = second[generator.permutation(len(second))[:rows]]
    between = right - left
    # The dispersion of a pair is the larger of the two samples' distances from their own
    # group's middle, so a wide group cannot be made to look tight by a narrow partner.
    within = np.maximum(
        np.abs(left - np.median(first, axis=0)), np.abs(right - np.median(second, axis=0))
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        ratios = np.where(within > 0, between / within, np.nan)
    separation: Floats = np.nanmedian(ratios, axis=0)
    return separation


EXHAUSTIVE_PAIRS = 2_500
"""Most cross-group pairs the exhaustive separation will take on, per draw.

Fifty samples a group. The work is every pair times every taxon times every draw, so this is
where it stops being seconds; above it the engine says so and samples pairs instead.
"""


def _separation_all_pairs(first: Floats, second: Floats) -> Floats:
    """The same ratio as `_separation`, over every cross-group pair instead of a sample of them.

    The pairing then adds nothing of its own, so what is left of the spread across the draws is
    the drawn composition alone. Taxa are taken in blocks because the pairs are a square.
    """
    if len(first) < 2 or len(second) < 2:
        return np.full(first.shape[1], np.nan)
    first_middle = np.median(first, axis=0)
    second_middle = np.median(second, axis=0)
    block = max(1, 2_000_000 // max(len(first) * len(second), 1))
    found = np.empty(first.shape[1])
    for start in range(0, first.shape[1], block):
        stop = min(start + block, first.shape[1])
        left, right = first[:, start:stop], second[:, start:stop]
        between = right[:, None, :] - left[None, :, :]
        within = np.maximum(
            np.abs(left - first_middle[start:stop])[None, :, :],
            np.abs(right - second_middle[start:stop])[:, None, :],
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            ratios = np.where(within > 0, between / within, np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            found[start:stop] = np.nanmedian(ratios.reshape(-1, stop - start), axis=0)
    return found


def _percentile(values: Floats, percentile: float) -> Floats:
    """Percentile down the draws. An all-missing column stays missing."""
    with warnings.catch_warnings():
        # A taxon whose separation is undefined in every draw is a column of NaN, which is a
        # question with no answer rather than a fault; numpy says so loudly for each column.
        warnings.simplefilter("ignore", RuntimeWarning)
        found: Floats = np.nanpercentile(values, percentile, axis=0)
    return found


def monte_carlo_clr(
    first: pd.DataFrame,
    second: pd.DataFrame,
    *,
    draws: int = MONTE_CARLO_DRAWS,
    seed: int = 0,
    pairing: str = "sampled",
) -> pd.DataFrame:
    """ALDEx2: draw compositions from a Dirichlet (counts + 0.5), CLR each draw, test each draw.

    Reports the median p and the mean q, so a taxon that only passes in some draws fails.
    `separation_low` and `separation_high` are the 5th and 95th percentiles over the draws, not a
    confidence interval.

    `pairing` is how the separation pairs samples across the groups: "sampled", as ALDEx2 does
    it, or "exhaustive", every pair, which leaves the spread across the draws holding the drawn
    composition alone.
    """
    if pairing not in ("sampled", "exhaustive"):
        raise ValueError("pairing is 'sampled' or 'exhaustive'")
    taxa = list(first.columns)
    if list(second.columns) != taxa:
        raise ValueError("both groups have to hold the same taxa in the same order")
    generator = np.random.default_rng(seed)
    counts = np.vstack([first.to_numpy(dtype=float), second.to_numpy(dtype=float)])
    n1 = len(first)
    differences = np.empty((draws, len(taxa)))
    effects = np.empty((draws, len(taxa)))
    p_values = np.empty((draws, len(taxa)))
    q_values = np.empty((draws, len(taxa)))
    separations = np.empty((draws, len(taxa)))
    means = np.empty((draws, 2, len(taxa)))
    for draw in range(draws):
        sampled = generator.gamma(counts + 0.5, 1.0)
        sampled = sampled / sampled.sum(axis=1, keepdims=True)
        logs = np.log2(sampled)
        clr = logs - logs.mean(axis=1, keepdims=True)
        table = welch(pd.DataFrame(clr[:n1], columns=taxa), pd.DataFrame(clr[n1:], columns=taxa))
        differences[draw] = table["difference"].to_numpy(dtype=float)
        effects[draw] = table["effect_size"].to_numpy(dtype=float)
        p_values[draw] = table["p_value"].to_numpy(dtype=float)
        q_values[draw] = table["q_value"].to_numpy(dtype=float)
        means[draw, 0] = table["mean_first"].to_numpy(dtype=float)
        means[draw, 1] = table["mean_second"].to_numpy(dtype=float)
        separations[draw] = (
            _separation_all_pairs(clr[:n1], clr[n1:])
            if pairing == "exhaustive"
            else _separation(clr[:n1], clr[n1:], generator)
        )
    return pd.DataFrame(
        {
            "mean_first": np.nanmedian(means[:, 0, :], axis=0),
            "mean_second": np.nanmedian(means[:, 1, :], axis=0),
            "difference": np.nanmedian(differences, axis=0),
            "effect_size": np.nanmedian(effects, axis=0),
            "sample_separation": np.nanmedian(separations, axis=0),
            "separation_low": _percentile(separations, 5.0),
            "separation_high": _percentile(separations, 95.0),
            "draw_spread": np.nanstd(differences, axis=0, ddof=1),
            "p_value": np.nanmedian(p_values, axis=0),
            "q_value": np.nanmean(q_values, axis=0),
        },
        index=pd.Index(taxa, name=first.columns.name),
    )


def monte_carlo_one_way(
    frames: Sequence[pd.DataFrame],
    *,
    draws: int = MONTE_CARLO_DRAWS,
    seed: int = 0,
) -> pd.DataFrame:
    """The same draws for three or more groups, with one-way ANOVA.

    The CLR has to run on the whole cohort at once, not per group. No separation here: it pairs
    samples from two groups.
    """
    if len(frames) < 3:
        raise ValueError("monte_carlo_one_way needs at least three groups")
    taxa = list(frames[0].columns)
    for frame in frames[1:]:
        if list(frame.columns) != taxa:
            raise ValueError("every group has to hold the same taxa in the same order")
    generator = np.random.default_rng(seed)
    counts = np.vstack([frame.to_numpy(dtype=float) for frame in frames])
    edges = np.cumsum([0, *(len(frame) for frame in frames)])
    statistics = np.empty((draws, len(taxa)))
    explained = np.empty((draws, len(taxa)))
    p_values = np.empty((draws, len(taxa)))
    q_values = np.empty((draws, len(taxa)))
    for draw in range(draws):
        sampled = generator.gamma(counts + 0.5, 1.0)
        sampled = sampled / sampled.sum(axis=1, keepdims=True)
        logs = np.log2(sampled)
        clr = logs - logs.mean(axis=1, keepdims=True)
        table = one_way(
            [
                pd.DataFrame(clr[start:stop], columns=taxa)
                for start, stop in itertools.pairwise(edges)
            ]
        )
        statistics[draw] = table["statistic"].to_numpy(dtype=float)
        explained[draw] = table["explained_fraction"].to_numpy(dtype=float)
        p_values[draw] = table["p_value"].to_numpy(dtype=float)
        q_values[draw] = table["q_value"].to_numpy(dtype=float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return pd.DataFrame(
            {
                "statistic": np.nanmedian(statistics, axis=0),
                "explained_fraction": np.nanmedian(explained, axis=0),
                "explained_spread": np.nanstd(explained, axis=0, ddof=1),
                "p_value": np.nanmedian(p_values, axis=0),
                "q_value": np.nanmean(q_values, axis=0),
            },
            index=pd.Index(taxa, name=frames[0].columns.name),
        )


def monte_carlo_pairwise(
    by_count: Mapping[str, pd.DataFrame],
    taxa: Sequence[str],
    *,
    draws: int = MONTE_CARLO_DRAWS,
    seed: int = 0,
) -> pd.DataFrame:
    """Every pair of groups inside the same draws, so the follow-up is as cautious as the omnibus
    test. FDR covers all pairs and taxa together.
    """
    names = list(by_count)
    wanted = list(taxa)
    if not names or not wanted:
        return pairwise({name: frame.iloc[:0] for name, frame in by_count.items()}, wanted)
    generator = np.random.default_rng(seed)
    counts = np.vstack([by_count[name].to_numpy(dtype=float) for name in names])
    columns = list(by_count[names[0]].columns)
    edges = np.cumsum([0, *(len(by_count[name]) for name in names)])
    gathered: list[pd.DataFrame] = []
    for _ in range(draws):
        sampled = generator.gamma(counts + 0.5, 1.0)
        sampled = sampled / sampled.sum(axis=1, keepdims=True)
        logs = np.log2(sampled)
        clr = logs - logs.mean(axis=1, keepdims=True)
        drawn = {
            name: pd.DataFrame(clr[start:stop], columns=columns)
            for name, start, stop in zip(names, edges[:-1], edges[1:], strict=True)
        }
        gathered.append(pairwise(drawn, wanted))
    stacked = pd.concat(gathered)
    keys = ["taxon_id", "first_group", "second_group"]
    middle = stacked.groupby(keys, sort=False).agg(
        mean_first=("mean_first", "median"),
        mean_second=("mean_second", "median"),
        difference=("difference", "median"),
        effect_size=("effect_size", "median"),
        p_value=("p_value", "median"),
        q_value=("q_value", "mean"),
    )
    return middle.reset_index().sort_values(["q_value", "taxon_id"], kind="stable")


def monte_carlo_model(
    counts: pd.DataFrame,
    design: pd.DataFrame,
    *,
    label: str = "label",
    draws: int = MONTE_CARLO_DRAWS,
    seed: int = 0,
) -> pd.DataFrame:
    """The drawn-composition test with covariates: a linear model per draw. `counts` and `design`
    must have their rows in the same order.
    """
    if len(counts) != len(design):
        raise ValueError("the counts and the design have to hold the same samples")
    generator = np.random.default_rng(seed)
    taxa = list(counts.columns)
    observed = counts.to_numpy(dtype=float)
    effects = np.empty((draws, len(taxa)))
    standardised = np.empty((draws, len(taxa)))
    p_values = np.empty((draws, len(taxa)))
    q_values = np.empty((draws, len(taxa)))
    for draw in range(draws):
        sampled = generator.gamma(observed + 0.5, 1.0)
        sampled = sampled / sampled.sum(axis=1, keepdims=True)
        logs = np.log2(sampled)
        clr = pd.DataFrame(
            logs - logs.mean(axis=1, keepdims=True), index=counts.index, columns=taxa
        )
        fitted = effect_table(clr, design, label)
        effects[draw] = fitted["effect"].to_numpy(dtype=float)
        standardised[draw] = fitted["standardised_effect"].to_numpy(dtype=float)
        p_values[draw] = fitted["p_value"].to_numpy(dtype=float)
        q_values[draw] = fitted["q_value"].to_numpy(dtype=float)
    with warnings.catch_warnings():
        # A taxon that no draw could test is all-NaN, which is reported as NaN, not an error.
        warnings.simplefilter("ignore", RuntimeWarning)
        return pd.DataFrame(
            {
                "difference": np.nanmedian(effects, axis=0),
                "effect_size": np.nanmedian(standardised, axis=0),
                "draw_spread": np.nanstd(effects, axis=0, ddof=1),
                "p_value": np.nanmedian(p_values, axis=0),
                "q_value": np.nanmean(q_values, axis=0),
            },
            index=pd.Index(taxa, name=counts.columns.name),
        )


def contamination(samples: pd.DataFrame, blanks: pd.DataFrame) -> pd.DataFrame:
    """Score each taxon against the blanks, two ways.

    Prevalence (decontam's Fisher test) misses a contaminant that is in every sample; the share of
    reads catches those. The p-values are not corrected on purpose: these are warnings, not
    findings.
    """
    in_samples = (samples > 0).sum()
    in_blanks = (blanks > 0).sum().reindex(in_samples.index, fill_value=0)
    sample_shares = samples.div(samples.sum(axis=1), axis=0).mean()
    blank_shares = (
        blanks.div(blanks.sum(axis=1), axis=0).mean().reindex(in_samples.index, fill_value=0.0)
    )
    scores = []
    for taxon in in_samples.index:
        table = [
            [int(in_blanks[taxon]), int(len(blanks) - in_blanks[taxon])],
            [int(in_samples[taxon]), int(len(samples) - in_samples[taxon])],
        ]
        scores.append(float(stats.fisher_exact(table, alternative="greater").pvalue))
    # A taxon in neither has no ratio to speak of; the floor keeps it at zero rather than
    # letting two tiny numbers divide into a large one.
    floor = 1e-6
    return pd.DataFrame(
        {
            "in_samples": in_samples,
            "in_blanks": in_blanks,
            "sample_prevalence": in_samples / len(samples),
            "blank_prevalence": in_blanks / len(blanks),
            "sample_share": sample_shares,
            "blank_share": blank_shares,
            "share_ratio": (blank_shares + floor) / (sample_shares + floor),
            "prevalence_score": scores,
        },
        index=in_samples.index,
    )


def concentration_contamination(
    samples: pd.DataFrame, concentrations: pd.Series, minimum_samples: int = 8
) -> pd.DataFrame:
    """decontam's frequency test: kit DNA is a fixed mass, so its share falls as the sample's DNA
    rises.

    On log axes a contaminant has slope -1 and a real taxon slope 0; the two fits are compared with
    an F ratio. decontam uses a likelihood ratio, so its numbers will differ. Taxa in fewer than
    `minimum_samples` samples score 1.0.
    """
    if len(samples) != len(concentrations):
        raise ValueError("concentration must be given for every sample")
    if (concentrations <= 0).any():
        raise ValueError("concentration must be positive to take its logarithm")
    totals = samples.sum(axis=1)
    frequencies = samples.div(totals.where(totals > 0, 1.0), axis=0)
    logged = np.log10(concentrations.to_numpy(dtype=float))
    present = (samples > 0).sum()
    scores: list[float] = []
    slopes: list[float] = []
    for taxon in samples.columns:
        seen = frequencies[taxon] > 0
        count = int(seen.sum())
        if count < max(minimum_samples, 3):
            scores.append(1.0)
            slopes.append(float("nan"))
            continue
        response = np.log10(frequencies.loc[seen, taxon].to_numpy(dtype=float))
        predictor = logged[seen.to_numpy()]
        centred = predictor - predictor.mean()
        # Each model keeps its intercept free, so each residual is measured against its own
        # mean once the fixed slope has been taken out.
        flat = response - response.mean()
        falling = response + predictor
        falling = falling - falling.mean()
        contaminant_error = float(np.sum(falling**2))
        real_error = float(np.sum(flat**2))
        if contaminant_error <= 0.0:
            scores.append(0.0)
        else:
            ratio = real_error / contaminant_error
            scores.append(float(stats.f.sf(ratio, count - 1, count - 1)))
        spread = float(np.sum(centred**2))
        slopes.append(float(np.sum(centred * response) / spread) if spread > 0 else float("nan"))
    return pd.DataFrame(
        {
            "in_samples": present,
            "fitted_slope": slopes,
            "frequency_score": scores,
        },
        index=samples.columns,
    )


def one_way(frames: Sequence[pd.DataFrame]) -> pd.DataFrame:
    """One-way ANOVA per taxon, with eta squared and a false discovery rate."""
    if len(frames) < 3:
        raise ValueError("one_way needs at least three groups")
    columns = frames[0].columns
    values = [frame.to_numpy(dtype=float) for frame in frames]
    counts = np.asarray([len(frame) for frame in frames], dtype=float)
    means = np.stack([group.mean(axis=0) for group in values])
    grand = np.concatenate(values, axis=0).mean(axis=0)
    between = (counts[:, None] * (means - grand) ** 2).sum(axis=0)
    within = np.stack(
        [((group - mean) ** 2).sum(axis=0) for group, mean in zip(values, means, strict=True)]
    ).sum(axis=0)
    groups = len(frames)
    samples = float(counts.sum())
    with np.errstate(divide="ignore", invalid="ignore"):
        statistic = (between / (groups - 1)) / (within / (samples - groups))
        explained = between / (between + within)
    testable = within > 0
    p_values = np.where(testable, stats.f.sf(statistic, groups - 1, samples - groups), np.nan)
    table = pd.DataFrame(
        {
            "statistic": np.where(testable, statistic, np.nan),
            "explained_fraction": np.where(testable, explained, np.nan),
            "p_value": p_values,
        },
        index=columns,
    )
    tested = table["p_value"].notna()
    table["q_value"] = np.nan
    table.loc[tested, "q_value"] = stats.false_discovery_control(table.loc[tested, "p_value"])
    return table


def pairwise(
    by_group: Mapping[str, pd.DataFrame], taxa: Sequence[str], *, within_subject: bool = False
) -> pd.DataFrame:
    """Welch between every pair of groups, for the taxa one_way found. FDR covers all of them
    together.

    Not Tukey, which assumes equal variances. Set `within_subject` when rows are the same people in
    each group. Differences are first group minus second.
    """
    names = list(by_group)
    rows = []
    for index, first in enumerate(names):
        for second in names[index + 1 :]:
            left, right = by_group[first][list(taxa)], by_group[second][list(taxa)]
            table = (
                paired(left, right).drop(columns=["q_value", "statistic"])
                if within_subject
                else welch(left, right).drop(columns=["q_value"])
            )
            table["first_group"], table["second_group"] = first, second
            rows.append(table.reset_index(names="taxon_id"))
    if not rows:
        return pd.DataFrame(
            columns=[
                "taxon_id",
                "mean_first",
                "mean_second",
                "difference",
                "effect_size",
                "p_value",
                "first_group",
                "second_group",
                "q_value",
            ]
        )
    combined = pd.concat(rows, ignore_index=True)
    tested = combined["p_value"].notna()
    combined["q_value"] = np.nan
    combined.loc[tested, "q_value"] = stats.false_discovery_control(combined.loc[tested, "p_value"])
    return combined.sort_values(["q_value", "taxon_id"], kind="stable")


def stratum_imbalance(groups: NDArray[np.int64], strata: NDArray[np.int64]) -> float:
    """The widest gap between two groups in the share of their samples holding one covariate level.
    1.0 means a level belongs to one group alone.
    """
    widest = 0.0
    for stratum in np.unique(strata):
        shares = [
            float(((strata == stratum) & (groups == level)).sum() / max((groups == level).sum(), 1))
            for level in np.unique(groups)
        ]
        widest = max(widest, max(shares) - min(shares))
    return widest


LEAST_IN_A_CELL = 3  # two samples sit either side of their own middle, so a cell of two reads 0


def dispersion(
    distances: Floats,
    groups: NDArray[np.int64],
    permutations: int,
    seed: int,
    blocks: NDArray[np.int64] | None = None,
    within_blocks: bool = False,
    keep_negative: bool = False,
    strata: NDArray[np.int64] | None = None,
    cell_centres: bool = False,
) -> tuple[float, float, Floats, float, Floats]:
    """PERMDISP: are the groups equally spread around their centres?

    Worth running beside PERMANOVA, which also reacts to a difference in spread. Bray-Curtis isn't
    Euclidean, so some axes are imaginary; `keep_negative` subtracts them as Anderson (2006) does.
    `strata` holds a covariate still: labels are drawn within it, and with `cell_centres` the
    distance is measured to the centre of the sample's own group and stratum rather than the
    group's. Returns F, p, the mean distance per group, the share held by negative eigenvalues and
    each sample's own distance.
    """
    if strata is not None and blocks is not None:
        raise ValueError(
            "a dispersion test is permuted within subjects or within a covariate, not both"
        )
    if cell_centres and strata is None:
        raise ValueError("a centre per cell needs the strata the cells are cut by")
    squared = distances**2
    samples = len(squared)
    centring = np.eye(samples) - np.ones((samples, samples)) / samples
    gram = -0.5 * centring @ squared @ centring
    values, vectors = np.linalg.eigh(gram)
    positive = values > 1e-12
    negative = values < -1e-12
    coordinates = vectors[:, positive] * np.sqrt(values[positive])
    imaginary = vectors[:, negative] * np.sqrt(-values[negative])
    negative_share = float(
        -values[negative].sum() / np.abs(values).sum() if np.abs(values).sum() > 0 else 0.0
    )
    levels = np.unique(groups)

    def spread(assignment: NDArray[np.int64]) -> Floats:
        away = np.zeros(samples)
        if cell_centres and strata is not None:
            # A cell's own middle, so a covariate that moves where samples sit does not read as
            # spread. The group's label still has to travel with the sample for the statistic.
            cells = [
                (assignment == level) & (strata == stratum)
                for level in levels
                for stratum in np.unique(strata)
            ]
        else:
            cells = [assignment == level for level in levels]
        for members in cells:
            if not members.any():
                continue
            centre = coordinates[members].mean(axis=0)
            real = np.sum((coordinates[members] - centre) ** 2, axis=1)
            if not keep_negative or not imaginary.size:
                away[members] = np.sqrt(real)
                continue
            # Subtracted, because these axes have negative squared length. abs() is Anderson's, for
            # when they win.
            centre_imaginary = imaginary[members].mean(axis=0)
            unreal = np.sum((imaginary[members] - centre_imaginary) ** 2, axis=1)
            away[members] = np.sqrt(np.abs(real - unreal))
        return away

    def statistic(assignment: NDArray[np.int64]) -> float:
        away = spread(assignment)
        grand = away.mean()
        between = sum(
            float((assignment == level).sum()) * (away[assignment == level].mean() - grand) ** 2
            for level in levels
        )
        within = sum(
            float(((away[assignment == level] - away[assignment == level].mean()) ** 2).sum())
            for level in levels
        )
        if within <= 0:
            return float("inf")
        return float((between / (len(levels) - 1)) / (within / (samples - len(levels))))

    observed = statistic(groups)
    if strata is not None:
        draw = _within_draw(groups, strata)
    elif blocks is None:
        draw = _free_draw(groups)
    else:
        draw = _within_draw(groups, blocks) if within_blocks else _block_draw(groups, blocks)
    generator = np.random.default_rng(seed)
    extreme = 1
    for _ in range(permutations):
        if statistic(draw(generator)) >= observed:
            extreme += 1
    away = spread(groups)
    means = np.asarray([away[groups == level].mean() for level in levels], dtype=float)
    return observed, extreme / (permutations + 1), means, negative_share, away


COMPOSITION_TAXA = 8  # the measured eight-colour set; more bands than colours cannot be read
COMPOSITION_SAMPLES = 150


def composition(
    counts: pd.DataFrame,
    groups: pd.Series,
    *,
    taxa: int = COMPOSITION_TAXA,
    maximum_samples: int = COMPOSITION_SAMPLES,
) -> tuple[list[str], list[tuple[str, str, list[float]]]]:
    """Shares of the commonest taxa per sample, with the rest lumped together. Needs rarefied
    counts.
    """
    totals = counts.sum(axis=1).to_numpy(dtype=float)
    totals[totals == 0] = 1.0
    shares = counts.to_numpy(dtype=float) / totals[:, None]
    mean_share = shares.mean(axis=0)
    chosen = list(np.argsort(-mean_share)[:taxa])
    names = [str(counts.columns[index]) for index in chosen]
    leading = shares[:, chosen[0]] if chosen else np.zeros(len(counts))
    order = sorted(
        range(len(counts)),
        key=lambda row: (str(groups.iloc[row]), -float(leading[row]), str(counts.index[row])),
    )
    kept = _thinned(order, groups, maximum_samples)
    rows = [
        (
            str(counts.index[row]),
            str(groups.iloc[row]),
            [float(shares[row, index]) for index in chosen]
            + [float(max(0.0, 1.0 - shares[row, chosen].sum()))],
        )
        for row in kept
    ]
    return names, rows


def _thinned(order: list[int], groups: pd.Series, maximum: int) -> list[int]:
    """Every nth sample above the cap, so each group keeps its share."""
    if len(order) <= maximum:
        return order
    step = len(order) / maximum
    return [order[int(index * step)] for index in range(maximum)]
