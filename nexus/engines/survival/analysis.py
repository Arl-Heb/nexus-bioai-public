"""Kaplan-Meier, log-rank, Cox and friends.

Written by hand; the tests check several of them against lifelines. None of it is a prognosis for
anyone.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy import stats

Floats = NDArray[np.float64]
_MAX_ROUNDS = 50
_TOLERANCE = 1e-9
# A coefficient beyond this is reported as it is but marked: the partial likelihood is flat
# out there, and a hazard ratio of e to the twentieth is a separation, not an estimate.
SEPARATION_LIMIT = 20.0


@dataclass(frozen=True)
class SurvivalCurve:
    times: Floats
    survival: Floats
    at_risk: NDArray[np.int64]
    events: NDArray[np.int64]
    lower: Floats
    """Lower end of a 95 per cent interval, by Greenwood's variance on the log-log scale."""
    upper: Floats

    @property
    def median(self) -> float:
        """NaN if the curve never reaches a half."""
        reached = np.flatnonzero(self.survival <= 0.5)
        return float(self.times[reached[0]]) if len(reached) else float("nan")

    def at(self, time: float) -> float:
        """Value of the last step at or before `time`."""
        before = np.flatnonzero(self.times <= time)
        return float(self.survival[before[-1]]) if len(before) else 1.0


def kaplan_meier(times: Floats, events: NDArray[np.int64]) -> SurvivalCurve:
    """`events` is 1 for an event, 0 for censored.

    The interval is Greenwood's on the log-log scale, which keeps it between 0 and 1.
    """
    times = np.asarray(times, dtype=float)
    events = np.asarray(events, dtype=np.int64)
    if len(times) != len(events):
        raise ValueError("every time needs an event indicator")
    if len(times) == 0:
        raise ValueError("a survival curve needs at least one observation")
    if np.any(times < 0):
        raise ValueError("a time to an event cannot be negative")
    if not set(np.unique(events).tolist()) <= {0, 1}:
        raise ValueError("the event indicator is 1 for an event and 0 for a censored time")

    order = np.argsort(times, kind="stable")
    times, events = times[order], events[order]
    distinct = np.unique(times[events == 1])
    if len(distinct) == 0:
        # Nobody had the event: the estimate never falls, and saying so is the honest answer.
        return SurvivalCurve(
            times=np.array([float(times.max())]),
            survival=np.array([1.0]),
            at_risk=np.array([len(times)], dtype=np.int64),
            events=np.array([0], dtype=np.int64),
            lower=np.array([1.0]),
            upper=np.array([1.0]),
        )
    at_risk = np.array([int((times >= time).sum()) for time in distinct], dtype=np.int64)
    happened = np.array(
        [int(((times == time) & (events == 1)).sum()) for time in distinct], dtype=np.int64
    )
    survival = np.cumprod(1.0 - happened / at_risk)
    # Greenwood's variance of the log of the estimate, summed over the event times so far.
    safe = np.where(at_risk > happened, at_risk * (at_risk - happened), np.nan)
    pieces = np.cumsum(np.where(np.isnan(safe), np.nan, happened / safe))
    with np.errstate(divide="ignore", invalid="ignore"):
        logged = np.log(np.where(survival > 0, survival, np.nan))
        spread = np.sqrt(pieces) / np.abs(logged)
        factor = np.exp(1.96 * spread)
        lower = np.where(survival > 0, survival**factor, 0.0)
        upper = np.where(survival > 0, survival ** (1.0 / factor), 0.0)
    return SurvivalCurve(
        times=distinct,
        survival=survival,
        at_risk=at_risk,
        events=happened,
        lower=np.clip(np.nan_to_num(lower, nan=0.0), 0.0, 1.0),
        upper=np.clip(np.nan_to_num(upper, nan=1.0), 0.0, 1.0),
    )


@dataclass(frozen=True)
class LogRank:
    statistic: float
    p_value: float
    degrees: int
    observed: dict[str, int]
    expected: dict[str, float]

    @property
    def ratios(self) -> dict[str, float]:
        """Observed over expected events. Above 1 means the group did worse."""
        return {
            name: (
                self.observed[name] / self.expected[name]
                if self.expected[name] > 0
                else float("nan")
            )
            for name in self.observed
        }


def log_rank(
    times: Floats, events: NDArray[np.int64], groups: NDArray[np.str_] | list[str]
) -> LogRank:
    """Log-rank test for two or more groups. Weak when the curves cross."""
    times = np.asarray(times, dtype=float)
    events = np.asarray(events, dtype=np.int64)
    labels = np.asarray(groups, dtype=str)
    if not (len(times) == len(events) == len(labels)):
        raise ValueError("times, events and groups must describe the same observations")
    names = sorted(set(labels.tolist()))
    if len(names) < 2:
        raise ValueError("comparing survival needs at least two groups")

    distinct = np.unique(times[events == 1])
    size = len(names) - 1
    difference = np.zeros(size)
    covariance = np.zeros((size, size))
    observed = {name: int(((labels == name) & (events == 1)).sum()) for name in names}
    expected = dict.fromkeys(names, 0.0)
    for time in distinct:
        at_risk = np.array([float(((times >= time) & (labels == name)).sum()) for name in names])
        total_risk = at_risk.sum()
        happened = np.array(
            [float(((times == time) & (events == 1) & (labels == name)).sum()) for name in names]
        )
        total_events = happened.sum()
        if total_risk <= 1 or total_events == 0:
            continue
        share = at_risk / total_risk
        for index, name in enumerate(names):
            expected[name] += total_events * share[index]
        difference += happened[:size] - total_events * share[:size]
        # The hypergeometric covariance of the events in each group at this time.
        scale = total_events * (total_risk - total_events) / (total_risk - 1.0)
        covariance += scale * (np.diag(share[:size]) - np.outer(share[:size], share[:size]))
    if not np.any(covariance):
        return LogRank(
            statistic=0.0, p_value=1.0, degrees=size, observed=observed, expected=expected
        )
    statistic = float(difference @ np.linalg.pinv(covariance) @ difference)
    return LogRank(
        statistic=statistic,
        p_value=float(stats.chi2.sf(statistic, size)),
        degrees=size,
        observed=observed,
        expected=expected,
    )


@dataclass(frozen=True)
class CoxFit:
    coefficients: Floats
    standard_errors: Floats
    covariance: Floats
    """Covariance of the coefficients, the inverse of the observed information."""
    log_likelihood: float
    rounds: int
    converged: bool
    separated: bool
    """Whether a coefficient ran past the point where the likelihood is flat."""

    @property
    def hazard_ratios(self) -> Floats:
        return np.exp(self.coefficients)

    @property
    def z_scores(self) -> Floats:
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(
                self.standard_errors > 0, self.coefficients / self.standard_errors, np.nan
            )

    @property
    def p_values(self) -> Floats:
        return np.asarray(2.0 * stats.norm.sf(np.abs(self.z_scores)), dtype=float)


def _partial(
    predictors: Floats,
    times: Floats,
    events: NDArray[np.int64],
    beta: Floats,
    entry: Floats | None = None,
) -> tuple[float, Floats, Floats]:
    """Breslow's partial log-likelihood, its gradient and second derivative.

    `entry` is when each row starts being at risk. It's zero unless follow-up was cut into periods.
    """
    scores = predictors @ beta
    # Subtracting the largest score changes nothing in the likelihood's ratios and keeps the
    # exponential from overflowing when a coefficient is large.
    weights = np.exp(scores - scores.max())
    value = 0.0
    gradient = np.zeros(predictors.shape[1])
    hessian = np.zeros((predictors.shape[1], predictors.shape[1]))
    for time in np.unique(times[events == 1]):
        at_risk = times >= time if entry is None else (times >= time) & (entry < time)
        failing = at_risk & (times == time) & (events == 1)
        count = int(failing.sum())
        risk_weights = weights[at_risk]
        total = float(risk_weights.sum())
        risk_rows = predictors[at_risk]
        weighted = risk_weights @ risk_rows
        mean = weighted / total
        value += float(scores[failing].sum()) - count * (float(np.log(total)) + scores.max())
        gradient += predictors[failing].sum(axis=0) - count * mean
        second = (risk_rows * risk_weights[:, None]).T @ risk_rows / total
        hessian -= count * (second - np.outer(mean, mean))
    return value, gradient, hessian


def cox(
    predictors: Floats,
    times: Floats,
    events: NDArray[np.int64],
    entry: Floats | None = None,
) -> CoxFit:
    """Cox model by Newton-Raphson, Breslow ties.

    With perfect separation the coefficient runs off to infinity, so it stops at SEPARATION_LIMIT
    and says so.
    """
    predictors = np.atleast_2d(np.asarray(predictors, dtype=float))
    if predictors.shape[0] != len(times):
        predictors = predictors.T
    times = np.asarray(times, dtype=float)
    events = np.asarray(events, dtype=np.int64)
    if predictors.shape[0] != len(times) or len(times) != len(events):
        raise ValueError("every observation needs its predictors, its time and its indicator")
    if int(events.sum()) == 0:
        raise ValueError("a proportional hazards model needs at least one event")

    beta = np.zeros(predictors.shape[1])
    hessian = np.zeros((predictors.shape[1], predictors.shape[1]))
    value = 0.0
    rounds = 0
    converged = False
    for rounds in range(1, _MAX_ROUNDS + 1):  # noqa: B007 - the count is wanted afterwards
        value, gradient, hessian = _partial(predictors, times, events, beta, entry)
        if np.allclose(gradient, 0.0, atol=_TOLERANCE):
            converged = True
            break
        step = np.linalg.lstsq(hessian, -gradient, rcond=None)[0]
        # A full Newton step can overshoot badly from a poor starting point; halving it until
        # the likelihood improves is the usual safeguard and costs a few evaluations.
        length = 1.0
        for _ in range(10):
            proposal = beta + length * step
            if _partial(predictors, times, events, proposal, entry)[0] >= value:
                break
            length /= 2.0
        beta = beta + length * step
        if np.max(np.abs(length * step)) < _TOLERANCE:
            converged = True
            break
        if np.max(np.abs(beta)) > SEPARATION_LIMIT:
            break
    separated = bool(np.max(np.abs(beta)) >= SEPARATION_LIMIT)
    covariance = np.linalg.pinv(-hessian)
    errors = np.sqrt(np.clip(np.diag(covariance), 0.0, None))
    return CoxFit(
        coefficients=beta,
        standard_errors=errors,
        covariance=covariance,
        log_likelihood=value,
        rounds=rounds,
        converged=converged and not separated,
        separated=separated,
    )


def score_test(predictors: Floats, times: Floats, events: NDArray[np.int64]) -> tuple[float, float]:
    """Score test of all coefficients being zero. For one 0/1 column without ties it equals the
    log-rank.
    """
    predictors = np.atleast_2d(np.asarray(predictors, dtype=float))
    if predictors.shape[0] != len(times):
        predictors = predictors.T
    _, gradient, hessian = _partial(
        predictors,
        np.asarray(times, dtype=float),
        np.asarray(events, dtype=np.int64),
        np.zeros(predictors.shape[1]),
    )
    statistic = float(gradient @ np.linalg.pinv(-hessian) @ gradient)
    return statistic, float(stats.chi2.sf(statistic, predictors.shape[1]))


def score_screen(
    values: Floats, times: Floats, events: NDArray[np.int64]
) -> tuple[Floats, Floats, Floats]:
    """Score test for every row of `values` in one pass, no fitting.

    Gives exactly the log-rank statistic on a 0/1 column, ties included. Differs a little from
    `score_test` with ties, which uses Breslow's variance. The sign of the score says which way it
    goes: positive means shorter survival.
    """
    values = np.atleast_2d(np.asarray(values, dtype=float))
    times = np.asarray(times, dtype=float)
    events = np.asarray(events, dtype=np.int64)
    if values.shape[1] != len(times):
        raise ValueError("every column of the matrix is one observation")
    if len(times) != len(events):
        raise ValueError("every time needs an event indicator")

    order = np.argsort(-times, kind="stable")
    sorted_times = times[order]
    sorted_events = events[order]
    sorted_values = values[:, order]
    # Walking from the longest time down, the risk set only grows, so a cumulative sum over
    # that order is the sum over everyone still at risk at each time.
    risk_count = np.arange(1, len(times) + 1, dtype=float)
    risk_sum = np.cumsum(sorted_values, axis=1)
    risk_square = np.cumsum(sorted_values**2, axis=1)

    score = np.zeros(values.shape[0])
    information = np.zeros(values.shape[0])
    for time in np.unique(sorted_times[sorted_events == 1]):
        # The last position holding this time is where the risk set for it is complete.
        last = int(np.flatnonzero(sorted_times == time)[-1])
        at_risk = risk_count[last]
        failing = (sorted_times == time) & (sorted_events == 1)
        count = float(failing.sum())
        if at_risk <= 1:
            continue
        mean = risk_sum[:, last] / at_risk
        variance = risk_square[:, last] / at_risk - mean**2
        score += sorted_values[:, failing].sum(axis=1) - count * mean
        information += count * (at_risk - count) / (at_risk - 1.0) * variance
    with np.errstate(divide="ignore", invalid="ignore"):
        statistic = np.where(information > 0, score**2 / information, 0.0)
    return (
        np.asarray(statistic, dtype=float),
        np.asarray(stats.chi2.sf(statistic, 1), dtype=float),
        score,
    )


def clustered_score_screen(
    values: Floats,
    times: Floats,
    events: NDArray[np.int64],
    groups: Sequence[object],
) -> tuple[Floats, Floats, Floats]:
    """score_screen for repeated samples: residuals are summed per person before squaring (Lin and
    Wei).

    Each row's residual is value * (event - Lambda) - event * mean(own time) + sum(share * mean),
    with Lambda the Nelson-Aalen hazard. They add up to the score from `score_screen`.
    """
    values = np.atleast_2d(np.asarray(values, dtype=float))
    times = np.asarray(times, dtype=float)
    events = np.asarray(events, dtype=np.int64)
    if values.shape[1] != len(times):
        raise ValueError("every column of the matrix is one observation")
    if len(times) != len(events):
        raise ValueError("every time needs an event indicator")
    if len(groups) != len(times):
        raise ValueError("one group per observation")

    failure_times = np.unique(times[events == 1])
    at_risk = (times[None, :] >= failure_times[:, None]).sum(axis=1).astype(float)
    failing = (times[None, :] == failure_times[:, None]) & (events[None, :] == 1)
    count = failing.sum(axis=1).astype(float)
    # The risk set's mean value at each failure time, for every feature at once.
    risk_mean = ((times[None, :] >= failure_times[:, None]) @ values.T).T / at_risk
    share = np.where(at_risk > 0, count / at_risk, 0.0)

    hazard = np.cumsum(share)
    carried = np.cumsum(share * risk_mean, axis=1)
    # Which failure times a person lived through, and which one they failed at.
    lived = np.searchsorted(failure_times, times, side="right") - 1
    lived_hazard = np.where(lived >= 0, hazard[np.clip(lived, 0, None)], 0.0)
    lived_carried = np.where(lived >= 0, carried[:, np.clip(lived, 0, None)], 0.0)
    own = np.searchsorted(failure_times, times)
    own_mean = np.where(events == 1, risk_mean[:, np.clip(own, 0, len(failure_times) - 1)], 0.0)

    residuals = values * (events - lived_hazard) - own_mean + lived_carried
    score = residuals.sum(axis=1)

    order: dict[object, int] = {}
    for item in groups:
        order.setdefault(item, len(order))
    summed = np.zeros((values.shape[0], len(order)))
    for column, item in enumerate(groups):
        summed[:, order[item]] += residuals[:, column]
    variance = (summed**2).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        statistic = np.where(variance > 0, score**2 / variance, 0.0)
    return (
        np.asarray(statistic, dtype=float),
        np.asarray(stats.chi2.sf(statistic, 1), dtype=float),
        np.asarray(score, dtype=float),
    )


@dataclass(frozen=True)
class ProportionalHazards:
    names: tuple[str, ...]
    correlation: Floats
    """Correlation between the scaled residual and the transformed time, per term."""
    statistic: Floats
    p_value: Floats
    global_statistic: float | None
    """Missing where there were no terms to test."""
    global_p_value: float | None
    degrees: int
    transform: str
    events: int


def _event_residuals(
    predictors: Floats, times: Floats, events: NDArray[np.int64], beta: Floats
) -> tuple[Floats, Floats]:
    """Schoenfeld residuals: the covariates of whoever had the event, minus the risk-set mean."""
    scores = predictors @ beta
    weights = np.exp(scores - scores.max())
    rows: list[Floats] = []
    at: list[float] = []
    for time in np.unique(times[events == 1]):
        risk = times >= time
        failing = risk & (times == time) & (events == 1)
        risk_weights = weights[risk]
        mean = (risk_weights @ predictors[risk]) / float(risk_weights.sum())
        for row in predictors[failing]:
            rows.append(row - mean)
            at.append(float(time))
    return np.asarray(rows, dtype=float), np.asarray(at, dtype=float)


def proportional_hazards(
    predictors: Floats,
    times: Floats,
    events: NDArray[np.int64],
    fit: CoxFit,
    names: Sequence[str] = (),
    transform: str = "rank",
) -> ProportionalHazards:
    """Grambsch-Therneau test that the hazard ratios are constant over time.

    U = sum (g_i - gbar) r_i and S = sum (g_i - gbar)^2, with V the covariance and d the event
    count. Per term: T_j = d (V U)_j^2 / (V_jj S). Global: T = d U' V U / S.

    Multiply by V before taking the diagonal. Doing it after gives numbers that look fine and are
    too small. `transform` is "rank", "identity" or "log"; rank keeps one very long follow-up from
    dominating.
    """
    predictors = np.atleast_2d(np.asarray(predictors, dtype=float))
    if predictors.shape[0] != len(times):
        predictors = predictors.T
    times = np.asarray(times, dtype=float)
    events = np.asarray(events, dtype=np.int64)
    residuals, at = _event_residuals(predictors, times, events, fit.coefficients)
    count = len(at)
    terms = predictors.shape[1]
    labels = tuple(names) if names else tuple(f"term {index + 1}" for index in range(terms))
    if len(labels) != terms:
        raise ValueError("one name per term, or none at all")
    if count < terms + 2 or len(np.unique(at)) < 2:
        empty = np.full(terms, np.nan)
        return ProportionalHazards(
            names=labels,
            correlation=empty,
            statistic=empty,
            p_value=empty,
            global_statistic=None,
            global_p_value=None,
            degrees=terms,
            transform=transform,
            events=count,
        )

    if transform == "rank":
        moment = stats.rankdata(at)
    elif transform == "log":
        moment = np.log(np.where(at > 0, at, np.nan))
        moment = np.where(np.isfinite(moment), moment, np.nanmin(moment))
    elif transform == "identity":
        moment = at
    else:
        raise ValueError("transform is rank, identity or log")
    centred = moment - moment.mean()
    spread = float(centred @ centred)
    scores = centred @ residuals
    slopes = fit.covariance @ scores
    statistic = np.asarray(
        [
            count * slopes[index] ** 2 / (float(fit.covariance[index, index]) * spread)
            if fit.covariance[index, index] > 0
            else np.nan
            for index in range(terms)
        ],
        dtype=float,
    )
    # The scaled residual is what the coefficient would have been at that moment; its
    # correlation with time is what the statistic is testing, and the readable form of it.
    scaled = fit.coefficients + count * (residuals @ fit.covariance)
    correlation = np.asarray(
        [
            float(np.corrcoef(moment, scaled[:, index])[0, 1])
            if np.std(scaled[:, index]) > 0
            else 0.0
            for index in range(terms)
        ],
        dtype=float,
    )
    together = float(count * (scores @ fit.covariance @ scores) / spread)
    return ProportionalHazards(
        names=labels,
        correlation=correlation,
        statistic=statistic,
        p_value=np.asarray(stats.chi2.sf(statistic, 1), dtype=float),
        global_statistic=together,
        global_p_value=float(stats.chi2.sf(together, terms)),
        degrees=terms,
        transform=transform,
        events=count,
    )


@dataclass(frozen=True)
class PeriodHazards:
    """One hazard ratio per stretch of follow-up."""

    breaks: tuple[float, ...]
    starts: tuple[float, ...]
    ends: tuple[float, ...]
    coefficients: Floats
    standard_errors: Floats
    events: NDArray[np.int64]
    """Events falling in each period, which is what each ratio rests on."""
    difference_statistic: float
    difference_p_value: float
    degrees: int
    converged: bool

    @property
    def hazard_ratios(self) -> Floats:
        return np.exp(self.coefficients)


def split_follow_up(
    times: Floats, events: NDArray[np.int64], breaks: Sequence[float]
) -> tuple[NDArray[np.intp], Floats, Floats, NDArray[np.int64], NDArray[np.intp]]:
    """Cut follow-up at the breaks, one row per person per period they reached.

    The event stays in the period it happened in. Returns person, start, end, event and period for
    each row.
    """
    times = np.asarray(times, dtype=float)
    events = np.asarray(events, dtype=np.int64)
    edges = [0.0, *sorted(float(value) for value in breaks), float("inf")]
    if len(set(edges)) != len(edges):
        raise ValueError("a break is repeated, or one of them is zero")
    if any(edge <= 0 for edge in edges[1:-1]):
        raise ValueError("a break must fall after the start of the follow-up")
    person: list[int] = []
    start: list[float] = []
    end: list[float] = []
    failed: list[int] = []
    period: list[int] = []
    for index, (time, event) in enumerate(zip(times, events, strict=True)):
        for number in range(len(edges) - 1):
            low, high = edges[number], edges[number + 1]
            if time <= low:
                break
            person.append(index)
            start.append(low)
            end.append(min(time, high))
            failed.append(int(event) if time <= high else 0)
            period.append(number)
    return (
        np.asarray(person, dtype=np.intp),
        np.asarray(start, dtype=float),
        np.asarray(end, dtype=float),
        np.asarray(failed, dtype=np.int64),
        np.asarray(period, dtype=np.intp),
    )


def period_hazards(
    predictor: Floats,
    times: Floats,
    events: NDArray[np.int64],
    breaks: Sequence[float],
    covariates: Floats | None = None,
) -> PeriodHazards:
    """One hazard ratio per period, for a term that fails proportional hazards. Covariates keep a
    single coefficient.

    The p-value is for "do the periods differ", not "is this the right break". Don't pick breaks by
    looking at the same data.
    """
    predictor = np.asarray(predictor, dtype=float).reshape(-1)
    times = np.asarray(times, dtype=float)
    events = np.asarray(events, dtype=np.int64)
    person, start, end, failed, period = split_follow_up(times, events, breaks)
    count = int(period.max()) + 1 if len(period) else 0
    if count < 2:
        raise ValueError("every event falls in one period, so there is nothing to compare")
    columns = [np.where(period == number, predictor[person], 0.0) for number in range(count)]
    if covariates is not None:
        held = np.atleast_2d(np.asarray(covariates, dtype=float))
        if held.shape[0] != len(times):
            held = held.T
        columns.extend(held[person].T)
    design = np.column_stack(columns)
    fit = cox(design, end, failed, entry=start)
    coefficients = fit.coefficients[:count]
    errors = fit.standard_errors[:count]
    # Do the periods actually disagree? A Wald test on the differences from the first,
    # which is the question the single ratio was quietly answering "no" to.
    covariance = fit.covariance[:count, :count]
    contrast = np.zeros((count - 1, count))
    contrast[:, 0] = -1.0
    for row in range(count - 1):
        contrast[row, row + 1] = 1.0
    differences = contrast @ coefficients
    spread = contrast @ covariance @ contrast.T
    statistic = float(differences @ np.linalg.pinv(spread) @ differences)
    edges = [0.0, *sorted(float(value) for value in breaks)]
    return PeriodHazards(
        breaks=tuple(sorted(float(value) for value in breaks)),
        starts=tuple(edges),
        ends=(*edges[1:], float(times.max())),
        coefficients=coefficients,
        standard_errors=errors,
        events=np.asarray(
            [int(failed[period == number].sum()) for number in range(count)], dtype=np.int64
        ),
        difference_statistic=statistic,
        difference_p_value=float(stats.chi2.sf(statistic, count - 1)),
        degrees=count - 1,
        converged=fit.converged,
    )


@dataclass(frozen=True)
class SearchedBreak:
    """Chosen on one half of the people, tested on the other."""

    break_at: float
    candidates: tuple[float, ...]
    searched_people: int
    tested_people: int
    search_statistic: float
    """How strongly the periods disagreed on the half the break was chosen from."""
    hazards: PeriodHazards
    """The fit on the other half, which is the one whose p-value means anything."""


def search_period_break(
    predictor: Floats,
    times: Floats,
    events: NDArray[np.int64],
    *,
    candidates: Sequence[float] = (),
    seed: int = 0,
    least_events: int = 5,
) -> SearchedBreak:
    """Find a break on half the people and test it on the other half. Honest, but costs half the
    events.
    """
    predictor = np.asarray(predictor, dtype=float).reshape(-1)
    times = np.asarray(times, dtype=float)
    events = np.asarray(events, dtype=np.int64)
    if len(times) < 4 * least_events:
        raise ValueError(
            f"searching for a break needs at least {4 * least_events} people, to leave events "
            "in every period of both halves"
        )
    generator = np.random.default_rng(seed)
    order = generator.permutation(len(times))
    searched, tested = order[: len(order) // 2], order[len(order) // 2 :]
    # The candidates come from the searched half alone: choosing them from everybody's event
    # times would let the tested half help pick its own break.
    moments = np.sort(times[searched][events[searched] == 1])
    if not len(candidates):
        if len(moments) < 2 * least_events:
            raise ValueError("too few events to search for a break")
        candidates = tuple(
            float(value) for value in np.unique(np.quantile(moments, np.linspace(0.2, 0.8, 7)))
        )
    best: tuple[float, float] | None = None
    for candidate in candidates:
        if candidate <= 0 or candidate >= float(times[searched].max()):
            continue
        try:
            fitted = period_hazards(
                predictor[searched], times[searched], events[searched], [candidate]
            )
        except (ValueError, np.linalg.LinAlgError):
            continue
        if int(fitted.events.min()) < least_events or not fitted.converged:
            continue
        if best is None or fitted.difference_statistic > best[1]:
            best = (float(candidate), float(fitted.difference_statistic))
    if best is None:
        raise ValueError(
            "no candidate break leaves enough events on both sides of it in the searched half"
        )
    chosen, statistic = best
    held = period_hazards(predictor[tested], times[tested], events[tested], [chosen])
    return SearchedBreak(
        break_at=chosen,
        candidates=tuple(float(value) for value in candidates),
        searched_people=len(searched),
        tested_people=len(tested),
        search_statistic=statistic,
        hazards=held,
    )


def baseline_cumulative_hazard(
    predictor: Floats, times: Floats, events: NDArray[np.int64], beta: Floats
) -> tuple[Floats, Floats]:
    """Breslow's estimate: event times, and the cumulative hazard at each."""
    predictor = np.atleast_2d(np.asarray(predictor, dtype=float))
    if predictor.shape[0] != len(times):
        predictor = predictor.T
    times = np.asarray(times, dtype=float)
    events = np.asarray(events, dtype=np.int64)
    weights = np.exp(predictor @ np.asarray(beta, dtype=float).reshape(-1))
    moments = np.unique(times[events == 1])
    increments = np.zeros(len(moments), dtype=float)
    for index, moment in enumerate(moments):
        at_risk = float(weights[times >= moment].sum())
        if at_risk > 0:
            increments[index] = float((events[times == moment] == 1).sum()) / at_risk
    return moments, np.cumsum(increments)


def _simulated_times(
    predictor: Floats,
    moments: Floats,
    hazard: Floats,
    beta: Floats,
    censoring: tuple[Floats, Floats],
    longest: float,
    generator: np.random.Generator,
) -> tuple[Floats, NDArray[np.int64]]:
    """Draw a cohort from the fitted constant-effect model.

    Censoring is drawn from the cohort's own censoring curve. Copying it per person would censor too
    many.
    """
    predictor = np.atleast_2d(np.asarray(predictor, dtype=float))
    people = max(predictor.shape)
    if predictor.shape[0] != people:
        predictor = predictor.T
    risk = np.exp(predictor @ np.asarray(beta, dtype=float).reshape(-1))
    wanted = -np.log(generator.uniform(size=people)) / np.maximum(risk, 1e-12)
    # The first moment whose cumulative hazard reaches what this person has to accumulate.
    reached = np.searchsorted(hazard, wanted, side="left")
    drawn = np.where(reached < len(moments), moments[np.minimum(reached, len(moments) - 1)], np.inf)
    survival, when = censoring
    lost = np.searchsorted(-survival, -generator.uniform(size=people), side="left")
    # Past the end of the censoring curve nobody was seen to be lost, so the follow-up ends
    # where the cohort's did.
    until = np.where(lost < len(when), when[np.minimum(lost, len(when) - 1)], longest)
    observed = np.minimum(drawn, until)
    return observed, (drawn <= until).astype(np.int64)


@dataclass(frozen=True)
class TestedBreak:
    """Chosen on everybody, with a p-value that pays for the search."""

    break_at: float
    candidates: tuple[float, ...]
    statistic: float
    """How strongly the periods disagree at the chosen break: the largest of the search."""
    p_value: float
    """How often a cohort with no change in the effect produces a search this strong."""
    simulations: int
    hazards: PeriodHazards
    """The fit at the chosen break, for its ratios. Its own p-value is not reported, because
    the break was chosen on these same people and that p-value would be the circular one."""


def period_break_for_everyone(
    predictor: Floats,
    times: Floats,
    events: NDArray[np.int64],
    *,
    candidates: Sequence[float] = (),
    simulations: int = 299,
    seed: int = 0,
    least_events: int = 5,
    priced: Literal["simulated", "approximate"] = "simulated",
) -> TestedBreak:
    """Search for a break using everybody, with a p-value that accounts for the search.

    Simulates cohorts with no change, repeats the whole search in each, and counts how often they
    look this extreme.
    """
    predictor = np.asarray(predictor, dtype=float).reshape(-1)
    times = np.asarray(times, dtype=float)
    events = np.asarray(events, dtype=np.int64)
    if simulations < 1 and priced == "simulated":
        raise ValueError("pricing the search needs at least one simulated cohort")
    chosen, statistic, used = _best_break(predictor, times, events, candidates, least_events)
    if priced == "approximate":
        return TestedBreak(
            break_at=chosen,
            candidates=used,
            statistic=statistic,
            p_value=approximate_break_p_value(statistic),
            simulations=0,
            hazards=period_hazards(predictor, times, events, [chosen]),
        )
    fitted = cox(predictor, times, events)
    moments, hazard = baseline_cumulative_hazard(predictor, times, events, fitted.coefficients)
    censoring = censoring_survival(times, events)
    longest = float(times.max())
    generator = np.random.default_rng(seed)
    as_strong = 0
    drawn_cohorts = 0
    for _ in range(simulations):
        drawn_times, drawn_events = _simulated_times(
            predictor, moments, hazard, fitted.coefficients, censoring, longest, generator
        )
        try:
            _, null_statistic, _ = _best_break(
                predictor, drawn_times, drawn_events, used, least_events
            )
        except ValueError:
            continue
        drawn_cohorts += 1
        as_strong += int(null_statistic >= statistic)
    if not drawn_cohorts:
        raise ValueError("no simulated cohort could be searched, so the search cannot be priced")
    return TestedBreak(
        break_at=chosen,
        candidates=used,
        statistic=statistic,
        # The observed search counts as one of its own, so a p-value is never zero.
        p_value=(as_strong + 1) / (drawn_cohorts + 1),
        simulations=drawn_cohorts,
        hazards=period_hazards(predictor, times, events, [chosen]),
    )


SEARCH_SPAN = (0.2, 0.8)
"""The share of the event times a break is searched between, as `_best_break` uses it."""


def approximate_break_p_value(statistic: float, span: tuple[float, float] = SEARCH_SPAN) -> float:
    """Miller and Siegmund's shortcut for period_break_for_everyone.

    P(sup Z > b) ~ 4 phi(b) / b + phi(b) (b - 1/b) log(e2 (1 - e1) / (e1 (1 - e2))), where e1 and e2
    bound the share of follow-up searched. Conservative, since we only try a few candidates.
    """
    root = float(np.sqrt(max(statistic, 0.0)))
    if root <= 0.0:
        return 1.0
    lower, upper = span
    density = float(stats.norm.pdf(root))
    reach = float(np.log((upper * (1.0 - lower)) / (lower * (1.0 - upper))))
    chance = 4.0 * density / root + density * (root - 1.0 / root) * reach
    return float(min(max(chance, 0.0), 1.0))


def _best_break(
    predictor: Floats,
    times: Floats,
    events: NDArray[np.int64],
    candidates: Sequence[float],
    least_events: int,
) -> tuple[float, float, tuple[float, ...]]:
    """Returns the candidates that were tried as well."""
    moments = np.sort(times[events == 1])
    if not len(candidates):
        if len(moments) < 2 * least_events:
            raise ValueError("too few events to search for a break")
        candidates = tuple(
            float(value) for value in np.unique(np.quantile(moments, np.linspace(*SEARCH_SPAN, 7)))
        )
    best: tuple[float, float] | None = None
    for candidate in candidates:
        if candidate <= 0 or candidate >= float(times.max()):
            continue
        try:
            # A candidate can leave a period with nobody left at risk, which the fit reports
            # by not converging. Numpy's warnings on the way there say nothing more.
            with np.errstate(divide="ignore", invalid="ignore"):
                fitted = period_hazards(predictor, times, events, [candidate])
        except (ValueError, np.linalg.LinAlgError):
            continue
        if int(fitted.events.min()) < least_events or not fitted.converged:
            continue
        if best is None or fitted.difference_statistic > best[1]:
            best = (float(candidate), float(fitted.difference_statistic))
    if best is None:
        raise ValueError("no candidate break leaves enough events on both sides of it")
    return best[0], best[1], tuple(float(value) for value in candidates)


def score_residuals(
    predictors: Floats, times: Floats, events: NDArray[np.int64], beta: Floats
) -> Floats:
    """Each person's contribution to the gradient. They sum to it."""
    predictors = np.atleast_2d(np.asarray(predictors, dtype=float))
    if predictors.shape[0] != len(times):
        predictors = predictors.T
    times = np.asarray(times, dtype=float)
    events = np.asarray(events, dtype=np.int64)
    scores = predictors @ beta
    weights = np.exp(scores - scores.max())
    residuals = np.zeros_like(predictors)
    for time in np.unique(times[events == 1]):
        at_risk = times >= time
        failing = at_risk & (times == time) & (events == 1)
        risk_weights = weights[at_risk]
        total = float(risk_weights.sum())
        mean = (risk_weights @ predictors[at_risk]) / total
        count = int(failing.sum())
        residuals[failing] += predictors[failing] - mean
        # Everyone at risk gives back their expected share of each failure at this time.
        share = count * weights[at_risk] / total
        residuals[at_risk] -= share[:, None] * (predictors[at_risk] - mean)
    return residuals


def robust_covariance(
    predictors: Floats,
    times: Floats,
    events: NDArray[np.int64],
    fit: CoxFit,
    groups: Sequence[object],
) -> Floats:
    """Lin-Wei sandwich variance: sum each group's rows, then square. For people with several
    samples.
    """
    residuals = score_residuals(predictors, times, events, fit.coefficients)
    if len(groups) != residuals.shape[0]:
        raise ValueError("one group per observation")
    order: dict[object, int] = {}
    for item in groups:
        order.setdefault(item, len(order))
    summed = np.zeros((len(order), residuals.shape[1]))
    for row, item in enumerate(groups):
        summed[order[item]] += residuals[row]
    middle = summed.T @ summed
    return np.asarray(fit.covariance @ middle @ fit.covariance, dtype=float)


@dataclass(frozen=True)
class CumulativeIncidence:
    times: Floats
    causes: tuple[str, ...]
    incidence: Floats
    """One row per cause: the share who have had that event by each time."""
    event_free: Floats
    """The share who have had none of them, which is one minus every row added up."""
    counts: NDArray[np.int64]
    """Events of each cause, in the order of ``causes``."""

    def at(self, time: float, cause: str) -> float:
        before = np.flatnonzero(self.times <= time)
        row = self.causes.index(cause)
        return float(self.incidence[row, before[-1]]) if len(before) else 0.0


def cumulative_incidence(
    times: Floats, causes: Sequence[str], censored: str = ""
) -> CumulativeIncidence:
    """Aalen-Johansen, for when something else can happen first. 1 - KM overstates the risk there.

    F_c(t) = sum of S(u-) * (events of cause c at u) / (at risk). Event-free plus every cause adds
    to one. `censored` is the value in `causes` that means nothing had happened yet.
    """
    times = np.asarray(times, dtype=float)
    labels = np.asarray([str(item) for item in causes], dtype=object)
    if len(times) != len(labels):
        raise ValueError("every time needs to say what happened")
    kinds = tuple(sorted({str(item) for item in labels} - {censored}))
    if not kinds:
        raise ValueError("nothing happened to anybody, so there is no incidence to estimate")
    order = np.argsort(times, kind="stable")
    times, labels = times[order], labels[order]
    distinct = np.unique(times[labels != censored])
    at_risk = np.array([int((times >= time).sum()) for time in distinct], dtype=np.int64)
    happened = np.array(
        [int(((times == time) & (labels != censored)).sum()) for time in distinct],
        dtype=np.int64,
    )
    survival = np.cumprod(1.0 - happened / at_risk)
    # The estimate steps by the share still event-free JUST BEFORE the time, not after it.
    before = np.concatenate([[1.0], survival[:-1]])
    incidence = np.zeros((len(kinds), len(distinct)))
    for row, kind in enumerate(kinds):
        of_cause = np.array(
            [int(((times == time) & (labels == kind)).sum()) for time in distinct],
            dtype=np.int64,
        )
        incidence[row] = np.cumsum(before * of_cause / at_risk)
    return CumulativeIncidence(
        times=distinct,
        causes=kinds,
        incidence=incidence,
        event_free=survival,
        counts=np.array([int((labels == kind).sum()) for kind in kinds], dtype=np.int64),
    )


@dataclass(frozen=True)
class TimeVaryingFit:
    names: tuple[str, ...]
    coefficients: Floats
    standard_errors: Floats
    rows: int
    """Counting-process rows the fit ran on: one per measurement a person was followed past."""
    people: int
    events: int
    dropped_measurements: int
    """Measurements taken after the person's follow-up ended, which nothing can use."""
    converged: bool

    @property
    def hazard_ratios(self) -> Floats:
        return np.exp(self.coefficients)


def counting_process(
    subject: NDArray[np.intp],
    measured_at: Floats,
    times: Floats,
    events: NDArray[np.int64],
) -> tuple[NDArray[np.intp], Floats, Floats, NDArray[np.int64], int]:
    """Turn repeated measurements into start/end/event rows.

    Each value is only at risk from when it was measured, so it can't explain an earlier event. Also
    returns how many measurements were dropped for falling after follow-up ended.
    """
    subject = np.asarray(subject, dtype=np.intp)
    measured_at = np.asarray(measured_at, dtype=float)
    times = np.asarray(times, dtype=float)
    events = np.asarray(events, dtype=np.int64)
    if not (len(subject) == len(measured_at)):
        raise ValueError("every measurement needs a subject and a time")
    person: list[int] = []
    start: list[float] = []
    end: list[float] = []
    failed: list[int] = []
    rows: list[int] = []
    dropped = 0
    order = np.lexsort((measured_at, subject))
    index = 0
    while index < len(order):
        who = int(subject[order[index]])
        group = [position for position in order[index:] if int(subject[position]) == who]
        index += len(group)
        limit = float(times[who])
        usable = [position for position in group if float(measured_at[position]) < limit]
        dropped += len(group) - len(usable)
        if not usable:
            continue
        for place, position in enumerate(usable):
            opens = float(measured_at[position])
            closes = float(measured_at[usable[place + 1]]) if place + 1 < len(usable) else limit
            if closes <= opens:
                # Two measurements at one time: the later value is the one that stands.
                dropped += 1
                continue
            person.append(who)
            rows.append(int(position))
            start.append(opens)
            end.append(closes)
            failed.append(int(events[who]) if place + 1 == len(usable) else 0)
    return (
        np.asarray(rows, dtype=np.intp),
        np.asarray(start, dtype=float),
        np.asarray(end, dtype=float),
        np.asarray(failed, dtype=np.int64),
        dropped,
    )


def time_varying_hazards(
    values: Floats,
    subject: NDArray[np.intp],
    measured_at: Floats,
    times: Floats,
    events: NDArray[np.int64],
    *,
    fixed: Floats | None = None,
    names: Sequence[str] = (),
) -> TimeVaryingFit:
    """Cox with covariates measured more than once. `values` has a row per measurement, `fixed` a
    row per person.

    A value is assumed to hold until the next one.
    """
    values = np.atleast_2d(np.asarray(values, dtype=float))
    if values.shape[0] != len(subject):
        values = values.T
    rows, start, end, failed, dropped = counting_process(subject, measured_at, times, events)
    if not len(rows):
        raise ValueError("no measurement was taken while anybody was still being followed")
    if int(failed.sum()) == 0:
        raise ValueError("nobody had the event within the measured follow-up")
    design = values[rows]
    if fixed is not None:
        held = np.atleast_2d(np.asarray(fixed, dtype=float))
        if held.shape[0] != len(times):
            held = held.T
        design = np.column_stack([design, held[np.asarray(subject, dtype=np.intp)[rows]]])
    fit = cox(design, end, failed, entry=start)
    titles = tuple(names) if names else tuple(f"term {index}" for index in range(design.shape[1]))
    return TimeVaryingFit(
        names=titles[: design.shape[1]],
        coefficients=fit.coefficients,
        standard_errors=fit.standard_errors,
        rows=len(rows),
        people=len({int(subject[position]) for position in rows}),
        events=int(failed.sum()),
        dropped_measurements=dropped,
        converged=fit.converged,
    )


@dataclass(frozen=True)
class FineGrayFit:
    coefficients: Floats
    standard_errors: Floats
    lower: Floats
    upper: Floats
    resamples: int
    """People-level resamples behind the intervals; 0 means they are not from resampling."""
    events: int
    competing: int
    converged: bool
    interval: Literal["bootstrap", "sandwich", "model"] = "bootstrap"
    """Where the intervals came from. A sandwich costs one pass and a bootstrap a fit per
    resample; both were checked by their coverage, and the model-based one is too narrow."""

    @property
    def hazard_ratios(self) -> Floats:
        return np.exp(self.coefficients)


def censoring_survival(times: Floats, observed: NDArray[np.int64]) -> tuple[Floats, Floats]:
    """Kaplan-Meier with the roles swapped: being censored is the event."""
    times = np.asarray(times, dtype=float)
    lost = (np.asarray(observed, dtype=np.int64) == 0).astype(np.int64)
    curve = kaplan_meier(times, lost)
    return np.asarray(curve.survival, dtype=float), np.asarray(curve.times, dtype=float)


def _censoring_at(moments: Floats, values: Floats, when: Floats) -> Floats:
    """The censoring curve just before each time."""
    place = np.searchsorted(np.asarray(moments, dtype=float), np.asarray(when, dtype=float)) - 1
    answer = np.ones(len(np.atleast_1d(when)), dtype=float)
    found = place >= 0
    answer[found] = np.asarray(values, dtype=float)[place[found]]
    return answer


@dataclass(frozen=True)
class _Censoring:
    """The censoring curve behind the weights, read at the times the fit needs.

    ``at_failure`` is one value per failure time when the curve is shared, or a value per failure
    time per person when a censoring model gives everyone their own.
    """

    theirs: Floats
    at_failure: Floats

    def weight(self, index: int, gone: NDArray[np.bool_]) -> Floats:
        """What a person who already had a competing event still counts for."""
        top = self.at_failure[index]
        if self.at_failure.ndim == 2:
            top = np.asarray(top)[gone]
        return np.where(self.theirs[gone] > 0, top / self.theirs[gone], 0.0)


def _cumulative_before(moments: Floats, values: Floats, when: Floats) -> Floats:
    """A cumulative hazard just before each time, which is nothing before the first moment."""
    place = np.searchsorted(moments, np.asarray(when, dtype=float)) - 1
    answer = np.zeros(len(np.atleast_1d(when)), dtype=float)
    found = place >= 0
    answer[found] = np.asarray(values, dtype=float)[place[found]]
    return answer


def _censoring_weights(
    predictors: Floats,
    times: Floats,
    events: NDArray[np.int64],
    competing: NDArray[np.int64],
    failures: Floats,
    model: Literal["kaplan_meier", "cox"],
) -> _Censoring:
    """One curve for everyone, or one per person from a Cox model of the censoring.

    The weights rest on censoring that does not depend on the covariates. Where it does, a single
    curve bends the estimate itself and no variance accounts for that, so the model is offered
    (decision 218).
    """
    lost = ((events == 0) & (competing == 0)).astype(np.int64)
    if model == "kaplan_meier":
        curve, moments = censoring_survival(
            times, ((events == 1) | (competing == 1)).astype(np.int64)
        )
        return _Censoring(
            theirs=_censoring_at(moments, curve, times),
            at_failure=_censoring_at(moments, curve, failures),
        )
    if int(lost.sum()) == 0:
        # Nobody was censored, so there is nothing for a model to fit; every weight is one.
        return _Censoring(theirs=np.ones(len(times)), at_failure=np.ones(len(failures)))
    fitted = cox(predictors, times, lost)
    moments, cumulative = baseline_cumulative_hazard(predictors, times, lost, fitted.coefficients)
    lift = np.exp(np.asarray(predictors, dtype=float) @ np.asarray(fitted.coefficients).reshape(-1))
    own = _cumulative_before(moments, cumulative, times)
    at_failure = _cumulative_before(moments, cumulative, failures)
    return _Censoring(theirs=np.exp(-own * lift), at_failure=np.exp(-np.outer(at_failure, lift)))


def censoring_hazards(
    predictors: Floats,
    times: Floats,
    events: NDArray[np.int64],
    competing: NDArray[np.int64],
    names: Sequence[str] = (),
    transform: str = "rank",
) -> ProportionalHazards | None:
    """Grambsch and Therneau's check, turned on the censoring model behind the weights.

    A Cox censoring model gives each person their own curve, which is the point of it, but one
    coefficient per covariate says the censoring hazard ratio holds still over the follow-up.
    Where it does not, the weights are wrong in a way nothing else here reports. None when
    nobody was censored, or when the censoring model cannot be fitted at all.
    """
    lost = ((events == 0) & (competing == 0)).astype(np.int64)
    if int(lost.sum()) < 2:
        return None
    try:
        fitted = cox(predictors, times, lost)
    except (ValueError, np.linalg.LinAlgError):
        return None
    if not fitted.converged or fitted.separated:
        return None
    return proportional_hazards(predictors, times, lost, fitted, names, transform=transform)


def _subdistribution_partial(
    predictors: Floats,
    times: Floats,
    events: NDArray[np.int64],
    competing: NDArray[np.int64],
    beta: Floats,
    censoring: _Censoring,
) -> tuple[float, Floats, Floats]:
    """Fine and Gray's weighted likelihood, with gradient and second derivative.

    People who had a competing event stay in the risk set at a falling weight.
    """
    scores = predictors @ beta
    shift = float(scores.max())
    exponent = np.exp(scores - shift)
    value = 0.0
    gradient = np.zeros(predictors.shape[1])
    hessian = np.zeros((predictors.shape[1], predictors.shape[1]))
    failures = np.unique(times[events == 1])
    for index, time in enumerate(failures):
        weights = np.where(times >= time, 1.0, 0.0)
        gone = (competing == 1) & (times < time)
        if gone.any():
            weights[gone] = censoring.weight(index, gone)
        failing = (times == time) & (events == 1)
        count = int(failing.sum())
        carried = weights * exponent
        total = float(carried.sum())
        if total <= 0:
            continue
        weighted = carried @ predictors
        mean = weighted / total
        value += float(scores[failing].sum()) - count * (float(np.log(total)) + shift)
        gradient += predictors[failing].sum(axis=0) - count * mean
        second = (predictors * carried[:, None]).T @ predictors / total
        hessian -= count * (second - np.outer(mean, mean))
    return value, gradient, hessian


def _subdistribution_scores(
    predictors: Floats,
    times: Floats,
    events: NDArray[np.int64],
    competing: NDArray[np.int64],
    beta: Floats,
    censoring: _Censoring,
) -> Floats:
    """Per-person score rows for the sandwich variance. They sum to zero at the fit."""
    scores = predictors @ beta
    exponent = np.exp(scores - float(scores.max()))
    rows = np.zeros_like(predictors)
    failures = np.unique(times[events == 1])
    for index, time in enumerate(failures):
        weights = np.where(times >= time, 1.0, 0.0)
        gone = (competing == 1) & (times < time)
        if gone.any():
            weights[gone] = censoring.weight(index, gone)
        failing = (times == time) & (events == 1)
        count = int(failing.sum())
        carried = weights * exponent
        total = float(carried.sum())
        if total <= 0:
            continue
        mean = (carried @ predictors) / total
        rows[failing] += predictors[failing] - mean
        rows -= count * (carried / total)[:, None] * (predictors - mean)
    return rows


def _censoring_correction(
    predictors: Floats,
    times: Floats,
    events: NDArray[np.int64],
    competing: NDArray[np.int64],
    beta: Floats,
    censoring: _Censoring,
) -> Floats:
    """The term for the censoring curve being estimated, per person.

    Fine and Gray's variance has two parts: the score rows above, and this, which is what the
    weights owe to the censoring curve being an estimate rather than the truth. Only people who
    had a competing event carry a weight that depends on the curve, so only their rows feed it,
    and it is spent on whoever was censored.

    Following the Cox-censoring version in Zhou and others' technical report 61 (Medical College
    of Wisconsin, 2013), with the censoring model here being Kaplan-Meier, so the covariate part
    of their influence term drops out and what is left is the at-risk count.
    """
    scores = predictors @ beta
    exponent = np.exp(scores - float(scores.max()))
    failures = np.unique(times[events == 1])
    grid = np.unique(times)
    carried_over = np.zeros((len(grid), predictors.shape[1]))
    for index, time in enumerate(failures):
        weights = np.where(times >= time, 1.0, 0.0)
        gone = (competing == 1) & (times < time)
        if not gone.any():
            continue
        weights[gone] = censoring.weight(index, gone)
        carried = weights * exponent
        total = float(carried.sum())
        count = int(((times == time) & (events == 1)).sum())
        if total <= 0 or count == 0:
            continue
        mean = (carried @ predictors) / total
        share = (carried[gone] / total * count)[:, None]
        # What each competing-event person contributes to this failure time, which the censoring
        # curve between their time and this one is responsible for.
        contribution = -(predictors[gone] - mean) * share
        running = np.zeros_like(carried_over)
        np.add.at(running, np.searchsorted(grid, times[gone], side="right"), contribution)
        np.cumsum(running, axis=0, out=running)
        upto = int(np.searchsorted(grid, time, side="right"))
        carried_over[:upto] += running[:upto]
    at_risk = (times[None, :] >= grid[:, None]).sum(axis=1).astype(float)
    censored = (events == 0) & (competing == 0)
    lost = np.array([int(((times == moment) & censored).sum()) for moment in grid], dtype=float)
    rows = np.zeros_like(predictors)
    place = np.searchsorted(grid, times)
    safe = np.where(at_risk > 0, at_risk, 1.0)
    # Their own censoring, then the part they were expected to contribute while at risk.
    rows[censored] -= carried_over[place[censored]] / safe[place[censored], None]
    hazard = lost / safe / safe
    spent = np.cumsum(carried_over * hazard[:, None], axis=0)
    rows += spent[place]
    return rows


def sandwich_variance(
    predictors: Floats,
    times: Floats,
    events: NDArray[np.int64],
    competing: NDArray[np.int64],
    beta: Floats,
    information: Floats,
    groups: Sequence[object] | None = None,
    censoring_term: bool = True,
    censoring_model: Literal["kaplan_meier", "cox"] = "kaplan_meier",
) -> Floats:
    """Robust variance for Fine-Gray, in one pass.

    With ``groups``, each group's score rows are added up first, so several samples of one
    person count as one person. ``censoring_term=False`` leaves out the part that accounts for
    the censoring curve being estimated, which is what this did before decision 217.
    """
    failures = np.unique(times[events == 1])
    censoring = _censoring_weights(predictors, times, events, competing, failures, censoring_model)
    rows = _subdistribution_scores(predictors, times, events, competing, beta, censoring)
    if censoring_term:
        if censoring_model != "kaplan_meier":
            raise ValueError(
                "the censoring term is written for one shared curve; with a censoring model, "
                "ask for bootstrap intervals, which refit it on every resample"
            )
        rows = rows + _censoring_correction(predictors, times, events, competing, beta, censoring)
    if groups is not None:
        if len(groups) != rows.shape[0]:
            raise ValueError("one group per observation")
        order: dict[object, int] = {}
        for item in groups:
            order.setdefault(item, len(order))
        summed = np.zeros((len(order), rows.shape[1]))
        for row, item in enumerate(groups):
            summed[order[item]] += rows[row]
        rows = summed
    meat = rows.T @ rows
    sandwiched: Floats = information @ meat @ information
    return sandwiched


def _fine_gray_coefficients(
    predictors: Floats,
    times: Floats,
    events: NDArray[np.int64],
    competing: NDArray[np.int64],
    censoring_model: Literal["kaplan_meier", "cox"] = "kaplan_meier",
) -> tuple[Floats, Floats, bool]:
    """Newton-Raphson. Returns the coefficients and the information matrix."""
    failures = np.unique(times[events == 1])
    censoring = _censoring_weights(predictors, times, events, competing, failures, censoring_model)
    beta = np.zeros(predictors.shape[1])
    hessian = np.zeros((predictors.shape[1], predictors.shape[1]))
    converged = False
    for _ in range(_MAX_ROUNDS):
        value, gradient, hessian = _subdistribution_partial(
            predictors, times, events, competing, beta, censoring
        )
        if np.allclose(gradient, 0.0, atol=_TOLERANCE):
            converged = True
            break
        step = np.linalg.lstsq(hessian, -gradient, rcond=None)[0]
        length = 1.0
        for _ in range(10):
            proposal = beta + length * step
            if (
                _subdistribution_partial(predictors, times, events, competing, proposal, censoring)[
                    0
                ]
                >= value
            ):
                break
            length /= 2.0
        beta = beta + length * step
        if np.max(np.abs(length * step)) < _TOLERANCE:
            converged = True
            break
        if np.max(np.abs(beta)) > SEPARATION_LIMIT:
            break
    return beta, np.linalg.pinv(-hessian), converged


def fine_gray(
    predictors: Floats,
    times: Floats,
    events: NDArray[np.int64],
    competing: NDArray[np.int64],
    *,
    resamples: int = 300,
    seed: int = 0,
    interval: Literal["bootstrap", "sandwich", "model"] = "bootstrap",
    groups: Sequence[object] | None = None,
    censoring_model: Literal["kaplan_meier", "cox"] = "kaplan_meier",
) -> FineGrayFit:
    """Fine-Gray regression: the chance of this event when others compete with it.

    Intervals are bootstrapped by default. `interval="sandwich"` is much faster and came out within
    about 5% on simulated cohorts; `resamples=0` gives the model-based one (decision 192).

    ``groups`` names who each row belongs to where several samples are one person: the
    bootstrap then resamples people and takes all of their rows, and the sandwich adds a
    person's rows together before squaring them.

    ``censoring_model="cox"`` gives everyone their own censoring curve, for a study where being
    censored depends on the covariates: one shared curve bends the estimate there, measurably
    (decision 218). Its intervals have to be bootstrapped.
    """
    predictors = np.atleast_2d(np.asarray(predictors, dtype=float))
    if predictors.shape[0] != len(times):
        predictors = predictors.T
    times = np.asarray(times, dtype=float)
    events = np.asarray(events, dtype=np.int64)
    competing = np.asarray(competing, dtype=np.int64)
    if int(events.sum()) == 0:
        raise ValueError("a subdistribution model needs at least one event of the kind asked for")
    if np.any((events == 1) & (competing == 1)):
        raise ValueError("an event is either the one of interest or a competing one, not both")
    beta, covariance, converged = _fine_gray_coefficients(
        predictors, times, events, competing, censoring_model
    )
    if interval == "sandwich":
        covariance = sandwich_variance(
            predictors,
            times,
            events,
            competing,
            beta,
            covariance,
            groups,
            # The term that accounts for the censoring curve being estimated is written for one
            # shared curve. With a censoring model it is left out rather than approximated;
            # measured, the interval still covers (decision 225).
            censoring_term=censoring_model == "kaplan_meier",
            censoring_model=censoring_model,
        )
        resamples = 0
    errors = np.sqrt(np.clip(np.diag(covariance), 0.0, None))
    lower = beta - 1.96 * errors
    upper = beta + 1.96 * errors
    if interval == "bootstrap" and resamples > 0:
        generator = np.random.default_rng(seed)
        drawn: list[Floats] = []
        rows_of: list[NDArray[np.int64]] = []
        if groups is not None:
            if len(groups) != len(times):
                raise ValueError("one group per observation")
            held: dict[object, list[int]] = {}
            for row, item in enumerate(groups):
                held.setdefault(item, []).append(row)
            rows_of = [np.asarray(value, dtype=np.int64) for value in held.values()]
        for _ in range(resamples):
            if rows_of:
                chosen = generator.integers(0, len(rows_of), len(rows_of))
                pick = np.concatenate([rows_of[int(index)] for index in chosen])
            else:
                pick = generator.integers(0, len(times), len(times))
            if int(events[pick].sum()) == 0:
                continue
            try:
                again, _, _ = _fine_gray_coefficients(
                    predictors[pick],
                    times[pick],
                    events[pick],
                    competing[pick],
                    censoring_model,
                )
            except (ValueError, np.linalg.LinAlgError):
                continue
            drawn.append(again)
        if len(drawn) > 2:
            spread = np.asarray(drawn, dtype=float)
            errors = np.asarray(spread.std(axis=0, ddof=1), dtype=float)
            lower = np.percentile(spread, 2.5, axis=0)
            upper = np.percentile(spread, 97.5, axis=0)
            resamples = len(drawn)
    return FineGrayFit(
        coefficients=beta,
        standard_errors=errors,
        lower=np.asarray(lower, dtype=float),
        upper=np.asarray(upper, dtype=float),
        resamples=resamples,
        interval="model" if interval == "bootstrap" and not resamples else interval,
        events=int((events == 1).sum()),
        competing=int((competing == 1).sum()),
        converged=converged,
    )
