"""The survival engine."""

import csv
import io
from collections.abc import Mapping, Sequence
from typing import Any, ClassVar

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from pydantic import BaseModel
from scipy import stats

from nexus.core.errors import InvalidInputError
from nexus.core.text import no_such_column
from nexus.datasets.expression import load_expression
from nexus.datasets.manifest import DatasetManifest, Modality
from nexus.engines.base import EngineConfig, EngineInputs, EngineOutput
from nexus.engines.biomarkers.preprocessing import to_log2
from nexus.engines.reporting import (
    BANNER,
    agree,
    bullets,
    dataset_section,
    escape,
    many,
    number,
    reproducibility_section,
    table,
)
from nexus.engines.survival.analysis import (
    CoxFit,
    PeriodHazards,
    ProportionalHazards,
    SearchedBreak,
    SurvivalCurve,
    TestedBreak,
    _event_residuals,
    censoring_hazards,
    clustered_score_screen,
    cox,
    cumulative_incidence,
    fine_gray,
    kaplan_meier,
    log_rank,
    period_break_for_everyone,
    period_hazards,
    proportional_hazards,
    robust_covariance,
    score_screen,
    search_period_break,
    time_varying_hazards,
)
from nexus.engines.survival.schemas import (
    AssumptionCheck,
    AssumptionTerm,
    CauseIncidence,
    CensoredMark,
    CompetingRisks,
    CurveStep,
    GroupComparison,
    GroupCurve,
    HazardEffect,
    IncidenceStep,
    PeriodEffect,
    PeriodHazardsResult,
    ResidualPoint,
    SubdistributionEffects,
    SurvivalConfig,
    SurvivalResult,
    TimeVaryingEffects,
)

# Values a dataset writes for "the event happened" and for "still running", where the run
# does not name one itself. Anything else is refused rather than read as one or the other.
_EVENT_WORDS = {
    "1",
    "1.0",
    "true",
    "yes",
    "y",
    "dead",
    "deceased",
    "event",
    "relapse",
    "progressed",
}
_CENSORED_WORDS = {"0", "0.0", "false", "no", "n", "alive", "living", "censored", "none", ""}
_REPORTED_FEATURES = 200
# How many features past the last one that passes are listed, so the edge of the finding shows.
_SHOWN_BEYOND = 10
_REPORTED_STEPS = 400
# Enough points to see a drift or a crossing, few enough to keep the result small.
_RESIDUAL_POINTS = 300
_SIGNIFICANT = 0.05
# What the cumulative incidence calls a person who had had nothing when last seen.
_NOTHING_YET = "still event-free"
_LEANING_P = 0.01
"""How sure we want to be before telling a run that one censoring curve is not enough."""
_REPORTED_INCIDENCE = 400

LIMITATIONS = (
    "A hazard ratio is not a probability and not a prediction for a person. It says how much "
    "faster events arrived in one group than another, over the time this study watched.",
    "An effect that grows or fades over time is reported as an average of itself, which may "
    "describe no part of the follow-up. The run tests for that where it can, but a test that "
    "finds nothing is not the same as an effect that held still.",
    "A difference between groups that were not randomised is a difference between those "
    "groups, which may be about anything else they do not share.",
    "Follow-up ends where the study ended. Nothing here says what happens after the last time "
    "observed, and a median that the curve never reaches is reported as not reached rather "
    "than extrapolated.",
    "A covariate measured during the follow-up is held at its measured value until the next "
    "measurement, and a ratio for it says what happens while it holds that value. If the "
    "covariate is itself an early sign of the event - a treatment started because someone was "
    "deteriorating, a marker that rises as they do - then the ratio reads the sign, not a "
    "cause, and nothing in the arithmetic can tell those apart.",
    "Research use only. Nothing here is a clinical prognosis.",
)


def _competing_of(
    values: pd.Series, stated: str, competing: Sequence[str], column: str
) -> NDArray[np.str_]:
    """Event, competing event, or nothing yet, per person."""
    text = values.astype(str).str.strip()
    named = {stated.casefold(): stated, **{item.casefold(): item for item in competing}}
    missing = [
        item for item in [stated, *competing] if not (text.str.casefold() == item.casefold()).any()
    ]
    if missing:
        raise InvalidInputError(
            f"No sample has {missing[0]!r} in {column!r}",
            [{"code": "missing_event_value", "value": missing[0]}],
        )
    return np.asarray(
        [named.get(str(item).casefold(), _NOTHING_YET) for item in text], dtype=np.str_
    )


def _events_of(values: pd.Series, column: str, stated: str | None) -> NDArray[np.int64]:
    """The event column as 0/1. Anything ambiguous is refused."""
    text = values.astype(str).str.strip()
    if stated is not None:
        return np.asarray((text.str.casefold() == stated.casefold()).astype(int), dtype=np.int64)
    folded = text.str.casefold()
    unknown = sorted(set(folded) - _EVENT_WORDS - _CENSORED_WORDS)
    if unknown:
        raise InvalidInputError(
            f"The column {column!r} holds {', '.join(repr(item) for item in unknown[:5])}, which "
            "this cannot read as 'the event happened' or 'still event-free'. Name the value that "
            "means the event in the run's event_value.",
            [{"code": "unreadable_events", "column": column, "values": unknown[:5]}],
        )
    return np.asarray(folded.isin(_EVENT_WORDS).astype(int), dtype=np.int64)


def _times_of(values: pd.Series, column: str) -> NDArray[np.float64]:
    numbers = pd.to_numeric(values, errors="coerce")
    missing = int(numbers.isna().sum())
    if missing:
        raise InvalidInputError(
            f"{many(missing, 'sample')} {agree(missing, 'has', 'have')} no number in {column!r}. "
            "A time to an event is needed for "
            "every sample; a sample with no follow-up at all belongs out of the dataset, not in "
            "it as a zero.",
            [{"code": "missing_times", "column": column, "samples": missing}],
        )
    if (numbers < 0).any():
        raise InvalidInputError(
            f"{int((numbers < 0).sum())} samples have a negative time in {column!r}",
            [{"code": "negative_times", "column": column}],
        )
    return np.asarray(numbers.to_numpy(dtype=float), dtype=np.float64)


def _one_row_each(
    subjects: Sequence[str],
    times: NDArray[np.float64],
    events: NDArray[np.int64],
    time_column: str,
    event_column: str,
) -> NDArray[np.int64]:
    """One row per subject, refusing a subject whose rows disagree about the follow-up."""
    first: dict[str, int] = {}
    for row, subject in enumerate(subjects):
        kept = first.setdefault(subject, row)
        if float(times[row]) != float(times[kept]) or int(events[row]) != int(events[kept]):
            raise InvalidInputError(
                f"{subject} has more than one outcome in {time_column!r} or "
                f"{event_column!r}. One person is followed once, however many times "
                "they were measured.",
                [{"code": "outcome_differs", "subject": subject}],
            )
    return np.asarray(sorted(first.values()), dtype=np.int64)


def _kept_places(total: int, cap: int) -> NDArray[np.int64]:
    """Which of `total` places to keep, at most `cap` of them, first and last among them.

    Taking the first `cap` of a curve's changes cut it off in the middle of the follow-up, which
    draws as a curve that simply ends. Thinning keeps the shape over the whole study and loses
    detail instead; every change is in curves.csv either way.
    """
    if total <= cap:
        return np.arange(total, dtype=np.int64)
    places = np.linspace(0, total - 1, cap).round().astype(np.int64)
    return np.unique(places)


def _curve_table(rows: Sequence[Sequence[object]]) -> bytes:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(["curve", "time", "survival", "lower", "upper", "at_risk", "events"])
    writer.writerows(rows)
    return buffer.getvalue().encode()


def _curve_of(
    name: str, times: NDArray[np.float64], events: NDArray[np.int64]
) -> tuple[GroupCurve, list[list[object]]]:
    """The curve as the result carries it, and every change of it for curves.csv."""
    estimate: SurvivalCurve = kaplan_meier(times, events)
    steps = [
        CurveStep(
            time=float(estimate.times[index]),
            survival=float(estimate.survival[index]),
            lower=float(estimate.lower[index]),
            upper=float(estimate.upper[index]),
            at_risk=int(estimate.at_risk[index]),
            events=int(estimate.events[index]),
        )
        for index in _kept_places(len(estimate.times), _REPORTED_STEPS)
    ]
    ended = np.sort(times[events == 0])
    stopped = ended[_kept_places(len(ended), _REPORTED_STEPS)]
    rows: list[list[object]] = [
        [
            name,
            float(estimate.times[index]),
            float(estimate.survival[index]),
            float(estimate.lower[index]),
            float(estimate.upper[index]),
            int(estimate.at_risk[index]),
            int(estimate.events[index]),
        ]
        for index in range(len(estimate.times))
    ]
    median = estimate.median
    return GroupCurve(
        name=name,
        samples=len(times),
        events=int(events.sum()),
        median_survival=None if np.isnan(median) else float(median),
        steps=steps,
        step_count=len(estimate.times),
        censored=[
            CensoredMark(time=float(time), survival=estimate.at(float(time))) for time in stopped
        ],
    ), rows


def _covariate_design(
    metadata: pd.DataFrame, config: SurvivalConfig
) -> tuple[NDArray[np.float64], list[str]]:
    """Numbers scaled, groups as indicators. No intercept: Cox doesn't have one."""
    columns: list[NDArray[np.float64]] = []
    names: list[str] = []
    for name in config.numeric_covariates:
        if name not in metadata.columns:
            raise InvalidInputError(no_such_column(name, metadata.columns))
        values = pd.to_numeric(metadata[name], errors="coerce")
        if values.isna().any():
            raise InvalidInputError(f"The covariate {name!r} is not numeric for every sample")
        spread = float(values.std()) or 1.0
        columns.append(np.asarray((values - values.mean()) / spread, dtype=float))
        names.append(name)
    for name in config.categorical_covariates:
        if name not in metadata.columns:
            raise InvalidInputError(no_such_column(name, metadata.columns))
        levels = sorted(metadata[name].astype(str).unique())
        if len(levels) < 2:
            raise InvalidInputError(f"The covariate {name!r} has one level, so it explains nothing")
        if len(levels) == len(metadata):
            raise InvalidInputError(
                f"The covariate {name!r} has a different value for every sample, so it is an "
                "identifier rather than a grouping"
            )
        for level in levels[1:]:
            columns.append(
                np.asarray((metadata[name].astype(str) == level).astype(float), dtype=float)
            )
            names.append(f"{name}={level}")
    if not columns:
        return np.zeros((len(metadata), 0)), []
    return np.column_stack(columns), names


def _transformed(at: NDArray[np.float64], transform: str) -> NDArray[np.float64]:
    """Event times on the scale the test used."""
    if transform == "rank":
        return np.asarray(stats.rankdata(at), dtype=float)
    if transform == "log":
        logged = np.log(np.where(at > 0, at, np.nan))
        return np.asarray(np.where(np.isfinite(logged), logged, np.nanmin(logged)), dtype=float)
    return at


def _assumption_term(
    name: str,
    index: int,
    examined: ProportionalHazards,
    design: NDArray[np.float64],
    times: NDArray[np.float64],
    events: NDArray[np.int64],
    fit: CoxFit,
) -> AssumptionTerm:
    residuals, at = _event_residuals(design, times, events, fit.coefficients)
    scaled = fit.coefficients[index] + len(at) * (residuals @ fit.covariance)[:, index]
    order = np.argsort(at)
    at, scaled = at[order], scaled[order]
    # Fit in the time scale the test used. It looks bent in real time and that's right.
    moment = _transformed(at, examined.transform)
    slope, intercept = (
        np.polyfit(moment, scaled, 1) if len(at) > 2 and moment.max() > moment.min() else (0.0, 0.0)
    )
    fitted = slope * moment + intercept
    step = max(1, len(at) // _RESIDUAL_POINTS)
    return AssumptionTerm(
        name=name,
        correlation=float(examined.correlation[index]),
        statistic=float(examined.statistic[index]),
        p_value=float(examined.p_value[index]),
        points=[
            ResidualPoint(
                time=float(at[position]),
                log_hazard=float(scaled[position]),
                fitted=float(fitted[position]),
            )
            for position in range(0, len(at), step)
        ],
        slope=float(slope),
        intercept=float(intercept),
    )


def _time_varying(
    config: SurvivalConfig,
    metadata: pd.DataFrame,
    subjects: Sequence[str],
    subject_column: str | None,
    times: NDArray[np.float64],
    events: NDArray[np.int64],
    warnings: list[str],
) -> TimeVaryingEffects:
    """Fit covariates measured more than once. Each person must have a single outcome, which is
    checked.
    """
    column = config.measurement_time_column or ""
    if not subject_column or not subjects:
        raise InvalidInputError(
            "A covariate that changes needs a subject column, because the rows of one person "
            "have to be joined up before they can be put on a clock.",
            [{"code": "subject_column_missing"}],
        )
    for name in (column, *config.time_varying_covariates):
        if name not in metadata.columns:
            raise InvalidInputError(no_such_column(name, metadata.columns))
    measured_at = _times_of(metadata[column], column)
    order = {name: index for index, name in enumerate(dict.fromkeys(subjects))}
    index_of = np.asarray([order[name] for name in subjects], dtype=np.intp)
    per_person_time = np.zeros(len(order), dtype=float)
    per_person_event = np.zeros(len(order), dtype=np.int64)
    seen: set[int] = set()
    for row, person in enumerate(index_of):
        if int(person) in seen and (
            per_person_time[person] != times[row] or per_person_event[person] != events[row]
        ):
            raise InvalidInputError(
                f"{subjects[row]} has more than one outcome in {config.time_column!r} or "
                f"{config.event_column!r}. One person is followed once, however many times "
                "they were measured.",
                [{"code": "outcome_differs", "subject": subjects[row]}],
            )
        seen.add(int(person))
        per_person_time[person] = times[row]
        per_person_event[person] = events[row]
    values: list[NDArray[np.float64]] = []
    for name in config.time_varying_covariates:
        numbers = pd.to_numeric(metadata[name], errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(numbers).all():
            raise InvalidInputError(
                f"{name!r} holds values that are not numbers, and a covariate that changes is "
                "carried as a number. Encode it before the run.",
                [{"code": "covariate_not_numeric", "column": name}],
            )
        values.append(numbers)
    if int(pd.Series(list(subjects)).value_counts().max()) < 2:
        warnings.append(
            "Every person was measured once, so the covariates named in "
            "time_varying_covariates do not in fact change; they are fitted at their one value."
        )
    fit = time_varying_hazards(
        np.column_stack(values),
        index_of,
        measured_at,
        per_person_time,
        per_person_event,
        names=list(config.time_varying_covariates),
    )
    if fit.dropped_measurements:
        warnings.append(
            f"{many(fit.dropped_measurements, 'sample')} "
            f"{agree(fit.dropped_measurements, 'was', 'were')} measured after their person's "
            "follow-up "
            "had ended, or twice at one moment, so nothing could be at risk under them and they "
            "were left out of the time-varying model."
        )
    if not fit.converged:
        warnings.append(
            "The time-varying model did not settle within its rounds, so its coefficients are "
            "where it stopped rather than where it was going."
        )
    effects: list[HazardEffect] = []
    for index, name in enumerate(fit.names):
        coefficient = float(fit.coefficients[index])
        error = float(fit.standard_errors[index])
        effects.append(
            HazardEffect(
                name=name,
                hazard_ratio=float(np.exp(coefficient)),
                lower=float(np.exp(coefficient - 1.96 * error)) if error > 0 else None,
                upper=float(np.exp(coefficient + 1.96 * error)) if error > 0 else None,
                statistic=float(coefficient / error) if error > 0 else None,
                p_value=float(2.0 * stats.norm.sf(abs(coefficient / error))) if error > 0 else None,
                direction="shorter" if coefficient > 0 else "longer",
            )
        )
    warnings.append(
        "A covariate measured at one moment is held at that value until the next measurement, "
        "which is what the time-varying terms of this run assume and nothing here can check. "
        "A value that drifted between measurements is read as a step."
    )
    return TimeVaryingEffects(
        effects=effects,
        rows=fit.rows,
        people=fit.people,
        events=fit.events,
        dropped_measurements=fit.dropped_measurements,
        measurement_time_column=column,
        converged=fit.converged,
    )


class SurvivalEngine:
    kind: ClassVar[str] = "survival_analysis"
    modality: ClassVar[Modality] = Modality.TRANSCRIPTOMICS
    config_type: ClassVar[type[EngineConfig]] = SurvivalConfig
    result_type: ClassVar[type[BaseModel]] = SurvivalResult

    def run(self, config: SurvivalConfig, inputs: EngineInputs) -> EngineOutput:
        inputs.report_stage("loading")
        reading: list[str] = []
        data = load_expression(inputs.manifest, inputs.files, reading)
        # Log2, so the ratio is per doubling. Per single count it means nothing.
        measurement = inputs.manifest.measurement
        if measurement is None:
            raise InvalidInputError(
                "The manifest does not say what scale the values are on, and nothing here will "
                "guess it: counts and log2 values differ by more than a transform."
            )
        values, transform = to_log2(data.values, measurement.value_scale)
        metadata = data.metadata
        for column in (config.time_column, config.event_column):
            if column not in metadata.columns:
                raise InvalidInputError(no_such_column(column, metadata.columns))
        times = _times_of(metadata[config.time_column], config.time_column)
        events = _events_of(metadata[config.event_column], config.event_column, config.event_value)
        if int(events.sum()) < config.minimum_events:
            raise InvalidInputError(
                f"{int(events.sum())} of {len(events)} samples had the event, and the run asks "
                f"for at least {config.minimum_events}. A hazard estimated from a handful of "
                "events is noise with an interval around it.",
                [{"code": "too_few_events", "events": int(events.sum())}],
            )

        warnings = list(reading)
        stated = inputs.manifest.metadata_columns
        subject_column = config.subject_column or (stated.subject_id if stated else None)
        subjects: list[str] = []
        if subject_column:
            if subject_column not in metadata.columns:
                raise InvalidInputError(no_such_column(subject_column, metadata.columns))
            subjects = metadata[subject_column].astype(str).tolist()
        repeated = bool(subjects) and len(set(subjects)) < len(subjects)
        if repeated:
            warnings.append(
                f"{many(len(metadata), 'sample')} {agree(len(metadata), 'comes', 'come')} from "
                f"{many(len(set(subjects)), 'person', 'people')}, and every "
                "part of this run counts a person once: the curves and the log-rank test take "
                "one row per person, and the hazard ratios and the feature screen add a "
                "person's rows together before they square them. The competing-risks "
                "estimate takes one row per person too, and its model resamples people or "
                "adds their rows together depending on the interval asked for."
            )

        rows = np.arange(len(times))
        if repeated:
            # A curve counts people, so each person appears once. Their samples have to agree
            # about when they were followed and what happened; where they do not, this is not
            # a repeated measurement of one follow-up and nothing here will pick a winner.
            rows = _one_row_each(subjects, times, events, config.time_column, config.event_column)

        inputs.report_stage("curves")
        overall, curve_rows = _curve_of(
            "all subjects" if repeated else "all samples", times[rows], events[rows]
        )
        curves: list[GroupCurve] = []
        comparison: GroupComparison | None = None
        if config.group_column:
            if config.group_column not in metadata.columns:
                raise InvalidInputError(no_such_column(config.group_column, metadata.columns))
            labels = metadata[config.group_column].astype(str).to_numpy(dtype=np.str_)
            if repeated and len(
                {(subject, label) for subject, label in zip(subjects, labels.tolist(), strict=True)}
            ) > len(set(subjects)):
                raise InvalidInputError(
                    f"Some subject's samples carry more than one value of "
                    f"{config.group_column!r}, so the curves cannot count that subject once.",
                    [{"code": "subject_in_two_groups"}],
                )
            wanted = sorted(set(config.groups) or set(labels.tolist()))
            missing = [name for name in wanted if not (labels == name).any()]
            if missing:
                raise InvalidInputError(
                    f"No sample has {missing[0]!r} in {config.group_column!r}",
                    [{"code": "missing_group", "group": missing[0]}],
                )
            if len(wanted) < 2:
                raise InvalidInputError(
                    f"{config.group_column!r} holds one value, so there is nothing to compare"
                )
            if len(wanted) > 6:
                raise InvalidInputError(
                    f"{config.group_column!r} holds {len(wanted)} values. Name the ones to "
                    "compare in the run's groups; comparing more than six curves at once says "
                    "little that reading them apart does not."
                )
            chosen = np.isin(labels[rows], wanted)
            built = [
                _curve_of(
                    name,
                    times[rows][labels[rows] == name],
                    events[rows][labels[rows] == name],
                )
                for name in wanted
            ]
            curves = [curve for curve, _ in built]
            # The whole curve of every group, so nothing the thinning drops is lost.
            curve_rows = [row for _, group_rows in built for row in group_rows]
            thin = [curve.name for curve in curves if curve.events < 5]
            if thin:
                warnings.append(
                    f"{', '.join(repr(name) for name in thin)} had fewer than five events, so "
                    "that part of the comparison rests on very little."
                )
            result = log_rank(times[rows][chosen], events[rows][chosen], labels[rows][chosen])
            comparison = GroupComparison(
                statistic=result.statistic,
                p_value=result.p_value,
                degrees=result.degrees,
                observed=result.observed,
                expected={name: float(value) for name, value in result.expected.items()},
            )

        competing: CompetingRisks | None = None
        happened: NDArray[np.str_] | None = None
        if config.competing_values:
            # Not the same as censoring: these people can't have the event any more.
            wanted_value = config.event_value or ""
            happened = _competing_of(
                metadata[config.event_column],
                wanted_value,
                config.competing_values,
                config.event_column,
            )
            if repeated:
                # The curves already checked the time and the event; the cause is the one
                # part of a person's outcome they have not seen.
                cause_of: dict[str, str] = {}
                for row, subject in enumerate(subjects):
                    if cause_of.setdefault(subject, str(happened[row])) != str(happened[row]):
                        raise InvalidInputError(
                            f"{subject} has samples naming more than one cause in "
                            f"{config.event_column!r}. One person is followed once, however "
                            "many times they were measured.",
                            [{"code": "outcome_differs", "subject": subject}],
                        )
            estimate = cumulative_incidence(
                times[rows], happened[rows].tolist(), censored=_NOTHING_YET
            )
            plain = kaplan_meier(times[rows], events[rows])
            causes: list[CauseIncidence] = []
            for row, cause in enumerate(estimate.causes):
                step = max(1, len(estimate.times) // _REPORTED_INCIDENCE)
                final = float(estimate.incidence[row, -1])
                naive = 1.0 - plain.at(float(estimate.times[-1]))
                causes.append(
                    CauseIncidence(
                        cause=cause,
                        events=int(estimate.counts[row]),
                        final=final,
                        overstated_by=(naive / final - 1.0)
                        if cause == wanted_value and final > 0
                        else None,
                        steps=[
                            IncidenceStep(
                                time=float(estimate.times[index]),
                                incidence=float(estimate.incidence[row, index]),
                            )
                            for index in range(0, len(estimate.times), step)
                        ],
                    )
                )
            competing = CompetingRisks(
                censored_value=_NOTHING_YET,
                causes=causes,
                event_free=float(estimate.event_free[-1]),
            )
            of_interest = next((item for item in causes if item.cause == wanted_value), None)
            if of_interest is not None and of_interest.overstated_by is not None:
                warnings.append(
                    f"{sum(item.events for item in causes if item.cause != wanted_value)} "
                    "samples had a competing event. The curves above read those as still on "
                    f"their way to {wanted_value!r}, which overstates how many reach it "
                    f"by {of_interest.overstated_by:.0%} at the end of the follow-up. The "
                    "cumulative incidence is the number to quote."
                )

        inputs.report_stage("hazards")
        design, names = _covariate_design(metadata, config)
        covariate_effects: list[HazardEffect] = []
        if names:
            fit = cox(design, times, events)
            errors = (
                np.sqrt(
                    np.clip(
                        np.diag(robust_covariance(design, times, events, fit, subjects)), 0, None
                    )
                )
                if repeated
                else fit.standard_errors
            )
            for index, name in enumerate(names):
                coefficient = float(fit.coefficients[index])
                error = float(errors[index])
                covariate_effects.append(
                    HazardEffect(
                        name=name,
                        hazard_ratio=float(np.exp(coefficient)),
                        lower=float(np.exp(coefficient - 1.96 * error)) if error > 0 else None,
                        upper=float(np.exp(coefficient + 1.96 * error)) if error > 0 else None,
                        statistic=float(coefficient / error) if error > 0 else None,
                        p_value=float(2.0 * stats.norm.sf(abs(coefficient / error)))
                        if error > 0
                        else None,
                        direction="shorter" if coefficient > 0 else "longer",
                        separated=fit.separated,
                    )
                )
            if fit.separated:
                warnings.append(
                    "A covariate separates the outcome: everyone on one side of it had the "
                    "event before anyone on the other, so the likelihood keeps rising and the "
                    "hazard ratio reported for it is a floor, not an estimate."
                )
            elif not fit.converged:
                warnings.append(
                    "The hazards model did not settle within its rounds, so its coefficients "
                    "are where it stopped rather than where it was going."
                )

        subdistribution: SubdistributionEffects | None = None
        if config.subdistribution:
            if not names:
                raise InvalidInputError(
                    "A subdistribution model regresses something on the risk; name the "
                    "covariates to put in it.",
                    [{"code": "no_covariates"}],
                )
            if happened is None:
                raise InvalidInputError(
                    "A subdistribution model needs the competing events the run names.",
                    [{"code": "no_competing_values"}],
                )
            wanted_cause = config.event_value or ""
            competing_flag = ((happened != wanted_cause) & (happened != _NOTHING_YET)).astype(
                np.int64
            )
            leaning = _censoring_leans_on(design, times, happened, wanted_cause, names)
            subfit = fine_gray(
                design,
                times,
                (happened == wanted_cause).astype(np.int64),
                competing_flag,
                resamples=config.subdistribution_resamples,
                interval=config.subdistribution_interval,
                groups=list(subjects) if repeated else None,
                censoring_model=config.censoring_model,
            )
            censoring_check: AssumptionCheck | None = None
            if config.censoring_model == "cox":
                censoring_check = _censoring_holds_still(
                    design, times, happened, wanted_cause, names, config.assumption_transform
                )
            subdistribution = SubdistributionEffects(
                effects=[
                    HazardEffect(
                        name=name,
                        hazard_ratio=float(np.exp(subfit.coefficients[index])),
                        lower=float(np.exp(subfit.lower[index])),
                        upper=float(np.exp(subfit.upper[index])),
                        statistic=float(subfit.coefficients[index] / subfit.standard_errors[index])
                        if subfit.standard_errors[index] > 0
                        else None,
                        p_value=float(
                            2.0
                            * stats.norm.sf(
                                abs(subfit.coefficients[index] / subfit.standard_errors[index])
                            )
                        )
                        if subfit.standard_errors[index] > 0
                        else None,
                        direction="shorter" if subfit.coefficients[index] > 0 else "longer",
                    )
                    for index, name in enumerate(names)
                ],
                events=subfit.events,
                competing=subfit.competing,
                resamples=subfit.resamples,
                interval=subfit.interval,
                converged=subfit.converged,
                censoring_model=config.censoring_model,
                censoring_check=censoring_check,
            )
            if not subfit.converged:
                warnings.append(
                    "The subdistribution model did not settle within its rounds, so its "
                    "coefficients are where it stopped rather than where it was going."
                )
            if subfit.interval == "model":
                warnings.append(
                    "The subdistribution intervals are model-based, because no resamples were "
                    "asked for. A weighted likelihood's own variance is not the variance of "
                    "its estimate and carries no guarantee either way; on generated cohorts "
                    "it landed within a tenth of the bootstrap, but nothing here says it will "
                    "on yours. Ask for the sandwich or the bootstrap to be sure."
                )
            elif subfit.interval == "sandwich":
                warnings.append(
                    "The subdistribution intervals are the robust sandwich, which costs one "
                    "pass instead of a fit per resample. It covered a planted ratio as often "
                    "as the bootstrap on generated cohorts, and it accounts for the censoring "
                    "curve being estimated; set subdistribution_interval to bootstrap for the "
                    "slower answer this one was checked against."
                    if config.censoring_model == "kaplan_meier"
                    else "The subdistribution intervals are the robust sandwich, in one pass. "
                    "With a censoring model it leaves out the part that accounts for the "
                    "censoring curve being estimated, which is written for one shared curve: "
                    "over 240 generated cohorts with censoring leaning on the predictor the "
                    "interval still covered a planted ratio 231 times, at the same width as "
                    "the bootstrap, which refits the censoring model on every resample."
                )
            if config.censoring_model == "cox":
                warnings.append(
                    "The subdistribution weights come from a censoring model with the "
                    "covariates in it, so each person has their own censoring curve. That is "
                    "for a study where being censored depends on the covariates; where it does "
                    "not, the shared curve is what the method assumes and the two agree."
                )
                if censoring_check is not None:
                    drifted = [
                        term.name for term in censoring_check.terms if term.p_value < _SIGNIFICANT
                    ]
                    if drifted:
                        warnings.append(
                            "The censoring model's own hazard ratio did not hold still over the "
                            "follow-up for "
                            + ", ".join(repr(name) for name in drifted)
                            + ". One coefficient per covariate is what the model gives each "
                            "person their curve from, so the weights rest on a ratio that moved, "
                            "and the subdistribution estimate stays off even with the model in. "
                            "Splitting the follow-up, or a censoring model that is right for "
                            "this study, is what that asks for."
                        )
            elif leaning:
                warnings.append(
                    "Being censored depends on "
                    + ", ".join(repr(name) for name in leaning)
                    + " in this cohort "
                    f"(p below {_LEANING_P:g} in a model of the censoring), and the "
                    "subdistribution weights read one censoring curve for everyone, which "
                    "bends the estimate when that happens. Set censoring_model to cox to give "
                    "each person their own."
                )

        time_varying: TimeVaryingEffects | None = None
        if config.time_varying_covariates:
            time_varying = _time_varying(
                config, metadata, subjects, subject_column, times, events, warnings
            )

        assumption: AssumptionCheck | None = None
        if config.test_assumption:
            # Check the grouping too. The log-rank can't see curves that cross.
            columns, labelled = list(design.T), list(names)
            if config.group_column:
                levels = sorted(set(metadata[config.group_column].astype(str)))
                for level in levels[1:]:
                    columns.append(
                        np.asarray(
                            (metadata[config.group_column].astype(str) == level).astype(float),
                            dtype=float,
                        )
                    )
                    labelled.append(f"{config.group_column}={level}")
            if columns:
                checked = np.column_stack(columns)
                fitted = cox(checked, times, events)
                examined = proportional_hazards(
                    checked,
                    times,
                    events,
                    fitted,
                    labelled,
                    transform=config.assumption_transform,
                )
                assumption = AssumptionCheck(
                    transform=examined.transform,
                    events=examined.events,
                    terms=[
                        _assumption_term(name, index, examined, checked, times, events, fitted)
                        for index, name in enumerate(examined.names)
                        if np.isfinite(examined.statistic[index])
                    ],
                    global_statistic=examined.global_statistic,
                    global_p_value=examined.global_p_value,
                    degrees=examined.degrees,
                )
                moved = [
                    term.name
                    for term in assumption.terms
                    if term.p_value is not None and term.p_value < _SIGNIFICANT
                ]
                if moved:
                    warnings.append(
                        f"The hazard ratio did not hold still over the follow-up for "
                        f"{', '.join(repr(name) for name in moved)}. The ratio reported for it "
                        "is an average over a period in which the effect moved, so it may "
                        "describe no part of that period."
                    )

        periods: PeriodHazardsResult | None = None
        if (config.period_breaks or config.find_period_break) and config.group_column:
            levels = sorted(set(metadata[config.group_column].astype(str)))
            if len(levels) != 2:
                raise InvalidInputError(
                    "A hazard ratio per period is a ratio between two groups, and "
                    f"{config.group_column!r} holds {len(levels)}. Name the two to compare.",
                    [{"code": "too_many_groups_for_periods", "groups": len(levels)}],
                )
            if config.period_breaks and max(config.period_breaks) >= float(times.max()):
                raise InvalidInputError(
                    f"A break at {max(config.period_breaks)} falls at or after the longest "
                    f"follow-up here ({float(times.max()):.3g}), so the last period holds "
                    "nobody.",
                    [{"code": "break_past_follow_up"}],
                )
            indicator = np.asarray(
                (metadata[config.group_column].astype(str) == levels[1]).astype(float),
                dtype=float,
            )
            searched_break: SearchedBreak | None = None
            priced_break: TestedBreak | None = None
            fitted_periods: PeriodHazards
            if config.find_period_break and config.break_search in {
                "whole_cohort",
                "approximate",
            }:
                try:
                    priced_break = period_break_for_everyone(
                        indicator,
                        times,
                        events,
                        simulations=config.break_simulations,
                        seed=config.break_search_seed,
                        priced=(
                            "approximate" if config.break_search == "approximate" else "simulated"
                        ),
                    )
                except ValueError as failure:
                    raise InvalidInputError(
                        f"The break could not be searched for: {failure}",
                        [{"code": "break_not_searchable"}],
                    ) from failure
                fitted_periods = priced_break.hazards
                earned = (
                    f"from {priced_break.simulations} cohorts drawn with one constant effect "
                    "and searched the same way"
                    if priced_break.simulations
                    else "from an approximation that errs upward, so a change it does not "
                    "find may still be there; simulate the search to settle it"
                )
                warnings.append(
                    f"The break at {priced_break.break_at:.3g} was chosen on all "
                    f"{len(times)} people, from {len(priced_break.candidates)} candidates, so "
                    "the ratios below are the strongest the search could find and read high. "
                    f"Whether the effect changes at all is p={priced_break.p_value:.3g}, "
                    f"{earned}. Read that, not the p-value of this fit."
                )
            elif config.find_period_break:
                try:
                    searched_break = search_period_break(
                        indicator, times, events, seed=config.break_search_seed
                    )
                except ValueError as failure:
                    raise InvalidInputError(
                        f"The break could not be searched for: {failure}",
                        [{"code": "break_not_searchable"}],
                    ) from failure
                fitted_periods = searched_break.hazards
                warnings.append(
                    f"The break at {searched_break.break_at:.3g} was chosen on "
                    f"{searched_break.searched_people} people and the ratios below come from "
                    f"the other {searched_break.tested_people}, "
                    "who had no part in choosing it. Both halves are smaller than the cohort, "
                    "so this says less than a stated break would, and says it honestly."
                )
            else:
                fitted_periods = period_hazards(
                    indicator, times, events, config.period_breaks, design if names else None
                )
            periods = PeriodHazardsResult(
                breaks=[float(value) for value in fitted_periods.breaks],
                searched=searched_break is not None or priced_break is not None,
                search_method=(
                    "split_sample"
                    if searched_break
                    else config.break_search
                    if priced_break
                    else None
                ),
                search_p_value=priced_break.p_value if priced_break else None,
                search_simulations=priced_break.simulations if priced_break else None,
                candidates=[
                    float(value)
                    for value in (
                        searched_break.candidates
                        if searched_break
                        else priced_break.candidates
                        if priced_break
                        else []
                    )
                ],
                searched_people=(
                    searched_break.searched_people
                    if searched_break
                    else len(times)
                    if priced_break
                    else None
                ),
                tested_people=searched_break.tested_people if searched_break else None,
                periods=[
                    PeriodEffect(
                        name=f"{config.group_column}={levels[1]}",
                        start=float(fitted_periods.starts[index]),
                        end=float(fitted_periods.ends[index]),
                        events=int(fitted_periods.events[index]),
                        hazard_ratio=float(np.exp(fitted_periods.coefficients[index])),
                        lower=float(
                            np.exp(
                                fitted_periods.coefficients[index]
                                - 1.96 * fitted_periods.standard_errors[index]
                            )
                        )
                        if fitted_periods.standard_errors[index] > 0
                        else None,
                        upper=float(
                            np.exp(
                                fitted_periods.coefficients[index]
                                + 1.96 * fitted_periods.standard_errors[index]
                            )
                        )
                        if fitted_periods.standard_errors[index] > 0
                        else None,
                    )
                    for index in range(len(fitted_periods.coefficients))
                ],
                difference_statistic=fitted_periods.difference_statistic,
                difference_p_value=fitted_periods.difference_p_value,
                degrees=fitted_periods.degrees,
                converged=fitted_periods.converged,
            )
            sparse = sum(1 for period in periods.periods if period.events < 5)
            if sparse:
                warnings.append(
                    f"{sparse} of the periods hold fewer than five events, so the ratio "
                    "reported for them is barely an estimate. Fewer breaks, or breaks placed "
                    "where the events are, would say more."
                )

        inputs.report_stage("screening")
        features: list[HazardEffect] = []
        tested = 0
        if config.screen_features and values.shape[1]:
            matrix = values.to_numpy(dtype=float).T
            usable = np.isfinite(matrix).all(axis=1) & (matrix.std(axis=1) > 0)
            tested = int(usable.sum())
            if tested < values.shape[1]:
                warnings.append(
                    f"{values.shape[1] - tested} of {values.shape[1]} features are constant or "
                    "hold values that are not numbers, so they were not tested."
                )
            if tested:
                statistic, p_value, score = (
                    clustered_score_screen(matrix[usable], times, events, subjects)
                    if repeated
                    else score_screen(matrix[usable], times, events)
                )
                adjusted = stats.false_discovery_control(p_value)
                feature_names = list(values.columns[usable])
                # Report what passes, plus a few beyond it so that the edge is visible. A
                # table of a hundred features where one passed is mostly a list of noise.
                passing = int((adjusted < _SIGNIFICANT).sum())
                kept = min(max(passing + _SHOWN_BEYOND, _SHOWN_BEYOND), _REPORTED_FEATURES)
                order = np.argsort(p_value)[:kept]
                for index in order:
                    name = str(feature_names[index])
                    column = matrix[usable][index][:, None]
                    single = cox(column, times, events)
                    coefficient = float(single.coefficients[0])
                    error = float(
                        np.sqrt(
                            max(
                                float(
                                    robust_covariance(column, times, events, single, subjects)[0, 0]
                                ),
                                0.0,
                            )
                        )
                        if repeated
                        else single.standard_errors[0]
                    )
                    held = (
                        proportional_hazards(
                            column,
                            times,
                            events,
                            single,
                            [name],
                            transform=config.assumption_transform,
                        ).p_value[0]
                        if config.test_assumption and not single.separated
                        else None
                    )
                    features.append(
                        HazardEffect(
                            name=name,
                            hazard_ratio=float(np.exp(coefficient))
                            if not single.separated
                            else None,
                            lower=float(np.exp(coefficient - 1.96 * error))
                            if error > 0 and not single.separated
                            else None,
                            upper=float(np.exp(coefficient + 1.96 * error))
                            if error > 0 and not single.separated
                            else None,
                            statistic=float(statistic[index]),
                            p_value=float(p_value[index]),
                            q_value=float(adjusted[index]),
                            direction="shorter" if score[index] > 0 else "longer",
                            separated=single.separated,
                            assumption_p_value=(
                                None if held is None or np.isnan(held) else float(held)
                            ),
                        )
                    )
                found = int((adjusted < _SIGNIFICANT).sum())
                if found == 0:
                    warnings.append(
                        f"No feature is associated with the time to the event once the "
                        f"{many(tested, 'test')} {agree(tested, 'is', 'are')} corrected for. "
                        "The strongest is reported anyway, "
                        "and it is what the strongest of that many tests looks like when "
                        "nothing is there."
                    )
                elif found > tested // 2:
                    warnings.append(
                        f"{found} of {tested} features pass the correction, which is more than "
                        "half of them. That usually means the samples differ in something "
                        "besides the outcome, such as when they were processed."
                    )

        censored = int(len(events) - events.sum())
        if censored > 0.9 * len(events):
            warnings.append(
                f"{censored} of {len(events)} samples were still event-free when last seen. "
                "The curves rest on the few events there were, and their later part especially."
            )
        unit = config.time_unit or ""
        methods = [
            f"Values: {transform}, so a hazard ratio for a feature is per doubling",
            f"Repeated samples: {len(metadata)} samples from {len(set(subjects))} people, so "
            "the hazard intervals use a robust variance grouped by person (Lin and Wei)"
            if repeated
            else "Repeated samples: none; every sample is its own person",
            f"Outcome: time in {config.time_column!r}"
            + (f", measured in {unit}" if unit else ", in the study's own unit"),
            f"Event: {config.event_column!r}"
            + (
                f", counted where it holds {config.event_value!r}"
                if config.event_value
                else ", read as 1 and 0"
            ),
            "Curves: Kaplan-Meier, with Greenwood's variance on the log-log scale for the "
            "interval, so that it stays between 0 and 1",
            "Comparison: the log-rank test, which weighs every event time alike"
            if comparison
            else "Comparison: none was asked for",
            "Hazards: Cox's proportional hazards by Newton-Raphson on Breslow's partial likelihood"
            if names
            else "Hazards: no covariate was named",
            "Subdistribution: Fine and Gray's weighted likelihood over the same covariates, "
            + (
                f"with {config.subdistribution_resamples} people-level resamples for the intervals"
                if config.subdistribution_resamples
                else "with model-based intervals"
            )
            if config.subdistribution
            else "Subdistribution: none; the hazard ratios above are cause-specific",
            "Time-varying covariates: "
            + ", ".join(config.time_varying_covariates)
            + f", read from {config.measurement_time_column!r} as counting-process rows, each "
            "value at risk from its own measurement until the next"
            if config.time_varying_covariates
            else "Time-varying covariates: none; every covariate is held at one value",
            "Assumption: scaled Schoenfeld residuals against "
            f"{config.assumption_transform} time, per term and over the terms together"
            if assumption
            else "Assumption: proportional hazards was assumed and not tested",
            f"Screen: the score test of each feature on its own, which for a grouping is the "
            f"log-rank itself, over {tested} features with Benjamini-Hochberg over them "
            + ("together, each person's samples added up first" if repeated else "together")
            if tested
            else "Screen: none was asked for",
        ]
        drawn = [overall, *curves]
        thinned = [curve for curve in drawn if len(curve.steps) < curve.step_count]
        if thinned:
            named = ", ".join(repr(curve.name) for curve in thinned)
            warnings.append(
                f"Thinned to {_REPORTED_STEPS} steps: {named}. Those change more often than a "
                "result carries, so the steps are spread evenly over the follow-up rather than "
                "cut off part way through it. The shape is the estimate's own, and curves.csv "
                "holds every change."
            )
        return EngineOutput(
            tables={"curves": _curve_table(curve_rows)},
            result=SurvivalResult(
                sample_count=len(times),
                subject_count=len(set(subjects)),
                analysis_unit="subjects with repeated samples" if repeated else "samples",
                event_count=int(events.sum()),
                censored_count=censored,
                median_follow_up=float(np.median(times)),
                time_unit=unit,
                overall=overall,
                curves=curves,
                comparison=comparison,
                covariate_effects=covariate_effects,
                assumption=assumption,
                subdistribution=subdistribution,
                time_varying=time_varying,
                period_hazards=periods,
                competing_risks=competing,
                tested_features=tested,
                features=features,
                adjusted_for=[*config.numeric_covariates, *config.categorical_covariates],
                methods=methods,
                warnings=warnings,
                limitations=list(LIMITATIONS),
            ),
        )

    def render_report(
        self,
        result: Mapping[str, Any],
        manifest: DatasetManifest,
        provenance: Mapping[str, Any],
    ) -> str:
        parsed = SurvivalResult.model_validate(result)
        unit = f" {parsed.time_unit}" if parsed.time_unit else ""
        lines = [
            "# Survival report",
            "",
            BANNER,
            "",
            *dataset_section(manifest, provenance),
            "## Methods",
            "",
            *bullets(parsed.methods),
            "## Cohort",
            "",
            *bullets(
                [
                    f"{parsed.sample_count} samples, {parsed.event_count} with the event and "
                    f"{parsed.censored_count} still event-free when last seen",
                    f"Median time observed: {number(parsed.median_follow_up, 2)}{unit}",
                    f"Median survival: {number(parsed.overall.median_survival, 2)}{unit}"
                    if parsed.overall.median_survival is not None
                    else "Median survival: not reached, because the estimate never falls to a "
                    "half within the time this study watched",
                ]
            ),
            *_curve_lines(parsed),
            *_comparison_lines(parsed),
            *_competing_lines(parsed),
            *_covariate_lines(parsed),
            *_subdistribution_lines(parsed),
            *_time_varying_lines(parsed),
            *_assumption_lines(parsed),
            *_period_lines(parsed),
            *_feature_lines(parsed),
            "## Warnings",
            "",
            # bullets() writes its own "- None" for an empty list; the sentence this used
            # instead was the one report in eight that did not match the rest.
            *bullets(parsed.warnings),
            "## Limitations",
            "",
            *bullets(parsed.limitations),
            *reproducibility_section(provenance),
        ]
        return "\n".join(lines)


def _curve_lines(parsed: SurvivalResult) -> list[str]:
    if not parsed.curves:
        return []
    unit = f" ({parsed.time_unit})" if parsed.time_unit else ""
    return [
        "## Each group",
        "",
        *table(
            ["Group", "Samples", "Events", f"Median survival{unit}"],
            [
                [
                    escape(curve.name),
                    str(curve.samples),
                    str(curve.events),
                    number(curve.median_survival, 2)
                    if curve.median_survival is not None
                    else "not reached",
                ]
                for curve in parsed.curves
            ],
        ),
        "",
        *(
            [
                "Every change of every curve is in "
                "`/api/v1/runs/{run_id}/tables/curves.csv`; a curve that changes more often than "
                "a result carries is thinned evenly over the follow-up for the figure.",
                "",
            ]
            if any(len(curve.steps) < curve.step_count for curve in parsed.curves)
            else []
        ),
    ]


def _comparison_lines(parsed: SurvivalResult) -> list[str]:
    if parsed.comparison is None:
        return []
    test = parsed.comparison
    ratios = {
        name: (test.observed[name] / test.expected[name] if test.expected[name] else float("nan"))
        for name in test.observed
    }
    return [
        "## The comparison",
        "",
        f"Log-rank over {test.degrees + 1} groups: chi-squared {number(test.statistic, 2)} on "
        f"{test.degrees} degree{'' if test.degrees == 1 else 's'} of freedom, "
        f"p = {number(test.p_value)}. The expected events are "
        "what each group would have contributed if the grouping did not matter, so a group with "
        "more than it expected is the one doing worse.",
        "",
        *table(
            ["Group", "Events", "Expected", "Observed over expected"],
            [
                [
                    escape(name),
                    str(test.observed[name]),
                    number(test.expected[name], 2),
                    number(ratios[name], 2),
                ]
                for name in sorted(test.observed)
            ],
        ),
        "",
    ]


def _competing_lines(parsed: SurvivalResult) -> list[str]:
    if parsed.competing_risks is None or not parsed.competing_risks.causes:
        return []
    risks = parsed.competing_risks
    unit = f" {parsed.time_unit}" if parsed.time_unit else ""
    overstated = next((cause for cause in risks.causes if cause.overstated_by is not None), None)
    caution = (
        f"One minus the curve above puts the event of interest "
        f"{overstated.overstated_by:.0%} higher than it is, because it reads a competing "
        "event as someone still on their way to this one."
        if overstated is not None
        else ""
    )
    return [
        "## What happened first",
        "",
        "More than one kind of event can happen here, and only the first one does. A person "
        "who had a competing event is not censored: censoring means the study stopped "
        "watching someone who was still on their way, and they are not. These are cumulative "
        "incidences, Aalen and Johansen's estimate, which is the share who have actually had "
        f"each event by the end of the follow-up{unit}. They and the event-free share add to "
        f"one, which one minus a survival curve does not. {caution}",
        "",
        *table(
            ["What happened", "People", "Share by the end"],
            [
                *(
                    [escape(cause.cause), str(cause.events), number(cause.final, 3)]
                    for cause in risks.causes
                ),
                ["none of them", "", number(risks.event_free, 3)],
            ],
        ),
        "",
    ]


def _effect_table(effects: Sequence[HazardEffect], *, with_q: bool) -> list[str]:
    headings = ["Term", "Hazard ratio", "95% interval", "p"]
    if with_q:
        headings.append("q")
    held = any(effect.assumption_p_value is not None for effect in effects)
    if held:
        headings.append("Ratio held still (p)")
    return table(
        headings,
        [
            [
                escape(effect.name),
                number(effect.hazard_ratio, 3)
                if effect.hazard_ratio is not None
                else "not estimable",
                f"{number(effect.lower, 2)} to {number(effect.upper, 2)}"
                if effect.lower is not None and effect.upper is not None
                else "",
                number(effect.p_value),
                *([number(effect.q_value)] if with_q else []),
                *([number(effect.assumption_p_value)] if held else []),
            ]
            for effect in effects
        ],
    )


def _covariate_lines(parsed: SurvivalResult) -> list[str]:
    if not parsed.covariate_effects:
        return []
    return [
        "## What the covariates do",
        "",
        "All of them are in one model, so each ratio is for that term with the others held "
        "fixed. A ratio above one means events arrived sooner as the term rose.",
        "",
        *_effect_table(parsed.covariate_effects, with_q=False),
        "",
    ]


def _subdistribution_lines(parsed: SurvivalResult) -> list[str]:
    if parsed.subdistribution is None or not parsed.subdistribution.effects:
        return []
    fitted = parsed.subdistribution
    return [
        "## The risk of the event itself",
        "",
        f"The ratios above are cause-specific: they describe the rate of the event among "
        f"people who have not yet had anything. These are Fine and Gray's, over "
        f"{many(fitted.events, 'event')} of interest and {fitted.competing} competing "
        f"{agree(fitted.competing, 'one', 'ones')}, and they "
        "describe the chance of the event happening at all, which is what the cumulative "
        "incidence draws. A covariate can raise one and lower the other, and that is not a "
        "contradiction: the second question includes being taken by something else first."
        + (
            f" The intervals come from {fitted.resamples} resamples of the people."
            if fitted.interval == "bootstrap" and fitted.resamples
            else " The intervals are the robust sandwich, one pass over the people's own "
            "score rows, which covered a planted ratio as often as the bootstrap on "
            "generated cohorts."
            if fitted.interval == "sandwich"
            else " The intervals are the weighted likelihood's own, which carries no "
            "guarantee of being the spread of the estimate."
        ),
        "",
        *_effect_table(fitted.effects, with_q=False),
        "",
        *_censoring_model_lines(fitted),
    ]


def _censoring_model_lines(fitted: SubdistributionEffects) -> list[str]:
    """What the weights were read from, and whether the model behind them held."""
    if fitted.censoring_model != "cox":
        return []
    check = fitted.censoring_check
    held = check is not None and all(term.p_value >= _SIGNIFICANT for term in check.terms)
    return [
        "The weights come from a censoring model with the covariates in it, so each person has "
        "their own censoring curve rather than the cohort's."
        + (
            " Its own hazard ratios held still over the follow-up, which is what the model assumes."
            if held
            else " Its own hazard ratios did not hold still over the follow-up, so the weights "
            "rest on a censoring ratio that describes no part of it; the warnings name the "
            "covariates."
            if check is not None
            else ""
        ),
        "",
    ]


def _time_varying_lines(parsed: SurvivalResult) -> list[str]:
    if parsed.time_varying is None:
        return []
    fitted = parsed.time_varying
    return [
        "## Covariates that changed during the follow-up",
        "",
        f"{fitted.people} people became {fitted.rows} rows of the model, one for each stretch "
        f"of time between measurements, carrying {fitted.events} events between them. A value "
        f"measured at a moment in {escape(fitted.measurement_time_column)!r} is at risk from "
        "that moment and not before, so a later value cannot explain an earlier event, and it "
        "is held at what it was until the next measurement."
        + (
            f" {fitted.dropped_measurements} measurements fell after their person's follow-up "
            "had ended and were left out."
            if fitted.dropped_measurements
            else ""
        ),
        "",
        *_effect_table(fitted.effects, with_q=False),
        "",
        "A ratio here says what happens while the covariate holds that value, which is not the "
        "same question as what happens to someone who will one day reach it.",
        "",
    ]


# "Over all 1 terms together" was what a one-term model said.
def _over(degrees: int) -> str:
    return "Over the one term" if degrees == 1 else f"Over all {degrees} terms together"


def _assumption_lines(parsed: SurvivalResult) -> list[str]:
    if parsed.assumption is None or not parsed.assumption.terms:
        return []
    check = parsed.assumption
    moved = [term for term in check.terms if term.p_value < _SIGNIFICANT]
    verdict = (
        "The ratio moved over the follow-up for "
        + ", ".join(f"`{escape(term.name)}`" for term in moved)
        + ". Read the single ratio reported for it as an average of a changing thing, and the "
        "curves rather than the number."
        if moved
        else "Nothing here says the ratios moved. That is not the same as showing they held "
        "still: with this many events the test sees a large change, not a small one."
    )
    return [
        "## Did the effects hold still?",
        "",
        f"{check.method[0].upper()}{check.method[1:]}, with time entering as "
        f"{check.transform}, over {check.events} events. "
        f"A proportional hazards model says one ratio describes the whole follow-up; this is "
        f"the check of that. {_over(check.degrees)}: chi-squared "
        f"{number(check.global_statistic, 2)}, p = {number(check.global_p_value)}. {verdict}",
        "",
        *table(
            ["Term", "Correlation with time", "Chi-squared", "p"],
            [
                [
                    escape(term.name),
                    number(term.correlation, 3),
                    number(term.statistic, 2),
                    number(term.p_value),
                ]
                for term in check.terms
            ],
        ),
        "",
        "A negative correlation means the effect faded as time passed, a positive one that it "
        "grew.",
        "",
    ]


def _period_lines(parsed: SurvivalResult) -> list[str]:
    if parsed.period_hazards is None or not parsed.period_hazards.periods:
        return []
    split = parsed.period_hazards
    unit = f" {parsed.time_unit}" if parsed.time_unit else ""
    agree = (
        "The periods differ by more than chance would explain, so the single ratio above is "
        "an average of these and describes no part of the follow-up on its own."
        if split.difference_p_value < _SIGNIFICANT
        else "Nothing here says the periods differ, so the single ratio above is not "
        "contradicted by this split."
    )
    return [
        "## The ratio in each stretch of the follow-up",
        "",
        f"The follow-up was cut at {', '.join(number(value, 3) for value in split.breaks)}"
        f"{unit} and the grouping given a hazard ratio of its own in each stretch. Nobody is "
        "counted twice: a person is in the risk set of a period only between entering it and "
        f"leaving it. The periods differ: chi-squared {number(split.difference_statistic, 2)} "
        f"on {split.degrees} degree{'' if split.degrees == 1 else 's'} of freedom, "
        f"p = {number(split.difference_p_value)}. "
        f"{agree}",
        "",
        *table(
            ["From", "To", "Events", "Hazard ratio", "95% interval"],
            [
                [
                    number(period.start, 3),
                    number(period.end, 3),
                    str(period.events),
                    number(period.hazard_ratio, 3),
                    f"{number(period.lower, 2)} to {number(period.upper, 2)}"
                    if period.lower is not None and period.upper is not None
                    else "",
                ]
                for period in split.periods
            ],
        ),
        "",
        _break_provenance(split),
        "",
    ]


def _break_provenance(split: PeriodHazardsResult) -> str:
    """Say where the break came from; it decides which p-value means anything."""
    if split.search_method == "approximate":
        return (
            f"Where the break came from matters. {len(split.candidates)} candidate moments "
            f"were fitted on all {split.searched_people} people and the one whose periods "
            "disagreed most was kept, so the ratios above are the strongest the search could "
            "find and the p-value beside them is about a break chosen for being strong. "
            f"Whether the effect changes at all is p={number(split.search_p_value, 3)}, read "
            "off an approximation for a search over the whole span rather than from drawn "
            "cohorts. It errs upward by construction and measurably does: on cohorts whose "
            "effect never changes it reads about twice the simulated answer. So a change it "
            "finds is worth believing and a change it misses is not ruled out — set "
            "break_search to whole_cohort to settle that one by simulation."
        )
    if split.search_method == "whole_cohort":
        return (
            f"Where the break came from matters. {len(split.candidates)} candidate moments "
            f"were fitted on all {split.searched_people} people and the one whose periods "
            "disagreed most was kept, so the ratios above are the strongest the search could "
            "find and the p-value beside them is about a break chosen for being strong. The "
            f"honest question is whether the effect changes at all, and the answer is "
            f"p={number(split.search_p_value, 3)}: that is how often a cohort with one "
            f"constant effect, drawn {split.search_simulations} times from a model fitted to "
            "these same people and their follow-up, searched its way to a disagreement as "
            "large as this one. Read that p-value, not the one in the table."
        )
    if split.searched:
        return (
            "Where the break came from matters, and here it was searched for rather than "
            f"stated: {len(split.candidates)} candidate moments were fitted on "
            f"{split.searched_people} of the people, the one whose periods disagreed most was "
            f"kept, and the ratios and the p-value above come from the other "
            f"{split.tested_people}, who had no part in choosing it. So the p-value is a test "
            "of this break on people it was not chosen from. Both halves are smaller than the "
            "cohort, so a real change has to be larger here to show."
        )
    return (
        "Where the breaks came from matters: choosing them by looking at this data and then "
        "testing the same data would make the p-value above optimistic. It is a test of "
        "whether the periods differ at all, not of whether these are the right breaks."
    )


def _feature_lines(parsed: SurvivalResult) -> list[str]:
    if not parsed.features:
        return []
    found = sum(
        1 for effect in parsed.features if effect.q_value is not None and effect.q_value < 0.05
    )
    passes = "feature passes" if found == 1 else "features pass"
    adjusted = (
        f" The hazards are not adjusted for {', '.join(parsed.adjusted_for)}: each feature is "
        "tested on its own."
        if parsed.adjusted_for
        else ""
    )
    return [
        "## Features against the time to the event",
        "",
        f"{many(parsed.tested_features, 'feature')} "
        f"{agree(parsed.tested_features, 'was', 'were')} tested and {found} {passes} a false "
        "discovery "
        f"rate of 5%. The {len(parsed.features)} strongest are listed, which is those and a few "
        "past them, so that the edge of the finding is visible. The test is the score test, "
        "which is the log-rank generalised to a measurement; the hazard ratio beside it comes "
        f"from fitting that one feature.{adjusted}",
        "",
        *_effect_table(parsed.features, with_q=True),
        "",
    ]


def _censoring_holds_still(
    design: NDArray[np.float64],
    times: NDArray[np.float64],
    happened: NDArray[np.str_],
    wanted_cause: str,
    names: Sequence[str],
    transform: str,
) -> AssumptionCheck | None:
    """Whether the censoring model the weights came from holds over the follow-up."""
    examined = censoring_hazards(
        design,
        times,
        (happened == wanted_cause).astype(np.int64),
        ((happened != wanted_cause) & (happened != _NOTHING_YET)).astype(np.int64),
        list(names),
        transform=transform,
    )
    if examined is None:
        return None
    return AssumptionCheck(
        transform=examined.transform,
        events=examined.events,
        terms=[
            AssumptionTerm(
                name=name,
                correlation=float(examined.correlation[index]),
                statistic=float(examined.statistic[index]),
                p_value=float(examined.p_value[index]),
            )
            for index, name in enumerate(examined.names)
            if np.isfinite(examined.statistic[index])
        ],
        global_statistic=examined.global_statistic,
        global_p_value=examined.global_p_value,
        degrees=examined.degrees,
    )


def _censoring_leans_on(
    design: NDArray[np.float64],
    times: NDArray[np.float64],
    happened: NDArray[np.str_],
    wanted_cause: str,
    names: Sequence[str],
) -> list[str]:
    """Which covariates the censoring itself depends on, if any.

    The subdistribution weights rest on one censoring curve for the whole cohort. A Cox model of
    being censored is the cheapest way to see whether that holds, and it is the same model the
    run can then be asked to weight by.
    """
    lost = (happened == _NOTHING_YET).astype(np.int64)
    if int(lost.sum()) < 10 or design.shape[0] != len(times):
        return []
    try:
        fitted = cox(design, times, lost)
    except (ValueError, np.linalg.LinAlgError):
        return []
    if not fitted.converged or fitted.separated:
        return []
    found: list[str] = []
    for index, name in enumerate(names):
        error = float(fitted.standard_errors[index])
        if error <= 0:
            continue
        p_value = float(2.0 * stats.norm.sf(abs(float(fitted.coefficients[index]) / error)))
        if p_value < _LEANING_P:
            found.append(str(name))
    return found
