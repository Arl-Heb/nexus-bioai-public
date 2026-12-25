"""Time-to-event methods against hand computations, known identities and planted truth."""

from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray
from pydantic import ValidationError

from nexus.core.errors import InvalidInputError
from nexus.datasets.synthetic import SyntheticConfig, SyntheticDataset, generate
from nexus.engines.base import EngineInputs
from nexus.engines.survival.analysis import (
    SEPARATION_LIMIT,
    _censoring_correction,
    _censoring_weights,
    _event_residuals,
    _fine_gray_coefficients,
    _partial,
    _subdistribution_scores,
    approximate_break_p_value,
    baseline_cumulative_hazard,
    censoring_hazards,
    counting_process,
    cox,
    cumulative_incidence,
    fine_gray,
    kaplan_meier,
    log_rank,
    period_break_for_everyone,
    period_hazards,
    proportional_hazards,
    robust_covariance,
    sandwich_variance,
    score_residuals,
    score_test,
    search_period_break,
    split_follow_up,
    time_varying_hazards,
)
from nexus.engines.survival.engine import SurvivalEngine
from nexus.engines.survival.schemas import SurvivalConfig, SurvivalResult
from nexus.figures.specs import figures_for

pytestmark = pytest.mark.scientific


def test_the_survival_curve_is_the_product_worked_out_by_hand() -> None:
    """Ten observations, four of them censored, stepped through one event time at a time."""
    times = np.array([6, 6, 6, 6, 7, 9, 10, 10, 11, 13], dtype=float)
    events = np.array([1, 1, 1, 0, 1, 0, 1, 0, 0, 1], dtype=np.int64)
    curve = kaplan_meier(times, events)

    # The estimate only steps where an event happened, not where someone was last seen.
    np.testing.assert_allclose(curve.times, [6, 7, 10, 13])
    np.testing.assert_allclose(curve.at_risk, [10, 6, 4, 1])
    np.testing.assert_allclose(curve.events, [3, 1, 1, 1])
    # 7/10, then times 5/6, then 3/4, then 0/1.
    expected = np.array([0.7, 0.7 * 5 / 6, 0.7 * 5 / 6 * 3 / 4, 0.0])
    np.testing.assert_allclose(curve.survival, expected)
    assert curve.median == 10.0
    # Between two event times the estimate holds its last value, and it starts at one.
    assert curve.at(6.5) == pytest.approx(0.7)
    assert curve.at(0.0) == 1.0
    assert curve.at(100.0) == 0.0
    # The interval holds the estimate and stays inside 0 to 1 where a symmetric one would not.
    assert np.all(curve.lower <= curve.survival + 1e-12)
    assert np.all(curve.upper >= curve.survival - 1e-12)
    assert np.all((curve.lower >= 0.0) & (curve.upper <= 1.0))


def test_a_study_where_nobody_had_the_event_says_so_rather_than_falling() -> None:
    curve = kaplan_meier(np.array([3.0, 4.0, 5.0]), np.array([0, 0, 0], dtype=np.int64))

    np.testing.assert_allclose(curve.survival, [1.0])
    assert np.isnan(curve.median)


def test_the_log_rank_compares_what_happened_with_what_was_expected() -> None:
    """Seven people with every event observed against twelve mostly still waiting."""
    times = np.array(
        [6, 7, 10, 13, 16, 22, 23, 6, 9, 10, 11, 17, 19, 20, 25, 32, 32, 34, 35], dtype=float
    )
    events = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 1, 0, 0, 0, 0], dtype=np.int64)
    groups = np.array(["A"] * 7 + ["B"] * 12)
    result = log_rank(times, events, groups)

    assert result.degrees == 1
    assert result.observed == {"A": 7, "B": 5}
    # Every event is expected somewhere, so the two expectations add to the events observed.
    assert sum(result.expected.values()) == pytest.approx(12.0)
    assert result.expected["A"] == pytest.approx(3.44, abs=0.05)
    assert result.statistic == pytest.approx(5.59, abs=0.05)
    assert result.p_value < 0.02
    # The group with more events than expected is the one doing worse.
    assert result.ratios["A"] > 1.0 > result.ratios["B"]


def test_the_log_rank_is_the_score_test_of_the_same_model() -> None:
    """One binary predictor and no tied times: the two statistics are one statistic."""
    generator = np.random.default_rng(0)
    times = np.sort(generator.uniform(1, 100, 40))
    events = generator.integers(0, 2, 40).astype(np.int64)
    groups = np.where(generator.random(40) < 0.5, "x", "y")

    ranked = log_rank(times, events, groups)
    statistic, p_value = score_test((groups == "y").astype(float)[:, None], times, events)

    assert statistic == pytest.approx(ranked.statistic, rel=1e-10)
    assert p_value == pytest.approx(ranked.p_value, rel=1e-10)


def test_the_partial_likelihoods_gradient_is_the_slope_it_claims() -> None:
    """Checked against the likelihood itself, so an error in the derivation cannot hide."""
    generator = np.random.default_rng(1)
    predictors = generator.normal(size=(60, 2))
    base = generator.exponential(1.0, 60) / np.exp(predictors @ np.array([0.8, -0.4]))
    censoring = generator.exponential(2.0, 60)
    times = np.minimum(base, censoring)
    events = (base <= censoring).astype(np.int64)
    beta = np.array([0.3, 0.1])

    _, gradient, hessian = _partial(predictors, times, events, beta)
    step = 1e-6
    numeric = np.array(
        [
            (
                _partial(predictors, times, events, beta + np.eye(2)[index] * step)[0]
                - _partial(predictors, times, events, beta - np.eye(2)[index] * step)[0]
            )
            / (2 * step)
            for index in range(2)
        ]
    )
    np.testing.assert_allclose(gradient, numeric, atol=1e-4)
    # The second derivative of a log partial likelihood is negative definite at any point.
    assert np.all(np.linalg.eigvalsh(hessian) < 0)


def test_the_model_finds_the_hazard_it_was_given_and_says_how_sure_it_is() -> None:
    """A hundred cohorts: the estimate centres on the truth and the intervals cover it."""
    generator = np.random.default_rng(7)
    fitted = []
    covering = 0
    for _ in range(100):
        predictors = generator.normal(size=(200, 1))
        base = generator.exponential(1.0, 200) / np.exp(predictors[:, 0] * 0.8)
        censoring = generator.exponential(3.0, 200)
        times = np.minimum(base, censoring)
        events = (base <= censoring).astype(np.int64)
        fit = cox(predictors, times, events)
        fitted.append(fit.coefficients[0])
        reach = 1.96 * fit.standard_errors[0]
        covering += abs(fit.coefficients[0] - 0.8) <= reach
    estimates = np.array(fitted)

    assert float(estimates.mean()) == pytest.approx(0.8, abs=0.05)
    # A 95 per cent interval should cover the truth about 95 times in a hundred.
    assert 88 <= covering <= 100


def test_a_predictor_that_does_nothing_is_called_significant_about_one_time_in_twenty() -> None:
    generator = np.random.default_rng(11)
    small = 0
    for _ in range(100):
        predictors = generator.normal(size=(100, 1))
        base = generator.exponential(1.0, 100)
        censoring = generator.exponential(3.0, 100)
        times = np.minimum(base, censoring)
        events = (base <= censoring).astype(np.int64)
        small += bool(cox(predictors, times, events).p_values[0] < 0.05)

    assert small <= 12


def test_a_predictor_that_separates_the_outcome_is_marked_rather_than_believed() -> None:
    """Everyone with the mark fails first: the likelihood rises for ever and never turns."""
    times = np.array([1.0, 2.0, 3.0, 4.0, 10.0, 11.0, 12.0, 13.0])
    events = np.ones(8, dtype=np.int64)
    predictors = np.array([[1.0], [1.0], [1.0], [1.0], [0.0], [0.0], [0.0], [0.0]])

    fit = cox(predictors, times, events)

    assert fit.separated
    assert not fit.converged
    assert abs(fit.coefficients[0]) >= SEPARATION_LIMIT


@pytest.mark.parametrize(
    ("times", "events", "message"),
    [
        ([1.0, 2.0], [1], "every time needs"),
        ([], [], "at least one observation"),
        ([-1.0], [1], "cannot be negative"),
        ([1.0, 2.0], [1, 2], "1 for an event and 0"),
    ],
)
def test_a_curve_refuses_what_it_cannot_estimate(
    times: list[float], events: list[int], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        kaplan_meier(np.array(times, dtype=float), np.array(events, dtype=np.int64))


def test_comparing_one_group_with_itself_is_refused() -> None:
    with pytest.raises(ValueError, match="at least two groups"):
        log_rank(np.array([1.0, 2.0]), np.array([1, 1], dtype=np.int64), ["A", "A"])


def test_a_model_with_no_event_at_all_is_refused() -> None:
    with pytest.raises(ValueError, match="at least one event"):
        cox(np.array([[1.0], [0.0]]), np.array([1.0, 2.0]), np.array([0, 0], dtype=np.int64))


def test_the_screen_is_the_log_rank_for_every_feature_at_once() -> None:
    """One pass down the sorted times, and the answer is the test run one feature at a time."""
    from nexus.engines.survival.analysis import score_screen

    generator = np.random.default_rng(5)
    base = generator.exponential(5, 120)
    censoring = generator.exponential(8, 120)
    times = np.minimum(base, censoring)
    events = (base <= censoring).astype(np.int64)
    values = generator.normal(size=(7, 120))

    statistic, p_value, score = score_screen(values, times, events)
    separately = [score_test(values[index][:, None], times, events) for index in range(7)]

    np.testing.assert_allclose(statistic, [item[0] for item in separately])
    np.testing.assert_allclose(p_value, [item[1] for item in separately])
    assert len(score) == 7

    # A column of ones and zeros gives back the log-rank itself, with tied times and without.
    marked = (values[0] > 0).astype(float)
    for stamped in (times, np.round(times)):
        screened, _, _ = score_screen(marked[None, :], stamped, events)
        compared = log_rank(stamped, events, np.where(marked > 0, "y", "n"))
        assert float(screened[0]) == pytest.approx(compared.statistic, rel=1e-10)


def test_the_screen_finds_the_feature_the_times_were_built_from() -> None:
    """One feature drives the hazard and forty-nine do nothing."""
    from scipy import stats as scipy_stats

    from nexus.engines.survival.analysis import score_screen

    generator = np.random.default_rng(13)
    values = generator.normal(size=(50, 150))
    base = generator.exponential(1.0, 150) / np.exp(values[0] * 0.9)
    censoring = generator.exponential(3.0, 150)
    times = np.minimum(base, censoring)
    events = (base <= censoring).astype(np.int64)

    statistic, p_value, score = score_screen(values, times, events)
    adjusted = scipy_stats.false_discovery_control(p_value)

    assert int(np.argmax(statistic)) == 0
    assert adjusted[0] < 0.01
    # A larger value means a shorter time here, which the sign of the score says.
    assert score[0] > 0
    # One false hit is within what a 5% FDR allows.
    assert int((adjusted[1:] < 0.05).sum()) <= 1
    assert adjusted[0] < float(np.min(adjusted[1:]))


# From lifelines 0.30 on the same data, run separately. It caught a real bug: the diagonal was
# taken too early.
LIFELINES = {
    "beta": (0.747841, -0.743948),
    "standard_errors": (0.103677, 0.166989),
    "rank": (1.6048624925042232, 1.674012472363177),
    "identity": (4.377656782010121, 0.9090919835995687),
    "log": (0.8017201813053907, 1.030288138018851),
}


def _two_covariates() -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.int64]]:
    generator = np.random.default_rng(7)
    count = 250
    first = generator.normal(size=count)
    second = generator.binomial(1, 0.5, count).astype(float)
    base = generator.exponential(1.0, count) / np.exp(0.8 * first - 0.5 * second)
    censoring = generator.exponential(2.5, count)
    times = np.minimum(base, censoring)
    return (
        np.column_stack([first, second]),
        times,
        (base <= censoring).astype(np.int64),
    )


def test_the_fit_and_its_assumption_match_an_independent_implementation() -> None:
    """The one check this code cannot do for itself: another library, same numbers."""
    predictors, times, events = _two_covariates()
    fit = cox(predictors, times, events)

    np.testing.assert_allclose(fit.coefficients, LIFELINES["beta"], atol=1e-5)
    np.testing.assert_allclose(fit.standard_errors, LIFELINES["standard_errors"], atol=1e-5)
    for transform in ("rank", "identity", "log"):
        tested = proportional_hazards(
            predictors, times, events, fit, ["first", "second"], transform=transform
        )
        np.testing.assert_allclose(tested.statistic, LIFELINES[transform], rtol=1e-4)


def test_the_residuals_are_what_the_fit_could_not_anticipate() -> None:
    """At the fitted coefficients the gradient is zero, and that gradient is their sum."""
    predictors, times, events = _two_covariates()
    fit = cox(predictors, times, events)
    residuals, at = _event_residuals(predictors, times, events, fit.coefficients)

    assert len(at) == int(events.sum())
    np.testing.assert_allclose(residuals.sum(axis=0), [0.0, 0.0], atol=1e-6)
    assert sorted(at) == list(at), "residuals come out in time order"


def test_one_term_makes_the_global_test_the_same_test() -> None:
    predictors, times, events = _two_covariates()
    single = predictors[:, :1]
    fit = cox(single, times, events)
    tested = proportional_hazards(single, times, events, fit, ["first"])

    assert tested.degrees == 1
    assert tested.global_statistic == pytest.approx(float(tested.statistic[0]))
    assert tested.global_p_value == pytest.approx(float(tested.p_value[0]))


def _piecewise(
    seed: int, *, early: float = 5.0, late: float = 1.0, count: int = 300
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.int64]]:
    """A hazard ratio that holds for six months and then becomes another one."""
    generator = np.random.default_rng(seed)
    group = (np.arange(count) % 2 == 0).astype(float)
    cut, baseline = 6.0, 1 / 12.0
    before = baseline * np.where(group > 0, early, 1.0)
    after = baseline * np.where(group > 0, late, 1.0)
    drawn = generator.exponential(1.0, count)
    base = np.where(drawn < before * cut, drawn / before, cut + (drawn - before * cut) / after)
    censoring = generator.exponential(40.0, count)
    times = np.minimum(base, censoring)
    return group[:, None], times, (base <= censoring).astype(np.int64)


def test_an_effect_that_holds_still_is_rarely_called_moving() -> None:
    """The null: a genuinely proportional hazard, tested forty times."""
    called = 0
    for seed in range(40):
        generator = np.random.default_rng(seed)
        values = generator.normal(size=300)
        base = generator.exponential(1.0, 300) / np.exp(0.9 * values)
        censoring = generator.exponential(3.0, 300)
        times = np.minimum(base, censoring)
        events = (base <= censoring).astype(np.int64)
        fit = cox(values[:, None], times, events)
        called += int(proportional_hazards(values[:, None], times, events, fit).p_value[0] < 0.05)
    assert called <= 5, "a 5% test should not reject a true assumption much more than twice"


def test_an_effect_that_reverses_is_caught_every_time() -> None:
    """Five times the hazard for six months, then a quarter of it: the curves cross."""
    for seed in range(10):
        predictors, times, events = _piecewise(seed, late=0.25)
        fit = cox(predictors, times, events)
        tested = proportional_hazards(predictors, times, events, fit, ["group"])
        assert tested.p_value[0] < 0.05, seed
        # The group starts worse and ends better, so the ratio falls as time passes.
        assert tested.correlation[0] < 0
        assert fit.coefficients[0] > 0, "and the single ratio still calls the group worse"


def test_an_effect_that_merely_fades_is_caught_most_of_the_time() -> None:
    """Power is not certainty, and the measured rate is what the limitation rests on."""
    caught = sum(
        proportional_hazards(*_piecewise(seed), cox(*_piecewise(seed))).p_value[0] < 0.05
        for seed in range(20)
    )
    assert caught >= 14, caught
    assert caught <= 20


def test_a_test_with_nothing_to_go_on_answers_that_rather_than_failing() -> None:
    times = np.array([1.0, 2.0, 3.0, 4.0])
    events = np.array([1, 0, 0, 0], dtype=np.int64)
    values = np.array([[0.0], [1.0], [0.0], [1.0]])
    tested = proportional_hazards(values, times, events, cox(values, times, events), ["x"])

    assert tested.events == 1
    assert np.isnan(tested.statistic[0])
    # Nothing to test leaves no global statistic, rather than a nan nobody can store (decision 286).
    assert tested.global_p_value is None


MATRIX = "expression_matrix.csv"
METADATA = "sample_metadata.csv"
PROVENANCE = {
    "run_id": "11111111-1111-4111-8111-111111111111",
    "dataset": {"version": 1, "files": []},
    "code": {"version": "0.1.0", "git_commit": None, "uncommitted_changes": False},
    "environment": {"python": "3.12.0", "platform": "linux", "packages": {}},
    "config": {},
}


def run(data: SyntheticDataset, directory: Path, **changes: object) -> SurvivalResult:
    data.write(directory)
    inputs = EngineInputs(
        data.manifest, {MATRIX: directory / MATRIX, METADATA: directory / METADATA}
    )
    settings: dict[str, object] = {"time_column": "time_to_event", "event_column": "event"}
    result = SurvivalEngine().run(SurvivalConfig.model_validate(settings | changes), inputs).result
    assert isinstance(result, SurvivalResult)
    return result


def cohort(**changes: object) -> SyntheticDataset:
    settings: dict[str, object] = {
        "subjects": 200,
        "features": 400,
        "survival_hazard": 0.8,
        "survival_feature_amplitude": 1.5,
    }
    return generate(SyntheticConfig.model_validate(settings | changes))


def test_a_curve_with_more_changes_than_a_result_holds_is_thinned_not_cut(
    tmp_path: Path,
) -> None:
    """It used to keep the first 400 changes, so a long study's curve simply ended part way.

    Measured here and at 2,000 subjects (1,361 changes): the thinned curve sits within 0.004 of
    the estimate at every time the estimate really changes.
    """
    data = cohort(subjects=900, features=20)
    data.write(tmp_path)
    inputs = EngineInputs(data.manifest, {MATRIX: tmp_path / MATRIX, METADATA: tmp_path / METADATA})
    output = SurvivalEngine().run(
        SurvivalConfig.model_validate(
            {"time_column": "time_to_event", "event_column": "event", "screen_features": False}
        ),
        inputs,
    )
    result = output.result
    assert isinstance(result, SurvivalResult)
    curve = result.overall
    assert len(curve.steps) == 400 < curve.step_count
    assert any("Thinned to 400 steps" in item for item in result.warnings)

    rows = [line.split(",") for line in output.tables["curves"].decode().splitlines()[1:]]
    assert len(rows) == curve.step_count, "curves.csv holds every change"
    times = np.array([float(row[1]) for row in rows])
    survival = np.array([float(row[2]) for row in rows])
    kept_times = np.array([step.time for step in curve.steps])
    kept_survival = np.array([step.survival for step in curve.steps])
    # What a step-after line draws at each real change time, against the estimate there.
    drawn = kept_survival[np.searchsorted(kept_times, times, side="right") - 1]
    assert np.abs(drawn - survival).max() < 0.01
    # The last change is kept, which is what stops the curve ending early.
    assert kept_times[-1] == pytest.approx(times[-1])


def test_the_engine_finds_the_feature_the_clock_was_built_from(tmp_path: Path) -> None:
    """One feature traces the hidden risk; 399 do not, and the screen tells them apart."""
    data = cohort()
    result = run(data, tmp_path)
    driver = next(iter(data.true_hazards))

    assert result.tested_features == 400
    assert result.features[0].name == driver
    assert result.features[0].q_value is not None
    assert result.features[0].q_value < 0.001
    assert result.features[0].direction == "shorter"
    passing = [item.name for item in result.features if (item.q_value or 1) < 0.05]
    assert passing == [driver], "nothing else should survive the correction"
    # The engine reports past the last feature that passes, so the edge of the finding shows.
    assert len(result.features) > len(passing)


def test_the_measured_hazard_is_pulled_towards_no_effect(tmp_path: Path) -> None:
    """Regression dilution: the feature is a noisy copy of the risk, so its ratio shrinks."""
    data = cohort()
    result = run(data, tmp_path)
    planted = next(iter(data.true_hazards.values()))
    measured = float(np.log(result.features[0].hazard_ratio or 1.0))

    assert 0 < measured < planted
    assert measured > 0.4 * planted, "diluted, but not to nothing"


def test_a_grouping_that_does_nothing_is_reported_as_doing_nothing(tmp_path: Path) -> None:
    data = cohort()
    result = run(data, tmp_path, group_column="condition")

    assert result.comparison is not None
    assert result.comparison.degrees == 1
    assert result.comparison.p_value > 0.05
    assert sorted(result.comparison.observed) == ["case", "control"]
    assert sum(result.comparison.observed.values()) == result.event_count
    assert sum(result.comparison.expected.values()) == pytest.approx(result.event_count)
    assert [curve.name for curve in result.curves] == ["case", "control"]
    assert sum(curve.samples for curve in result.curves) == result.sample_count


def test_a_grouping_the_clock_was_built_on_is_found(tmp_path: Path) -> None:
    """The same comparison when the condition really does shorten the time."""
    data = cohort(survival_condition_hazard=0.8)
    result = run(data, tmp_path, group_column="condition")

    assert result.comparison is not None
    assert result.comparison.p_value < 0.01
    cases, controls = result.curves
    assert cases.name == "case"
    assert result.comparison.observed["case"] > result.comparison.expected["case"]
    assert cases.median_survival is not None
    assert controls.median_survival is not None
    assert cases.median_survival < controls.median_survival


def test_the_curves_account_for_every_sample_and_every_event(tmp_path: Path) -> None:
    data = cohort()
    result = run(data, tmp_path)
    curve = result.overall

    assert curve.samples == result.sample_count == len(data.metadata)
    assert curve.events == result.event_count == int(data.metadata["event"].sum())
    assert result.censored_count == result.sample_count - result.event_count
    assert len(curve.censored) == result.censored_count
    # The estimate only ever falls, and its interval holds it.
    survival = [step.survival for step in curve.steps]
    assert survival == sorted(survival, reverse=True)
    for step in curve.steps:
        assert step.lower <= step.survival <= step.upper
        assert step.lower >= 0.0
        assert step.upper <= 1.0
    assert curve.median_survival is not None
    reached = next(step for step in curve.steps if step.survival <= 0.5)
    assert curve.median_survival == reached.time


def test_an_event_column_it_cannot_read_is_refused_rather_than_guessed(tmp_path: Path) -> None:
    data = cohort()
    data.metadata["outcome"] = np.where(data.metadata["event"] == 1, "progressed", "stable")
    with pytest.raises(InvalidInputError, match="cannot read"):
        run(data, tmp_path, event_column="outcome")

    # Naming the value that means the event makes the same column readable.
    result = run(data, tmp_path, event_column="outcome", event_value="progressed")
    assert result.event_count == int(data.metadata["event"].sum())


def test_a_handful_of_events_is_refused(tmp_path: Path) -> None:
    """A hazard from five events is noise with an interval around it."""
    data = cohort()
    data.metadata["event"] = np.where(np.arange(len(data.metadata)) < 5, 1, 0)
    with pytest.raises(InvalidInputError, match="at least"):
        run(data, tmp_path)
    # The same data runs where the caller lowers the bar deliberately.
    assert run(data, tmp_path, minimum_events=3, screen_features=False).event_count == 5


def test_a_missing_or_negative_time_is_refused(tmp_path: Path) -> None:
    data = cohort()
    data.metadata.loc[data.metadata.index[0], "time_to_event"] = None
    with pytest.raises(InvalidInputError, match="no number"):
        run(data, tmp_path)
    data.metadata.loc[data.metadata.index[0], "time_to_event"] = -1.0
    with pytest.raises(InvalidInputError, match="negative"):
        run(data, tmp_path)


def test_a_covariate_that_is_not_there_is_told_what_is(tmp_path: Path) -> None:
    """A misspelled column used to get the name back and nothing else."""
    with pytest.raises(InvalidInputError) as raised:
        run(cohort(), tmp_path, numeric_covariates=["batchh"])
    message = raised.value.message
    assert "no column 'batchh'" in message
    assert "Did you mean 'batch'?" in message
    assert "It has: " in message


def test_the_outcome_cannot_also_be_a_covariate() -> None:
    with pytest.raises(ValidationError, match="the outcome"):
        SurvivalConfig(time_column="t", event_column="e", numeric_covariates=["t"])
    with pytest.raises(ValidationError, match="not both"):
        SurvivalConfig(
            time_column="t",
            event_column="e",
            numeric_covariates=["age"],
            categorical_covariates=["age"],
        )
    with pytest.raises(ValidationError, match="at least two"):
        SurvivalConfig(time_column="t", event_column="e", group_column="g", groups=["only"])


def test_covariates_are_fitted_together_and_named_by_their_level(tmp_path: Path) -> None:
    data = cohort()
    result = run(
        data,
        tmp_path,
        screen_features=False,
        categorical_covariates=["batch"],
        numeric_covariates=["time_proxy"] if "time_proxy" in data.metadata else [],
    )
    assert [effect.name for effect in result.covariate_effects] == ["batch=B2"]
    assert result.adjusted_for == ["batch"]
    assert result.tested_features == 0
    assert result.features == []
    effect = result.covariate_effects[0]
    assert effect.lower is not None
    assert effect.upper is not None
    assert effect.lower < (effect.hazard_ratio or 0) < effect.upper


def test_the_report_states_the_scale_the_hazards_are_per(tmp_path: Path) -> None:
    data = cohort()
    result = run(data, tmp_path, time_unit="months", group_column="condition")
    report = SurvivalEngine().render_report(result.model_dump(), data.manifest, PROVENANCE)

    assert "# Survival report" in report
    assert "log2(counts per million + 1), so a hazard ratio for a feature is per doubling" in report
    assert "months" in report
    assert "## The comparison" in report
    assert "not a probability" in report
    assert next(iter(data.true_hazards)) in report


def test_the_figures_draw_the_curves_and_the_ratios(tmp_path: Path) -> None:
    data = cohort()
    result = run(data, tmp_path, time_unit="months", group_column="condition")
    figures = figures_for("survival_analysis", result.model_dump(mode="json"))

    assert [figure.key for figure in figures] == [
        "survival_curves",
        "hazard_ratios",
        "hazard_over_time",
    ]
    curves = figures[0].spec
    drawn = curves["data"]["values"]
    assert {row["Group"] for row in drawn} == {"case", "control"}
    # Every curve starts whole and runs to its last observation, not its last event.
    assert [row for row in drawn if row["Time (months)"] == 0.0 and row["Event-free"] == 1.0]
    for name in ("case", "control"):
        within = [row for row in drawn if row["Group"] == name]
        last_step = max(
            step.time for curve in result.curves if curve.name == name for step in curve.steps
        )
        assert max(row["Time (months)"] for row in within) >= last_step
    assert curves["encoding"]["y"]["scale"]["domain"] == [0, 1]
    assert figures[1].spec["encoding"]["x"]["scale"]["type"] == "log"


def test_the_report_and_figure_show_an_effect_that_did_not_hold_still(tmp_path: Path) -> None:
    """A grouping whose hazard reverses halfway: the check must say so, not pass it over."""
    data = cohort(subjects=300, features=50)
    case = (data.metadata["condition"] == "case").to_numpy()
    cut, baseline = 6.0, 1 / 12.0
    before = baseline * np.where(case, 5.0, 1.0)
    after = baseline * np.where(case, 0.25, 1.0)
    generator = np.random.default_rng(2)
    drawn = generator.exponential(1.0, len(case))
    base = np.where(drawn < before * cut, drawn / before, cut + (drawn - before * cut) / after)
    censoring = generator.exponential(40.0, len(case))
    data.metadata["time_to_event"] = np.minimum(base, censoring).round(3)
    data.metadata["event"] = (base <= censoring).astype(int)

    result = run(
        data,
        tmp_path,
        group_column="condition",
        screen_features=False,
        time_unit="months",
    )
    check = result.assumption
    assert check is not None
    assert check.transform == "rank"
    assert check.events == result.event_count
    assert [term.name for term in check.terms] == ["condition=control"]
    assert check.terms[0].p_value is not None
    assert check.terms[0].p_value < 0.05
    assert check.global_p_value is not None
    assert check.global_p_value < 0.05
    assert any("did not hold still" in warning for warning in result.warnings)

    report = SurvivalEngine().render_report(result.model_dump(), data.manifest, PROVENANCE)
    assert "## Did the effects hold still?" in report
    assert "The ratio moved over the follow-up" in report

    figures = {
        figure.key: figure
        for figure in figures_for("survival_analysis", result.model_dump(mode="json"))
    }
    drawn_figure = figures["hazard_over_time"]
    rows = drawn_figure.spec["data"]["values"]
    assert {row["Held still"] for row in rows if "Held still" in row} == {"no, the ratio moved"}
    # The trend line is fitted in the time the test used, so it is monotone in real time
    # rather than straight: a straight line here would show a slope nobody measured.
    line = [
        row["Fit"]
        for row in sorted(
            (row for row in rows if "Fit" in row), key=lambda row: row["Time (months)"]
        )
    ]
    assert line == sorted(line), "the fitted trend rises with time, as the correlation says"


def test_the_assumption_check_can_be_turned_off(tmp_path: Path) -> None:
    data = cohort()
    result = run(data, tmp_path, test_assumption=False, group_column="condition")

    assert result.assumption is None
    assert all(effect.assumption_p_value is None for effect in result.features)
    assert figures_for("survival_analysis", result.model_dump(mode="json"))[-1].key != (
        "hazard_over_time"
    )


def test_cutting_the_follow_up_keeps_every_event_and_every_day() -> None:
    """A split that invented or lost time would quietly change every answer after it."""
    _, times, events = _piecewise(0)
    person, start, end, failed, period = split_follow_up(times, events, [6.0])

    assert int(failed.sum()) == int(events.sum()), "every event survives the cut, once"
    assert float((end - start).sum()) == pytest.approx(float(times.sum()))
    assert (end <= times[person] + 1e-12).all()
    assert (start < end).all(), "no row of zero length"
    # A person followed past the break has two rows; one who did not has one.
    for index in range(len(times)):
        rows = int((person == index).sum())
        assert rows == (2 if times[index] > 6.0 else 1)
    assert set(period.tolist()) == {0, 1}


def test_a_split_with_no_break_is_the_ordinary_fit() -> None:
    """The entry times are the only new machinery, so this is what proves they are right."""
    predictors, times, events = _piecewise(1)
    person, start, end, failed, _ = split_follow_up(times, events, [])
    plain = cox(predictors, times, events)
    split = cox(predictors[person], end, failed, entry=start)

    np.testing.assert_allclose(split.coefficients, plain.coefficients, atol=1e-9)
    np.testing.assert_allclose(split.standard_errors, plain.standard_errors, atol=1e-9)


def test_each_period_recovers_its_own_planted_ratio() -> None:
    """Five times the hazard early and a quarter of it late, against one ratio of about three."""
    for seed in range(5):
        predictors, times, events = _piecewise(seed, late=0.25)
        single = float(np.exp(cox(predictors, times, events).coefficients[0]))
        split = period_hazards(predictors[:, 0], times, events, [6.0])

        early, late = split.hazard_ratios
        assert early > 3.0, (seed, early)
        assert late < 1.0, (seed, late)
        assert split.difference_p_value < 0.01
        # The single ratio sits between them and describes neither.
        assert late < single < early
        assert int(split.events.sum()) == int(events.sum())
        assert split.starts == (0.0, 6.0)
        assert split.ends[1] == pytest.approx(float(times.max()))


def test_periods_that_agree_are_reported_as_agreeing() -> None:
    """The control: a genuinely constant effect, cut in two, stays the same on both sides."""
    generator = np.random.default_rng(11)
    count = 400
    group = (np.arange(count) % 2 == 0).astype(float)
    base = generator.exponential(12.0, count) / np.exp(0.8 * group)
    censoring = generator.exponential(40.0, count)
    times = np.minimum(base, censoring)
    events = (base <= censoring).astype(np.int64)
    split = period_hazards(group, times, events, [6.0])

    assert split.difference_p_value > 0.05
    for ratio in split.hazard_ratios:
        assert 1.4 < ratio < 3.6, "both periods sit around the planted 2.23"


def test_the_engine_reports_a_ratio_per_period(tmp_path: Path) -> None:
    data = cohort(subjects=300, features=50)
    case = (data.metadata["condition"] == "case").to_numpy()
    cut, baseline = 6.0, 1 / 12.0
    before = baseline * np.where(case, 5.0, 1.0)
    after = baseline * np.where(case, 0.25, 1.0)
    generator = np.random.default_rng(2)
    drawn = generator.exponential(1.0, len(case))
    base = np.where(drawn < before * cut, drawn / before, cut + (drawn - before * cut) / after)
    censoring = generator.exponential(40.0, len(case))
    data.metadata["time_to_event"] = np.minimum(base, censoring).round(3)
    data.metadata["event"] = (base <= censoring).astype(int)

    result = run(
        data,
        tmp_path,
        group_column="condition",
        screen_features=False,
        time_unit="months",
        period_breaks=[6.0],
    )
    split = result.period_hazards
    assert split is not None
    assert split.breaks == [6.0]
    assert [period.start for period in split.periods] == [0.0, 6.0]
    assert sum(period.events for period in split.periods) == result.event_count
    assert split.difference_p_value < 0.01
    # The grouping is 'control', so the planted effect is the other way round here.
    assert split.periods[0].hazard_ratio < 1 < split.periods[1].hazard_ratio

    report = SurvivalEngine().render_report(result.model_dump(), data.manifest, PROVENANCE)
    assert "## The ratio in each stretch of the follow-up" in report
    assert "describes no part of the follow-up on its own" in report
    assert "would make the p-value above optimistic" in report

    forest = next(
        figure
        for figure in figures_for("survival_analysis", result.model_dump(mode="json"))
        if figure.key == "hazard_ratios"
    )
    kinds = {row["Kind"] for row in forest.spec["data"]["values"]}
    assert "one stretch of the follow-up" in kinds


def test_a_break_that_leaves_a_period_empty_is_refused(tmp_path: Path) -> None:
    data = cohort()
    with pytest.raises(InvalidInputError, match="longest"):
        run(data, tmp_path, group_column="condition", period_breaks=[10_000.0])
    with pytest.raises(ValidationError, match="name the column"):
        SurvivalConfig(time_column="t", event_column="e", period_breaks=[6.0])
    with pytest.raises(ValidationError, match="after the start"):
        SurvivalConfig(time_column="t", event_column="e", group_column="g", period_breaks=[0.0])


# lifelines again, on exactly the data _repeated_samples() builds: an ordinary fit and the
# same fit with cluster_col="subject".
LIFELINES_ROBUST = {
    "beta": 0.946329333667159,
    "standard_error": 0.0905261359505919,
    "by_person": 0.08091497212302949,
}


def _repeated_samples() -> tuple[
    NDArray[np.float64], NDArray[np.float64], NDArray[np.int64], list[str]
]:
    """Two samples from each of 120 people, who differ in a way the model cannot see."""
    generator = np.random.default_rng(21)
    people, each = 120, 2
    subject = np.repeat(np.arange(people), each)
    frailty = generator.normal(0, 0.7, people)[subject]
    values = generator.normal(size=people * each) + frailty
    base = generator.exponential(1.0, people * each) / np.exp(0.7 * values + frailty)
    censoring = generator.exponential(3.0, people * each)
    return (
        values[:, None],
        np.minimum(base, censoring),
        (base <= censoring).astype(np.int64),
        [str(item) for item in subject],
    )


def test_a_score_residual_is_one_persons_whole_contribution() -> None:
    """They add up to the gradient, which is zero where the fit stopped."""
    predictors, times, events, _ = _repeated_samples()
    fit = cox(predictors, times, events)
    residuals = score_residuals(predictors, times, events, fit.coefficients)

    assert residuals.shape == predictors.shape
    np.testing.assert_allclose(residuals.sum(axis=0), [0.0], atol=1e-6)


def test_counting_each_person_once_matches_an_independent_implementation() -> None:
    predictors, times, events, subjects = _repeated_samples()
    fit = cox(predictors, times, events)
    by_person = np.sqrt(np.diag(robust_covariance(predictors, times, events, fit, subjects)))

    assert float(fit.coefficients[0]) == pytest.approx(LIFELINES_ROBUST["beta"], abs=1e-4)
    assert float(fit.standard_errors[0]) == pytest.approx(
        LIFELINES_ROBUST["standard_error"], abs=1e-4
    )
    assert float(by_person[0]) == pytest.approx(LIFELINES_ROBUST["by_person"], abs=1e-4)


def test_the_interval_widens_only_when_samples_really_repeat() -> None:
    """One sample each and the correction should change almost nothing."""
    for each, expected in ((1, 1.1), (4, None)):
        data = generate(
            SyntheticConfig(
                subjects=100,
                samples_per_subject=each,
                features=20,
                survival_hazard=0.8,
                survival_feature_amplitude=1.5,
            )
        )
        times = data.metadata["time_to_event"].to_numpy(dtype=float)
        events = data.metadata["event"].to_numpy(dtype=np.int64)
        values = np.log2(data.counts.to_numpy(dtype=float) + 1)
        driver = list(data.counts.columns).index(next(iter(data.true_hazards)))
        column = values[:, [driver]]
        fit = cox(column, times, events)
        subjects = [str(item) for item in data.metadata["subject_id"]]
        widened = float(
            np.sqrt(robust_covariance(column, times, events, fit, subjects)[0, 0])
        ) / float(fit.standard_errors[0])
        if expected is not None:
            assert widened < expected, "nothing repeats, so nothing to correct"
        else:
            assert widened > 1.25, "four samples a person is not four people"


def test_the_honest_interval_is_the_one_that_covers() -> None:
    """The error should match the spread between cohorts. The ordinary one doesn't."""
    estimates, ordinary, by_person = [], [], []
    for seed in range(12):
        data = generate(
            SyntheticConfig(
                cohort_seed=seed,
                subjects=100,
                samples_per_subject=4,
                features=20,
                survival_hazard=0.8,
                survival_feature_amplitude=1.5,
            )
        )
        times = data.metadata["time_to_event"].to_numpy(dtype=float)
        events = data.metadata["event"].to_numpy(dtype=np.int64)
        values = np.log2(data.counts.to_numpy(dtype=float) + 1)
        driver = list(data.counts.columns).index(next(iter(data.true_hazards)))
        column = values[:, [driver]]
        fit = cox(column, times, events)
        subjects = [str(item) for item in data.metadata["subject_id"]]
        estimates.append(float(fit.coefficients[0]))
        ordinary.append(float(fit.standard_errors[0]))
        by_person.append(
            float(np.sqrt(robust_covariance(column, times, events, fit, subjects)[0, 0]))
        )

    spread = float(np.std(estimates, ddof=1))
    assert float(np.mean(ordinary)) < 0.75 * spread, "the ordinary error understates it"
    assert float(np.mean(by_person)) > float(np.mean(ordinary))
    assert abs(float(np.mean(by_person)) - spread) < abs(float(np.mean(ordinary)) - spread)


def test_the_engine_counts_people_rather_than_samples(tmp_path: Path) -> None:
    data = generate(
        SyntheticConfig(
            subjects=100,
            samples_per_subject=3,
            features=60,
            survival_hazard=0.8,
            survival_feature_amplitude=1.5,
        )
    )
    result = run(data, tmp_path, categorical_covariates=["batch"])

    assert result.sample_count == 300
    assert result.subject_count == 100
    assert result.analysis_unit == "subjects with repeated samples"
    assert any("come from 100 people" in warning for warning in result.warnings)
    # The outcome belongs to the person, so their samples share it.
    assert data.metadata.groupby("subject_id")["event"].nunique().max() == 1

    report = SurvivalEngine().render_report(result.model_dump(), data.manifest, PROVENANCE)
    assert "robust variance grouped by person" in report


def test_a_cohort_of_separate_people_is_left_alone(tmp_path: Path) -> None:
    data = cohort()
    result = run(data, tmp_path, screen_features=False, categorical_covariates=["batch"])

    assert result.analysis_unit == "samples"
    assert result.subject_count == result.sample_count
    assert not any("people" in warning for warning in result.warnings)


def _competing(seed: int = 3, count: int = 600) -> tuple[NDArray[np.float64], list[str]]:
    """Relapse at a rate of 0.08 and death from something else at 0.12, racing each other."""
    generator = np.random.default_rng(seed)
    relapse = generator.exponential(1 / 0.08, count)
    other = generator.exponential(1 / 0.12, count)
    censoring = generator.exponential(30.0, count)
    times = np.minimum(np.minimum(relapse, other), censoring)
    happened = np.where(
        times == relapse, "relapse", np.where(times == other, "other death", "nothing yet")
    )
    return times, [str(item) for item in happened]


def test_the_incidences_and_the_event_free_share_add_to_one() -> None:
    """The property that makes these numbers comparable, which 1 - Kaplan-Meier lacks."""
    times, happened = _competing()
    estimate = cumulative_incidence(times, happened, censored="nothing yet")

    assert estimate.causes == ("other death", "relapse")
    assert int(estimate.counts.sum()) == sum(1 for item in happened if item != "nothing yet")
    for column in range(len(estimate.times)):
        total = float(estimate.incidence[:, column].sum() + estimate.event_free[column])
        assert total == pytest.approx(1.0, abs=1e-9)
    # Each incidence only ever rises.
    for row in range(len(estimate.causes)):
        assert list(estimate.incidence[row]) == sorted(estimate.incidence[row])


def test_the_incidence_lands_on_the_share_the_rates_imply() -> None:
    """With rates of 0.08 and 0.12, relapse comes first for 0.08/0.20 of people."""
    times, happened = _competing()
    estimate = cumulative_incidence(times, happened, censored="nothing yet")
    reached = float(estimate.incidence[estimate.causes.index("relapse"), -1])

    assert reached == pytest.approx(0.08 / 0.20, abs=0.05)


def test_reading_a_competing_death_as_censoring_overstates_the_event() -> None:
    """The fault this estimate exists to avoid, measured rather than asserted."""
    times, happened = _competing()
    estimate = cumulative_incidence(times, happened, censored="nothing yet")
    events = np.asarray([int(item == "relapse") for item in happened], dtype=np.int64)
    naive = kaplan_meier(times, events)

    for moment in (5.0, 10.0, 20.0):
        overstated = (1 - naive.at(moment)) / estimate.at(moment, "relapse")
        assert overstated > 1.2, moment
    # By the end the survival curve has run to the floor and claims everybody relapsed.
    assert 1 - naive.at(float(times.max())) > 0.9
    assert float(estimate.incidence[estimate.causes.index("relapse"), -1]) < 0.45


def test_with_one_kind_of_event_the_incidence_is_one_minus_the_curve() -> None:
    """Nothing competing, and the two estimates must agree exactly."""
    times, happened = _competing()
    only = ["relapse" if item == "relapse" else "nothing yet" for item in happened]
    estimate = cumulative_incidence(times, only, censored="nothing yet")
    events = np.asarray([int(item == "relapse") for item in only], dtype=np.int64)
    curve = kaplan_meier(times, events)

    np.testing.assert_allclose(estimate.incidence[0], 1 - curve.survival, atol=1e-12)


def test_the_engine_reports_what_happened_first(tmp_path: Path) -> None:
    data = cohort(subjects=400, features=40)
    times, happened = _competing(count=len(data.metadata))
    data.metadata["time_to_event"] = times.round(3)
    data.metadata["outcome"] = happened

    result = run(
        data,
        tmp_path,
        event_column="outcome",
        event_value="relapse",
        competing_values=["other death"],
        time_unit="months",
        screen_features=False,
    )
    risks = result.competing_risks
    assert risks is not None
    assert [cause.cause for cause in risks.causes] == ["other death", "relapse"]
    relapse = next(cause for cause in risks.causes if cause.cause == "relapse")
    assert relapse.events == result.event_count
    assert relapse.overstated_by is not None
    assert relapse.overstated_by > 0.5, "the survival curve is half again too high here"
    assert sum(cause.final for cause in risks.causes) + risks.event_free == pytest.approx(1.0)
    assert any("competing event" in warning for warning in result.warnings)

    report = SurvivalEngine().render_report(result.model_dump(), data.manifest, PROVENANCE)
    assert "## What happened first" in report
    assert "is not censored" in report

    figure = next(
        item
        for item in figures_for("survival_analysis", result.model_dump(mode="json"))
        if item.key == "competing_risks"
    )
    drawn = figure.spec["data"]["values"]
    assert {row["What happened"] for row in drawn} == {"other death", "relapse"}
    # The dashed comparison must not join the legend as a cause of its own.
    dashed = figure.spec["layer"][1]
    assert dashed["encoding"]["color"] is None
    assert all("What happened" not in row for row in dashed["data"]["values"])


def test_a_competing_value_nobody_has_is_refused(tmp_path: Path) -> None:
    data = cohort()
    data.metadata["outcome"] = np.where(data.metadata["event"] == 1, "relapse", "alive")
    with pytest.raises(InvalidInputError, match="No sample has"):
        run(
            data,
            tmp_path,
            event_column="outcome",
            event_value="relapse",
            competing_values=["other death"],
        )
    with pytest.raises(ValidationError, match="name which one"):
        SurvivalConfig(time_column="t", event_column="e", competing_values=["death"])
    with pytest.raises(ValidationError, match="both"):
        SurvivalConfig(time_column="t", event_column="e", event_value="x", competing_values=["x"])


def _switching(
    seed: int, ratio: float = 3.0, count: int = 400
) -> tuple[
    NDArray[np.float64],
    NDArray[np.intp],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.int64],
]:
    """Half become exposed at some point, and their hazard is multiplied by `ratio` from then on."""
    generator = np.random.default_rng(seed)
    baseline = 1 / 24.0
    switch_at = np.where(generator.random(count) < 0.5, generator.uniform(1.0, 18.0, count), np.inf)
    drawn = generator.exponential(1.0, count)
    before = baseline * switch_at
    early = drawn < before
    reached = np.where(np.isfinite(switch_at), switch_at, 0.0)
    extra = np.where(early, 0.0, drawn - np.where(np.isfinite(before), before, 0.0))
    time = np.where(early, drawn / baseline, reached + extra / (baseline * ratio))
    censoring = generator.exponential(36.0, count)
    observed = np.minimum(time, censoring)
    events = (time <= censoring).astype(np.int64)
    subject: list[int] = []
    measured_at: list[float] = []
    value: list[float] = []
    for person in range(count):
        subject.append(person)
        measured_at.append(0.0)
        value.append(0.0)
        if switch_at[person] < observed[person]:
            subject.append(person)
            measured_at.append(float(switch_at[person]))
            value.append(1.0)
    return (
        np.asarray(value, dtype=float)[:, None],
        np.asarray(subject, dtype=np.intp),
        np.asarray(measured_at, dtype=float),
        observed,
        events,
    )


def test_each_measurement_is_at_risk_only_over_the_time_it_was_true_for() -> None:
    """Three measurements of one person become three rows that tile their follow-up."""
    subject = np.asarray([0, 0, 0, 1], dtype=np.intp)
    measured_at = np.asarray([0.0, 4.0, 9.0, 0.0], dtype=float)
    times = np.asarray([12.0, 5.0], dtype=float)
    events = np.asarray([1, 0], dtype=np.int64)

    _, start, end, failed, dropped = counting_process(subject, measured_at, times, events)

    assert list(start) == [0.0, 4.0, 9.0, 0.0]
    assert list(end) == [4.0, 9.0, 12.0, 5.0]
    # The event belongs to the last row of the person it happened to, and to no other.
    assert list(failed) == [0, 0, 1, 0]
    assert dropped == 0
    # No day of follow-up is counted twice, and none is lost.
    assert float(sum(end - start)) == float(times.sum())


def test_a_measurement_taken_after_the_follow_up_ended_cannot_be_used() -> None:
    subject = np.asarray([0, 0], dtype=np.intp)
    measured_at = np.asarray([0.0, 20.0], dtype=float)

    _, _, end, failed, dropped = counting_process(
        subject, measured_at, np.asarray([12.0]), np.asarray([1], dtype=np.int64)
    )

    assert dropped == 1
    assert list(end) == [12.0]
    assert list(failed) == [1]


def test_a_covariate_that_switches_on_is_measured_where_a_fixed_one_is_not() -> None:
    """The planted ratio is recovered, and the same data read as 'ever exposed' is not."""
    values, subject, measured_at, times, events = _switching(0)

    fit = time_varying_hazards(values, subject, measured_at, times, events, names=["exposed"])

    assert fit.people == 400
    assert fit.rows > 400
    ratio = float(fit.hazard_ratios[0])
    error = float(fit.standard_errors[0])
    assert (
        float(np.exp(fit.coefficients[0] - 1.96 * error))
        < 3.0
        < float(np.exp(fit.coefficients[0] + 1.96 * error))
    )
    assert 2.0 < ratio < 4.0

    # The same people, each held at the value they ended on for their whole follow-up. The
    # exposure then explains events that happened before it, and the effect disappears.
    ever = np.zeros(len(times))
    for row, person in enumerate(subject):
        ever[person] = max(ever[person], float(values[row, 0]))
    naive = cox(ever[:, None], times, events)
    assert float(np.exp(naive.coefficients[0])) < 1.5


def test_the_time_varying_estimate_is_honest_over_many_cohorts() -> None:
    """Twenty cohorts: the middle estimate is the planted ratio and the intervals behave."""
    found: list[float] = []
    covered = 0
    for seed in range(20):
        values, subject, measured_at, times, events = _switching(seed)
        fit = time_varying_hazards(values, subject, measured_at, times, events)
        error = float(fit.standard_errors[0])
        found.append(float(fit.hazard_ratios[0]))
        low = float(np.exp(fit.coefficients[0] - 1.96 * error))
        high = float(np.exp(fit.coefficients[0] + 1.96 * error))
        covered += int(low <= 3.0 <= high)
    assert 2.7 < float(np.median(found)) < 3.3
    # Not 20 of 20: a 95% interval that covered every time would be a wide one.
    assert covered >= 16


def test_a_model_with_nothing_measured_in_time_is_refused() -> None:
    with pytest.raises(ValueError, match="still being followed"):
        time_varying_hazards(
            np.zeros((1, 1)),
            np.asarray([0], dtype=np.intp),
            np.asarray([30.0]),
            np.asarray([12.0]),
            np.asarray([1], dtype=np.int64),
        )


def _switching_cohort(**changes: object) -> SyntheticDataset:
    settings: dict[str, object] = {
        "subjects": 300,
        "features": 120,
        "samples_per_subject": 4,
        "survival_hazard": 0.3,
        "survival_feature_amplitude": 1.5,
        "survival_switch_hazard": float(np.log(3.0)),
    }
    return generate(SyntheticConfig.model_validate(settings | changes))


def test_the_engine_finds_an_exposure_that_begins_partway_through(tmp_path: Path) -> None:
    data = _switching_cohort(cohort_seed=1)
    result = run(
        data,
        tmp_path,
        time_varying_covariates=["exposed"],
        measurement_time_column="measured_at",
        screen_features=False,
    )

    fitted = result.time_varying
    assert fitted is not None
    assert fitted.people == 300
    assert fitted.rows > 300
    effect = fitted.effects[0]
    assert effect.name == "exposed"
    assert effect.lower is not None
    assert effect.upper is not None
    assert effect.lower < np.exp(data.true_hazards["exposed"]) < effect.upper
    assert effect.p_value is not None
    assert effect.p_value < 0.01
    assert effect.direction == "shorter"
    # The assumption nobody can check is stated rather than left to the reader to notice.
    assert any("held at that value until the next measurement" in line for line in result.warnings)
    assert any("Time-varying covariates: exposed" in line for line in result.methods)


def test_the_report_says_how_the_changing_covariate_was_followed(tmp_path: Path) -> None:
    data = _switching_cohort(cohort_seed=2)
    engine = SurvivalEngine()
    data.write(tmp_path)
    inputs = EngineInputs(data.manifest, {MATRIX: tmp_path / MATRIX, METADATA: tmp_path / METADATA})
    config = SurvivalConfig(
        time_column="time_to_event",
        event_column="event",
        time_varying_covariates=["exposed"],
        measurement_time_column="measured_at",
        screen_features=False,
    )
    output = engine.run(config, inputs)
    provenance = {
        "run_id": "11111111-1111-4111-8111-111111111111",
        "dataset": {"version": 1, "files": [{"name": MATRIX, "sha256": "a" * 64}]},
        "code": {"version": "0.1.0", "git_commit": None, "uncommitted_changes": False},
        "environment": {"python": "3.12.3", "platform": "linux", "packages": {}},
        "config": {},
    }

    report = engine.render_report(output.result.model_dump(), data.manifest, provenance)

    assert "## Covariates that changed during the follow-up" in report
    assert "at risk from that moment and not before" in report
    assert "not the same question as what happens to someone who will one day reach it" in report


def test_a_changing_covariate_needs_to_say_when_it_was_measured() -> None:
    with pytest.raises(ValidationError, match="measurement_time_column"):
        SurvivalConfig(
            time_column="time_to_event",
            event_column="event",
            time_varying_covariates=["exposed"],
        )

    with pytest.raises(ValidationError, match="held fixed or allowed to change"):
        SurvivalConfig(
            time_column="time_to_event",
            event_column="event",
            time_varying_covariates=["exposed"],
            numeric_covariates=["exposed"],
            measurement_time_column="measured_at",
        )


def test_one_person_with_two_outcomes_is_refused(tmp_path: Path) -> None:
    """Repeated measurements are repeated looks at one person, not several fates."""
    data = _switching_cohort(cohort_seed=3)
    data.metadata.loc[data.metadata.index[1], "time_to_event"] = 999.0
    with pytest.raises(InvalidInputError, match="One person is followed once"):
        run(
            data,
            tmp_path,
            time_varying_covariates=["exposed"],
            measurement_time_column="measured_at",
            screen_features=False,
        )


def test_with_nothing_competing_the_subdistribution_model_is_the_ordinary_one() -> None:
    """The weights are all one when nobody is taken by anything else, so the fits must agree."""
    generator = np.random.default_rng(0)
    values = generator.normal(size=300)[:, None]
    base = generator.exponential(1 / (0.1 * np.exp(0.7 * values[:, 0])))
    censoring = generator.exponential(12.0, 300)
    times = np.minimum(base, censoring)
    events = (base <= censoring).astype(np.int64)

    plain = cox(values, times, events)
    weighted = fine_gray(values, times, events, np.zeros(300, dtype=np.int64), resamples=0)

    np.testing.assert_allclose(weighted.coefficients, plain.coefficients, atol=1e-10)
    assert weighted.resamples == 0


def _subdistribution(
    seed: int, planted: float = np.log(2.0), share: float = 0.6, count: int = 500
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.int64], NDArray[np.int64]]:
    """Fine and Gray's own construction, so the planted ratio is exact.

    P(T <= t, cause 1 | x) = 1 - (1 - share (1 - exp(-t)))**exp(planted x)
    """
    generator = np.random.default_rng(seed)
    values = generator.normal(size=count)
    risk = np.exp(planted * values)
    chance = 1 - (1 - share) ** risk
    first = (generator.random(count) < chance).astype(int)
    time = np.empty(count)
    for index in range(count):
        draw = generator.random()
        if first[index]:
            target = draw * chance[index]
            inner = 1 - (1 - target) ** (1 / risk[index])
            time[index] = -np.log(1 - inner / share)
        else:
            time[index] = generator.exponential(1.0 / np.exp(-0.5 * values[index]))
    censoring = generator.exponential(6.0, count)
    observed = np.minimum(time, censoring)
    seen = time <= censoring
    return (
        values[:, None],
        observed,
        (seen & (first == 1)).astype(np.int64),
        (seen & (first == 0)).astype(np.int64),
    )


def test_the_subdistribution_ratio_is_the_planted_one_where_the_cause_specific_is_not() -> None:
    """Two cohorts: the model finds the planted 2.0, and the ordinary fit finds less."""
    found: list[float] = []
    specific: list[float] = []
    covered = 0
    for seed in range(2):
        values, times, events, competing = _subdistribution(seed)
        fitted = fine_gray(values, times, events, competing, resamples=60, seed=seed)
        found.append(float(fitted.hazard_ratios[0]))
        covered += int(fitted.lower[0] <= np.log(2.0) <= fitted.upper[0])
        specific.append(float(np.exp(cox(values, times, events).coefficients[0])))
        assert fitted.events > 100
        assert fitted.competing > 100
        assert fitted.resamples > 50
    assert covered == 2
    assert all(1.8 < ratio < 2.5 for ratio in found)
    # The cause-specific ratio is a different quantity, not a worse estimate of this one.
    assert all(ratio < 1.9 for ratio in specific)
    assert all(specific[index] < found[index] - 0.3 for index in range(len(found))), (
        "the cause-specific ratio should sit well below the subdistribution one here"
    )


def test_an_event_cannot_be_both_the_one_of_interest_and_a_competing_one() -> None:
    with pytest.raises(ValueError, match="not both"):
        fine_gray(
            np.zeros((2, 1)),
            np.asarray([1.0, 2.0]),
            np.asarray([1, 1], dtype=np.int64),
            np.asarray([1, 0], dtype=np.int64),
            resamples=0,
        )


def test_the_engine_fits_the_risk_of_the_event_itself(tmp_path: Path) -> None:
    data = cohort(subjects=400, features=40)
    values, times, events, competing = _subdistribution(3, count=len(data.metadata))
    data.metadata["time_to_event"] = times.round(3)
    data.metadata["outcome"] = np.where(
        events == 1, "relapse", np.where(competing == 1, "other death", "alive")
    )
    data.metadata["exposure"] = values[:, 0].round(4)

    result = run(
        data,
        tmp_path,
        event_column="outcome",
        event_value="relapse",
        competing_values=["other death"],
        numeric_covariates=["exposure"],
        subdistribution=True,
        subdistribution_resamples=40,
        screen_features=False,
        test_assumption=False,
    )

    fitted = result.subdistribution
    assert fitted is not None
    assert fitted.resamples > 30
    effect = fitted.effects[0]
    assert effect.name == "exposure"
    assert effect.lower is not None
    assert effect.upper is not None
    assert effect.lower < 2.0 < effect.upper
    # The cause-specific ratio for the same covariate is the other question, and is smaller.
    cause_specific = result.covariate_effects[0]
    assert cause_specific.hazard_ratio is not None
    assert effect.hazard_ratio is not None
    assert cause_specific.hazard_ratio < effect.hazard_ratio

    report = SurvivalEngine().render_report(result.model_dump(), data.manifest, PROVENANCE)
    assert "## The risk of the event itself" in report
    assert "that is not a contradiction" in report


def test_the_engine_says_when_one_censoring_curve_is_not_enough(tmp_path: Path) -> None:
    """The setting is no use to anyone who does not know they need it, so the run says so."""
    data = cohort(subjects=400, features=20)
    predictors, times, events, competing = _leaning_cohort(len(data.metadata), 2, -2.0)
    data.metadata["time_to_event"] = times.round(3)
    data.metadata["outcome"] = np.where(
        events == 1, "relapse", np.where(competing == 1, "other death", "alive")
    )
    data.metadata["exposure"] = predictors[:, 0].round(4)
    settings: dict[str, object] = {
        "event_column": "outcome",
        "event_value": "relapse",
        "competing_values": ["other death"],
        "numeric_covariates": ["exposure"],
        "subdistribution": True,
        "subdistribution_resamples": 0,
        "screen_features": False,
        "test_assumption": False,
    }

    shared = run(data, tmp_path, **settings)
    assert any("Being censored depends on 'exposure'" in note for note in shared.warnings)
    assert any("censoring_model to cox" in note for note in shared.warnings)

    modelled = run(data, tmp_path, **(settings | {"censoring_model": "cox"}))
    assert any("their own censoring curve" in note for note in modelled.warnings)
    assert not any("Being censored depends on" in note for note in modelled.warnings)
    bent = shared.subdistribution
    straight = modelled.subdistribution
    assert bent is not None
    assert straight is not None
    assert bent.effects[0].hazard_ratio is not None
    assert straight.effects[0].hazard_ratio is not None
    # This one cohort is not the measurement; decision 218 is. It only has to move the right way.
    assert abs(straight.effects[0].hazard_ratio - 2.0) < abs(bent.effects[0].hazard_ratio - 2.0)


def _reversing_cohort(
    people: int, seed: int, leaning: float, turn: float = 0.6
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.int64], NDArray[np.int64]]:
    """Censoring that leans one way early and the other way late, so no one coefficient fits it.

    The censoring hazard is exp(k z) until ``turn`` and exp(-k z) after it, sampled by inverting
    the piecewise cumulative hazard.
    """
    predictors, times, events, competing = _subdistribution_cohort(people, seed, censor=1.0)
    generator = np.random.default_rng(5000 + seed)
    drawn = generator.exponential(1.0, size=people)
    early = np.exp(leaning * predictors[:, 0])
    late = np.exp(-leaning * predictors[:, 0])
    lost_at = np.where(drawn <= turn * early, drawn / early, turn + (drawn - turn * early) / late)
    kept = times <= lost_at
    return (
        predictors,
        np.minimum(times, lost_at),
        ((events == 1) & kept).astype(np.int64),
        ((competing == 1) & kept).astype(np.int64),
    )


def test_the_censoring_check_knows_a_curve_that_holds_still_from_one_that_does_not() -> None:
    """The Cox censoring model buys each person their own curve, but still says the censoring
    hazard ratio holds still. Measured over twelve cohorts of 400: censoring that leans on the
    predictor the same way throughout is called at p<0.05 once; censoring that reverses halfway
    is called twelve times out of twelve.
    """
    steady = [
        censoring_hazards(*_leaning_cohort(400, seed, 1.0), ["exposure"]) for seed in range(1, 13)
    ]
    reversing = [
        censoring_hazards(*_reversing_cohort(400, seed, 1.0), ["exposure"]) for seed in range(1, 13)
    ]
    assert all(check is not None for check in steady + reversing)
    called = sum(1 for check in steady if check is not None and check.p_value[0] < 0.05)
    caught = sum(1 for check in reversing if check is not None and check.p_value[0] < 0.05)
    assert called <= 2
    assert caught >= 11


def test_with_nobody_censored_there_is_no_censoring_model_to_check() -> None:
    predictors, times, events, competing = _subdistribution_cohort(200, 5, censor=1e6)
    assert censoring_hazards(predictors, times, events, competing) is None


def test_the_run_says_when_the_censoring_model_it_weighted_by_does_not_hold(
    tmp_path: Path,
) -> None:
    """A censoring model is not a free pass: where its own ratio moved, the weights rest on a
    number that describes no part of the follow-up, and the run says so rather than implying the
    model settled the matter.
    """
    data = cohort(subjects=400, features=20)
    predictors, times, events, competing = _reversing_cohort(len(data.metadata), 3, 1.5)
    data.metadata["time_to_event"] = times.round(3)
    data.metadata["outcome"] = np.where(
        events == 1, "relapse", np.where(competing == 1, "other death", "alive")
    )
    data.metadata["exposure"] = predictors[:, 0].round(4)

    result = run(
        data,
        tmp_path,
        event_column="outcome",
        event_value="relapse",
        competing_values=["other death"],
        numeric_covariates=["exposure"],
        subdistribution=True,
        subdistribution_resamples=0,
        censoring_model="cox",
        screen_features=False,
        test_assumption=False,
    )

    found = result.subdistribution
    assert found is not None
    assert found.censoring_model == "cox"
    check = found.censoring_check
    assert check is not None
    assert check.terms[0].name == "exposure"
    assert check.terms[0].p_value < 0.01
    assert any("did not hold still over the follow-up" in note for note in result.warnings)


def test_a_shared_censoring_curve_is_not_checked_because_it_assumes_nothing(
    tmp_path: Path,
) -> None:
    data = cohort(subjects=200, features=20)
    predictors, times, events, competing = _reversing_cohort(len(data.metadata), 4, 1.5)
    data.metadata["time_to_event"] = times.round(3)
    data.metadata["outcome"] = np.where(
        events == 1, "relapse", np.where(competing == 1, "other death", "alive")
    )
    data.metadata["exposure"] = predictors[:, 0].round(4)

    result = run(
        data,
        tmp_path,
        event_column="outcome",
        event_value="relapse",
        competing_values=["other death"],
        numeric_covariates=["exposure"],
        subdistribution=True,
        subdistribution_resamples=0,
        screen_features=False,
        test_assumption=False,
    )

    found = result.subdistribution
    assert found is not None
    assert found.censoring_model == "kaplan_meier"
    assert found.censoring_check is None


def test_a_subdistribution_model_needs_the_events_that_compete() -> None:
    with pytest.raises(ValidationError, match="needs competing_values"):
        SurvivalConfig(time_column="t", event_column="e", subdistribution=True)


def _changing_cohort(subjects: int, seed: int) -> SyntheticDataset:
    """A cohort whose planted effect changes at month six, built as the period test builds it."""
    data = cohort(subjects=subjects, features=20)
    case = (data.metadata["condition"] == "case").to_numpy()
    cut, baseline = 6.0, 1 / 12.0
    before = baseline * np.where(case, 5.0, 1.0)
    after = baseline * np.where(case, 0.25, 1.0)
    generator = np.random.default_rng(seed)
    drawn = generator.exponential(1.0, len(case))
    base = np.where(drawn < before * cut, drawn / before, cut + (drawn - before * cut) / after)
    censoring = generator.exponential(40.0, len(case))
    data.metadata["time_to_event"] = np.minimum(base, censoring).round(3)
    data.metadata["event"] = (base <= censoring).astype(int)
    return data


def test_a_searched_break_is_found_near_the_planted_one_and_tested_on_other_people(
    tmp_path: Path,
) -> None:
    """The break is chosen on half the cohort and the p-value comes from the other half."""
    data = _changing_cohort(600, seed=2)

    result = run(
        data,
        tmp_path,
        group_column="condition",
        screen_features=False,
        time_unit="months",
        find_period_break=True,
        break_search="split_sample",
    )

    split = result.period_hazards
    assert split is not None
    assert split.searched is True
    assert split.search_method == "split_sample"
    assert len(split.breaks) == 1
    # The planted change is at month six, and the search has to land near it to show anything.
    assert 3.0 < split.breaks[0] < 10.0
    assert len(split.candidates) >= 5
    assert split.searched_people is not None
    assert split.tested_people is not None
    assert split.searched_people + split.tested_people == result.subject_count
    assert split.difference_p_value < 0.05
    # The ratios come from the tested half alone, so they account for fewer events than the
    # whole cohort had.
    assert 0 < sum(period.events for period in split.periods) < result.event_count
    assert any("had no part in choosing it" in warning for warning in result.warnings)

    report = SurvivalEngine().render_report(result.model_dump(), data.manifest, PROVENANCE)
    assert "searched for rather than stated" in report
    assert "would make the p-value above optimistic" not in report


def test_a_searched_break_is_the_same_break_when_the_run_is_repeated(tmp_path: Path) -> None:
    """The split is seeded, so a rerun of the same configuration gives the same answer."""
    data = _changing_cohort(400, seed=5)
    first = run(
        data,
        tmp_path / "a",
        group_column="condition",
        screen_features=False,
        find_period_break=True,
        break_search="split_sample",
    )
    second = run(
        data,
        tmp_path / "b",
        group_column="condition",
        screen_features=False,
        find_period_break=True,
        break_search="split_sample",
    )
    other = run(
        data,
        tmp_path / "c",
        group_column="condition",
        screen_features=False,
        find_period_break=True,
        break_search="split_sample",
        break_search_seed=7,
    )
    assert first.period_hazards is not None
    assert second.period_hazards is not None
    assert other.period_hazards is not None
    assert first.period_hazards.breaks == second.period_hazards.breaks
    assert first.period_hazards.difference_p_value == second.period_hazards.difference_p_value
    # Another split is another half of the people, so it may land somewhere else.
    assert other.period_hazards.searched is True


def test_a_break_cannot_be_both_stated_and_searched_for() -> None:
    """Testing a searched break beside a stated one is no longer a clean test."""
    with pytest.raises(ValidationError, match="not both"):
        SurvivalConfig(
            time_column="t",
            event_column="e",
            group_column="g",
            period_breaks=[6.0],
            find_period_break=True,
        )
    with pytest.raises(ValidationError, match="name the column"):
        SurvivalConfig(time_column="t", event_column="e", find_period_break=True)


def test_the_split_sample_search_cries_change_less_often_than_the_circular_one() -> None:
    """On a hazard ratio that never changes, choosing and testing on the same people lies."""
    honest, circular = 0, 0
    for seed in range(24):
        generator = np.random.default_rng(100 + seed)
        count = 500
        group = (np.arange(count) % 2 == 0).astype(float)
        # One constant ratio throughout: any break that looks significant is an artefact.
        base = generator.exponential(12.0, count) / np.exp(0.7 * group)
        censoring = generator.exponential(40.0, count)
        times = np.minimum(base, censoring)
        events = (base <= censoring).astype(np.int64)

        found = search_period_break(group, times, events, seed=seed)
        honest += int(found.hazards.difference_p_value < 0.05)

        # The same search run on everybody, with the p-value read off the same people.
        moments = np.sort(times[events == 1])
        best = None
        for candidate in np.unique(np.quantile(moments, np.linspace(0.2, 0.8, 7))):
            fitted = period_hazards(group, times, events, [float(candidate)])
            if best is None or fitted.difference_statistic > best.difference_statistic:
                best = fitted
        assert best is not None
        circular += int(best.difference_p_value < 0.05)
    # Both are small numbers of cohorts, so the claim is the ordering, not a rate: the circular
    # version calls a change where there is none at least twice as often.
    assert circular >= 2 * max(honest, 1)
    assert honest <= 4


def test_pricing_the_search_keeps_every_event_and_still_asks_honestly(tmp_path: Path) -> None:
    """The break is chosen on everybody; what pays for that is the simulated cohorts."""
    data = _changing_cohort(400, seed=2)

    result = run(
        data,
        tmp_path,
        group_column="condition",
        screen_features=False,
        time_unit="months",
        find_period_break=True,
        break_search="whole_cohort",
        break_simulations=49,
    )

    split = result.period_hazards
    assert split is not None
    assert split.searched is True
    assert split.search_method == "whole_cohort"
    assert 3.0 < split.breaks[0] < 10.0
    # Every event is in the fit, unlike the half-split search.
    assert sum(period.events for period in split.periods) == result.event_count
    assert split.searched_people == result.subject_count
    assert split.tested_people is None
    assert split.search_simulations == 49
    assert split.search_p_value is not None
    assert split.search_p_value < 0.05
    # A p-value from simulated cohorts can never be zero: the search itself counts as one.
    assert split.search_p_value >= 1 / 50
    assert any("one constant effect" in warning for warning in result.warnings)

    report = SurvivalEngine().render_report(result.model_dump(), data.manifest, PROVENANCE)
    assert "Read that p-value, not the one in the table" in report


def test_the_priced_search_does_not_cry_change_when_the_ratio_never_changes() -> None:
    """A search that costs nothing to run would call a change on a third of these cohorts."""
    priced_called, circular_called = 0, 0
    for seed in range(12):
        generator = np.random.default_rng(300 + seed)
        count = 300
        group = (np.arange(count) % 2 == 0).astype(float)
        # One constant ratio throughout: every break that looks strong is an artefact.
        base = generator.exponential(12.0, count) / np.exp(0.7 * group)
        censoring = generator.exponential(40.0, count)
        times = np.minimum(base, censoring)
        events = (base <= censoring).astype(np.int64)

        priced = period_break_for_everyone(group, times, events, simulations=99, seed=seed)
        priced_called += priced.p_value < 0.05
        circular_called += priced.hazards.difference_p_value < 0.05

    # Over 30 cohorts this called 1, and the naive version 6. Loose bound so it doesn't flake.
    assert priced_called <= 2
    assert circular_called >= priced_called


def test_the_baseline_hazard_is_the_one_the_events_imply() -> None:
    """Breslow's estimate, checked against a planted exponential baseline."""
    generator = np.random.default_rng(4)
    count = 2000
    group = (np.arange(count) % 2 == 0).astype(float)
    rate = 1 / 10.0
    base = generator.exponential(1.0, count) / (rate * np.exp(0.5 * group))
    censoring = generator.exponential(60.0, count)
    times = np.minimum(base, censoring)
    events = (base <= censoring).astype(np.int64)

    fitted = cox(group, times, events)
    moments, hazard = baseline_cumulative_hazard(group, times, events, fitted.coefficients)

    # A constant hazard accumulates in a straight line through the origin.
    assert len(moments) == len(hazard)
    assert np.all(np.diff(hazard) >= 0)
    for when in (5.0, 10.0, 20.0):
        reached = float(hazard[moments <= when][-1])
        assert reached == pytest.approx(rate * when, rel=0.15)


def test_the_approximation_errs_upward_against_the_simulated_search() -> None:
    """The cheap p-value is an upper bound on the expensive one, which is the useful way round."""
    for repeat in range(3):
        predictor, times, events = _constant_effect_cohort(120, 900 + repeat)
        simulated = period_break_for_everyone(
            predictor, times, events, simulations=199, seed=repeat
        )
        quick = period_break_for_everyone(
            predictor, times, events, seed=repeat, priced="approximate"
        )
        assert quick.break_at == simulated.break_at
        assert quick.statistic == pytest.approx(simulated.statistic)
        assert quick.simulations == 0
        assert quick.p_value >= simulated.p_value - 0.02, "the approximation should not undercut"
    # And it is not so conservative as to be useless: a planted change is still found.
    predictor, times, events = _changing_effect_cohort(150, 11, after=0.25, at=6.0)
    found = period_break_for_everyone(predictor, times, events, seed=0, priced="approximate")
    assert found.p_value < 0.01


def _constant_effect_cohort(
    people: int, seed: int
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.int64]]:
    generator = np.random.default_rng(seed)
    predictor = generator.normal(size=people)
    times, events = [], []
    for value in predictor:
        failure = generator.exponential(1 / (0.08 * np.exp(np.log(2.0) * value)))
        censored = generator.exponential(30.0)
        times.append(min(failure, censored))
        events.append(int(failure <= censored))
    return predictor, np.asarray(times), np.asarray(events, dtype=np.int64)


def _changing_effect_cohort(
    people: int, seed: int, *, after: float, at: float
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.int64]]:
    generator = np.random.default_rng(seed)
    predictor = generator.normal(size=people)
    times, events = [], []
    for value in predictor:
        failure = generator.exponential(1 / (0.08 * np.exp(np.log(5.0) * value)))
        if failure > at:
            failure = at + generator.exponential(1 / (0.08 * np.exp(np.log(after) * value)))
        censored = generator.exponential(30.0)
        times.append(min(failure, censored))
        events.append(int(failure <= censored))
    return predictor, np.asarray(times), np.asarray(events, dtype=np.int64)


def test_the_sandwich_interval_agrees_with_the_bootstrap_it_replaces() -> None:
    """One pass instead of a fit per resample, and the same answer to within a few per cent."""
    predictors, times, events, competing = _subdistribution_cohort(400, 7)
    quick = fine_gray(predictors, times, events, competing, interval="sandwich")
    slow = fine_gray(predictors, times, events, competing, resamples=200, seed=0)

    assert quick.interval == "sandwich"
    assert quick.resamples == 0
    assert slow.interval == "bootstrap"
    assert quick.coefficients[0] == pytest.approx(slow.coefficients[0])
    quick_width = float(quick.upper[0] - quick.lower[0])
    slow_width = float(slow.upper[0] - slow.lower[0])
    assert quick_width == pytest.approx(slow_width, rel=0.25)
    # The model's own interval is in the same place here, which is not what decision 165
    # assumed: on this construction all three agree to about a tenth. See decision 192.
    plain = fine_gray(predictors, times, events, competing, resamples=0)
    assert plain.interval == "model"
    assert float(plain.upper[0] - plain.lower[0]) == pytest.approx(quick_width, rel=0.25)


def _leaning_cohort(
    people: int, seed: int, leaning: float
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.int64], NDArray[np.int64]]:
    """Fine and Gray's construction again, but censored on a clock that leans on the predictor."""
    predictors, times, events, competing = _subdistribution_cohort(people, seed, censor=1.0)
    generator = np.random.default_rng(1000 + seed)
    lost_at = generator.exponential(np.exp(leaning * predictors[:, 0]), size=people)
    kept = times <= lost_at
    return (
        predictors,
        np.minimum(times, lost_at),
        ((events == 1) & kept).astype(np.int64),
        ((competing == 1) & kept).astype(np.int64),
    )


def test_a_censoring_model_takes_the_bend_out_of_the_weights() -> None:
    """One curve for everyone is what the weights assume. Where being censored depends on the
    predictor, that assumption bends the estimate itself, which no interval accounts for.
    """
    truth = np.log(2.0)
    shared: list[float] = []
    modelled: list[float] = []
    for seed in range(12):
        predictors, times, events, competing = _leaning_cohort(400, seed, -2.0)
        first, _, _ = _fine_gray_coefficients(predictors, times, events, competing)
        second, _, _ = _fine_gray_coefficients(predictors, times, events, competing, "cox")
        shared.append(float(first[0]))
        modelled.append(float(second[0]))
    # Measured over 120 cohorts: the shared curve reads a ratio of 2 as 1.76, the model as 2.02.
    assert abs(float(np.mean(shared)) - truth) > 0.05
    assert abs(float(np.mean(modelled)) - truth) < 0.05
    assert abs(float(np.mean(modelled)) - truth) < abs(float(np.mean(shared)) - truth)


def test_where_censoring_leans_on_nothing_the_two_models_agree() -> None:
    """And the model costs nothing where it is not needed, which is what makes it safe to offer."""
    predictors, times, events, competing = _subdistribution_cohort(400, 3, censor=1.0)
    shared, _, _ = _fine_gray_coefficients(predictors, times, events, competing)
    modelled, _, _ = _fine_gray_coefficients(predictors, times, events, competing, "cox")

    assert float(modelled[0]) == pytest.approx(float(shared[0]), rel=0.05)


def test_the_one_pass_interval_leaves_the_shared_curve_term_out_rather_than_guessing_it() -> None:
    """The term is written for one shared curve, so with a censoring model it is left out and
    said so. Asking for it anyway is still refused, rather than quietly approximated.

    Measured over 240 cohorts of 300 with censoring leaning on the predictor: the interval
    covers a planted ratio 231 times, at the bootstrap's own width.
    """
    SurvivalConfig(
        time_column="t",
        event_column="e",
        event_value="relapse",
        competing_values=["other death"],
        subdistribution=True,
        numeric_covariates=["age"],
        censoring_model="cox",
        subdistribution_interval="sandwich",
    )
    with pytest.raises(ValidationError, match="unless subdistribution is on"):
        SurvivalConfig(time_column="t", event_column="e", censoring_model="cox")
    predictors, times, events, competing = _subdistribution_cohort(200, 4)
    beta, information, _ = _fine_gray_coefficients(predictors, times, events, competing)
    with pytest.raises(ValueError, match="one shared curve"):
        sandwich_variance(
            predictors,
            times,
            events,
            competing,
            beta,
            information,
            censoring_model="cox",
        )


def test_the_one_pass_interval_under_a_censoring_model_lands_where_the_bootstrap_does() -> None:
    """Two ways of pricing the same fit, on cohorts where the censoring leans on the predictor.

    Measured over eight cohorts of 400 a row: bootstrap 0.104 against the one pass 0.102 with
    the censoring leaning one way, 0.115 against 0.116 the other.
    """
    truth = np.log(2.0)
    for leaning in (1.0, -1.0):
        covered = 0
        widths: list[tuple[float, float]] = []
        for seed in range(1, 5):
            predictors, times, events, competing = _leaning_cohort(400, seed, leaning)
            one_pass = fine_gray(
                predictors,
                times,
                events,
                competing,
                resamples=0,
                interval="sandwich",
                censoring_model="cox",
            )
            drawn = fine_gray(
                predictors,
                times,
                events,
                competing,
                resamples=120,
                censoring_model="cox",
                seed=5,
            )
            covered += int(one_pass.lower[0] <= truth <= one_pass.upper[0])
            widths.append(
                (
                    float(one_pass.upper[0] - one_pass.lower[0]),
                    float(drawn.upper[0] - drawn.lower[0]),
                )
            )
            assert one_pass.interval == "sandwich"
        assert covered >= 3
        one, many = (float(np.mean(value)) for value in zip(*widths, strict=True))
        assert abs(one - many) < 0.25 * many


def _censoring_parts(
    predictors: NDArray[np.float64],
    times: NDArray[np.float64],
    events: NDArray[np.int64],
    competing: NDArray[np.int64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """The two halves of the sandwich's meat: score rows and the censoring term."""
    beta, _, _ = _fine_gray_coefficients(predictors, times, events, competing)
    failures = np.unique(times[events == 1])
    censoring = _censoring_weights(predictors, times, events, competing, failures, "kaplan_meier")
    return (
        _subdistribution_scores(predictors, times, events, competing, beta, censoring),
        _censoring_correction(predictors, times, events, competing, beta, censoring),
    )


def test_the_censoring_term_is_spent_on_the_people_it_came_from() -> None:
    """An influence function has to sum to zero, or it is shifting the estimate, not its spread."""
    predictors, times, events, competing = _subdistribution_cohort(300, 1, censor=1.0)
    _, extra = _censoring_parts(predictors, times, events, competing)

    assert float(np.abs(extra.sum())) < 1e-9
    assert float(np.abs(extra).max()) > 0.0


def test_with_nobody_censored_there_is_no_censoring_term() -> None:
    """Nothing was estimated, so nothing is owed: the sandwich is the score rows alone."""
    predictors, times, events, competing = _subdistribution_cohort(300, 2, censor=1.0)
    everybody = times < np.inf
    events = np.where(events + competing == 0, 1, events)[everybody]
    predictors, times, competing = predictors[everybody], times[everybody], competing[everybody]
    _, extra = _censoring_parts(predictors, times, events, competing)

    assert float(np.abs(extra).max()) == 0.0


def test_censoring_that_leans_on_the_predictor_makes_the_term_bigger() -> None:
    """What the term exists for: the curve is one curve for everyone, so a predictor that moves
    the censoring is where taking it as known costs the most.
    """
    sizes: list[float] = []
    for leaning in (0.0, 1.5):
        shares: list[float] = []
        for seed in range(6):
            generator = np.random.default_rng(seed)
            predictors, times, events, competing = _subdistribution_cohort(400, seed, censor=1.0)
            # Re-censor on a clock that leans on the predictor, keeping everything else.
            leaning_at = generator.exponential(np.exp(leaning * predictors[:, 0]), size=len(times))
            kept = times <= leaning_at
            observed = np.minimum(times, leaning_at)
            score, extra = _censoring_parts(
                predictors, observed, (events == 1) & kept, (competing == 1) & kept
            )
            shares.append(float(np.sqrt((extra**2).mean()) / np.sqrt((score**2).mean())))
        sizes.append(float(np.mean(shares)))
    # Measured 2% against 4% of the score rows; the interval moves by under a per cent either way.
    assert sizes[1] > sizes[0] * 1.5


def test_the_censoring_term_barely_moves_the_interval() -> None:
    """Why it is worth having and why it was not missed: it is the published estimator, and on
    these cohorts it changes the standard error in the third decimal.
    """
    predictors, times, events, competing = _subdistribution_cohort(400, 5, censor=0.4)
    beta, information, _ = _fine_gray_coefficients(predictors, times, events, competing)
    without = sandwich_variance(
        predictors, times, events, competing, beta, information, censoring_term=False
    )
    with_term = sandwich_variance(
        predictors, times, events, competing, beta, information, censoring_term=True
    )

    assert float(np.sqrt(with_term[0, 0])) == pytest.approx(float(np.sqrt(without[0, 0])), rel=0.02)
    assert float(np.sqrt(with_term[0, 0])) != float(np.sqrt(without[0, 0]))


def _subdistribution_cohort(
    people: int, seed: int, *, share: float = 0.6, censor: float = 4.0
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.int64], NDArray[np.int64]]:
    """Fine and Gray's own construction, with a planted subdistribution ratio of two."""
    generator = np.random.default_rng(seed)
    predictor = generator.normal(size=people)
    lift = np.exp(np.log(2.0) * predictor)
    chance = 1 - (1 - share) ** lift
    is_wanted = generator.uniform(size=people) < chance
    times = np.empty(people)
    for index in range(people):
        drawn = generator.uniform()
        if is_wanted[index]:
            target = drawn * chance[index]
            inner = 1 - (1 - target) ** (1 / lift[index])
            times[index] = -np.log(max(1 - inner / share, 1e-12))
        else:
            times[index] = generator.exponential(1.0)
    censored_at = generator.exponential(censor, size=people)
    observed = np.minimum(times, censored_at)
    return (
        predictor.reshape(-1, 1),
        observed,
        ((times <= censored_at) & is_wanted).astype(np.int64),
        ((times <= censored_at) & ~is_wanted).astype(np.int64),
    )


def _repeated_sample_cohort(
    subjects: int, per_subject: int, features: int, seed: int, effect: float
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.int64], list[str]]:
    """Several samples of one person's tumour, where only the first feature matters."""
    rng = np.random.default_rng(seed)
    per_person = rng.normal(size=(features, subjects))
    times = rng.exponential(scale=10.0 * np.exp(-effect * per_person[0]))
    events = (rng.random(subjects) < 0.85).astype(np.int64)
    values = np.repeat(per_person, per_subject, axis=1) + rng.normal(
        scale=0.1, size=(features, subjects * per_subject)
    )
    return (
        values,
        np.repeat(times, per_subject),
        np.repeat(events, per_subject),
        [f"person_{index:03d}" for index in np.repeat(np.arange(subjects), per_subject)],
    )


def test_the_clustered_screen_adds_up_to_the_screen_it_corrects() -> None:
    """Whatever the variance, the score itself is the same quantity, ties included."""
    from nexus.engines.survival.analysis import clustered_score_screen, score_screen

    rng = np.random.default_rng(1)
    values = rng.normal(size=(6, 120))
    # Rounded times, so there are plenty of ties to get wrong.
    times = rng.exponential(size=120).round(2)
    events = (rng.random(120) < 0.6).astype(np.int64)

    _, _, plain = score_screen(values, times, events)
    _, _, clustered = clustered_score_screen(values, times, events, list(range(120)))

    assert clustered == pytest.approx(plain)


def test_the_clustered_screen_refuses_to_count_a_sample_as_a_person() -> None:
    """Four samples of one tumour are one person; the free screen believes they are four."""
    from nexus.engines.survival.analysis import clustered_score_screen, score_screen

    free_calls = []
    clustered_calls = []
    for seed in range(4):
        values, times, events, subjects = _repeated_sample_cohort(
            subjects=60, per_subject=4, features=300, seed=seed, effect=0.0
        )
        _, free, _ = score_screen(values, times, events)
        _, clustered, _ = clustered_score_screen(values, times, events, subjects)
        free_calls.append(float(np.mean(free < 0.05)))
        clustered_calls.append(float(np.mean(clustered < 0.05)))

    # Nothing is planted, so a test that counted people would call about 5% of 300 features.
    assert min(free_calls) > 0.25
    assert max(clustered_calls) < 0.12


def test_the_clustered_screen_keeps_the_feature_that_is_really_there() -> None:
    """Correcting the variance must cost the real finding nothing."""
    from scipy import stats as scipy_stats

    from nexus.engines.survival.analysis import clustered_score_screen, score_screen

    for seed in range(3):
        values, times, events, subjects = _repeated_sample_cohort(
            subjects=120, per_subject=4, features=300, seed=seed, effect=1.0
        )
        _, free, _ = score_screen(values, times, events)
        _, clustered, _ = clustered_score_screen(values, times, events, subjects)
        free_q = scipy_stats.false_discovery_control(free)
        clustered_q = scipy_stats.false_discovery_control(clustered)

        assert clustered_q[0] < 0.001
        # And the fifty-odd features the free screen also called are gone.
        assert int((free_q < 0.05).sum()) > 20
        assert int((clustered_q < 0.05).sum()) <= 3


def test_the_curves_count_people_when_samples_repeat() -> None:
    """A label drawn per subject, nothing to find: the free log-rank finds it anyway."""
    free, by_person = [], []
    for seed in range(12):
        data = cohort(cohort_seed=seed, subjects=80, samples_per_subject=4, features=20)
        times = data.metadata["time_to_event"].to_numpy(dtype=float)
        events = data.metadata["event"].to_numpy(dtype=np.int64)
        subjects = np.asarray([str(item) for item in data.metadata["subject_id"]])
        generator = np.random.default_rng(100 + seed)
        side = {
            name: "a" if generator.random() < 0.5 else "b"
            for name in sorted(set(subjects.tolist()))
        }
        labels = np.asarray([side[name] for name in subjects])
        first = sorted({name: row for row, name in reversed(list(enumerate(subjects)))}.values())

        free.append(log_rank(times, events, labels).p_value)
        by_person.append(log_rank(times[first], events[first], labels[first]).p_value)

    # Four of twelve called at 5% where about one in twenty is the promise, and none once
    # each person is counted once.
    assert sum(1 for value in free if value < 0.05) >= 3
    assert sum(1 for value in by_person if value < 0.05) == 0


def test_the_engine_puts_one_row_per_person_in_the_curve(tmp_path: Path) -> None:
    data = cohort(subjects=60, samples_per_subject=3, features=20)
    result = run(data, tmp_path, subject_column="subject_id")

    assert result.sample_count == 180
    assert result.subject_count == 60
    assert result.overall.samples == 60
    assert result.overall.name == "all subjects"
    assert any("counts a person once" in item for item in result.warnings)


def test_a_subject_whose_samples_disagree_about_the_follow_up_is_refused(tmp_path: Path) -> None:
    data = cohort(subjects=40, samples_per_subject=2, features=20)
    metadata = data.metadata.copy()
    times = metadata["time_to_event"].astype(float).to_numpy().copy()
    times[1] = times[0] + 5.0
    metadata["time_to_event"] = times
    moved = SyntheticDataset(data.manifest, data.counts, metadata, data.true_hazards)

    with pytest.raises(InvalidInputError, match="One person is followed once"):
        run(moved, tmp_path, subject_column="subject_id")


def _repeated_subdistribution(
    people: int, per_person: int, seed: int
) -> tuple[
    NDArray[np.float64], NDArray[np.float64], NDArray[np.int64], NDArray[np.int64], list[str]
]:
    """One outcome per person, measured several times over."""
    predictor, times, events, competing = _subdistribution_cohort(people, seed)
    index = np.repeat(np.arange(people), per_person)
    noise = np.random.default_rng(seed).normal(scale=0.05, size=people * per_person)
    return (
        (predictor[:, 0][index] + noise).reshape(-1, 1),
        times[index],
        events[index],
        competing[index],
        [f"person_{item:04d}" for item in index],
    )


def test_the_subdistribution_interval_counts_people_when_samples_repeat() -> None:
    """Four samples of one person halve the interval, and the planted ratio falls out of it."""
    truth = float(np.log(2.0))
    for per_person, expected in ((1, 12), (4, 6)):
        free, clustered = 0, 0
        widths: list[tuple[float, float]] = []
        for seed in range(12):
            predictor, times, events, competing, people = _repeated_subdistribution(
                300, per_person, seed
            )
            loose = fine_gray(predictor, times, events, competing, interval="sandwich")
            tight = fine_gray(
                predictor, times, events, competing, interval="sandwich", groups=people
            )
            free += int(loose.lower[0] <= truth <= loose.upper[0])
            clustered += int(tight.lower[0] <= truth <= tight.upper[0])
            widths.append(
                (float(loose.upper[0] - loose.lower[0]), float(tight.upper[0] - tight.lower[0]))
            )
        loose_width = float(np.median([pair[0] for pair in widths]))
        tight_width = float(np.median([pair[1] for pair in widths]))
        assert free == expected
        assert clustered == 12
        if per_person == 1:
            # Nothing repeats, so grouping must change nothing at all.
            assert tight_width == pytest.approx(loose_width, rel=1e-9)
        else:
            assert tight_width > 1.8 * loose_width


def test_the_subdistribution_bootstrap_resamples_people_not_samples() -> None:
    """Drawing rows would rebuild each person from pieces and call that a new cohort."""
    for seed in range(3):
        predictor, times, events, competing, people = _repeated_subdistribution(200, 4, seed)
        drawn = fine_gray(predictor, times, events, competing, resamples=60, seed=1, groups=people)
        sandwiched = fine_gray(
            predictor, times, events, competing, interval="sandwich", groups=people
        )
        assert float(drawn.upper[0] - drawn.lower[0]) == pytest.approx(
            float(sandwiched.upper[0] - sandwiched.lower[0]), rel=0.35
        )


def test_the_approximate_break_p_value_still_errs_upward_deep_in_its_tail() -> None:
    """Decision 190 left the far tail unchecked because no null cohort there reached it. These
    pairs come from 13,000 null cohorts (decision 203): the statistic at which that many cohorts
    put the simulated p, against what the formula says.
    """
    measured = [
        # 10,000 cohorts of 100 people
        (0.100, 5.238),
        (0.050, 6.548),
        (0.020, 8.413),
        (0.010, 9.588),
        (0.005, 11.101),
        (0.002, 12.861),
        # 3,000 cohorts of 300 people
        (0.100, 5.129),
        (0.050, 6.377),
        (0.020, 8.226),
        (0.010, 9.006),
        (0.005, 10.020),
        (0.002, 10.945),
    ]

    for simulated, statistic in measured:
        approximate = approximate_break_p_value(statistic)
        assert approximate > simulated, f"{statistic} should not read below {simulated}"
        # And not so far above that it would be useless: within a factor of ten throughout.
        assert approximate < simulated * 10

    # It has to fall as the statistic grows, or none of the above means anything.
    falling = [approximate_break_p_value(value) for value in (2.0, 5.0, 9.0, 13.0, 20.0)]
    assert falling == sorted(falling, reverse=True)


def test_the_break_bound_holds_on_clocks_that_are_not_exponential() -> None:
    """Decision 203 ended by naming the null it had not tried. These pairs come from 3,000 null
    cohorts of 200 people under each of five less tidy clocks (decision 232): the statistic at
    which that null's own simulated tail sits, against what the formula says there.
    """
    measured = {
        "a hazard climbing with the clock": [(0.100, 5.290), (0.050, 6.503), (0.010, 9.573)],
        "a hazard falling with it": [(0.100, 5.267), (0.050, 6.595), (0.010, 9.630)],
        "two kinds of person, fast and slow": [(0.100, 5.207), (0.050, 6.579), (0.010, 9.597)],
        "censoring leaning on the predictor": [(0.100, 5.247), (0.050, 6.357), (0.010, 9.795)],
        "times to the nearest month": [(0.100, 4.087), (0.050, 5.258), (0.010, 7.556)],
    }
    for null, pairs in measured.items():
        for simulated, statistic in pairs:
            approximate = approximate_break_p_value(statistic)
            assert approximate > simulated, f"{null}: {statistic} reads below {simulated}"
            assert approximate < simulated * 10, f"{null}: {statistic} is useless at {simulated}"

    # Ties are the one that moves: the same simulated tail sits at a much smaller statistic,
    # because tied event times leave the search fewer candidates to choose between.
    tied = approximate_break_p_value(4.087)
    untied = approximate_break_p_value(5.290)
    assert tied > untied * 1.5


def _refused(data: SyntheticDataset, tmp_path: Path, **changes: object) -> str:
    with pytest.raises(InvalidInputError) as raised:
        run(data, tmp_path, **changes)
    return str(raised.value)


def test_a_covariate_the_metadata_does_not_hold_is_named(tmp_path: Path) -> None:
    data = cohort(subjects=40, features=20)
    assert "'age'" in _refused(data, tmp_path, numeric_covariates=["age"])
    assert "'site'" in _refused(data, tmp_path, categorical_covariates=["site"])
    assert "'who'" in _refused(data, tmp_path, subject_column="who")
    assert "'arm'" in _refused(data, tmp_path, group_column="arm")


def test_a_numeric_covariate_that_is_not_numeric_is_refused(tmp_path: Path) -> None:
    data = cohort(subjects=40, features=20)
    data.metadata["dose"] = ["high"] * len(data.metadata)
    assert "not numeric for every sample" in _refused(data, tmp_path, numeric_covariates=["dose"])


def test_a_grouping_covariate_has_to_group(tmp_path: Path) -> None:
    data = cohort(subjects=40, features=20)
    data.metadata["site"] = ["one"] * len(data.metadata)
    assert "has one level" in _refused(data, tmp_path, categorical_covariates=["site"])

    data.metadata["site"] = [f"s{index}" for index in range(len(data.metadata))]
    message = _refused(data, tmp_path, categorical_covariates=["site"])
    assert "identifier rather than a grouping" in message


def test_a_group_column_that_names_nothing_comparable_is_refused(tmp_path: Path) -> None:
    data = cohort(subjects=40, features=20)
    data.metadata["arm"] = ["only"] * len(data.metadata)
    assert "holds one value" in _refused(data, tmp_path, group_column="arm")

    data.metadata["arm"] = [f"arm{index % 8}" for index in range(len(data.metadata))]
    assert "holds 8 values" in _refused(data, tmp_path, group_column="arm")

    assert "No sample has 'missing'" in _refused(
        data, tmp_path, group_column="arm", groups=["arm0", "missing"]
    )


def test_a_covariate_that_changes_has_to_be_a_number(tmp_path: Path) -> None:
    data = cohort(subjects=40, features=20)
    data.metadata["measured_at"] = 1.0
    data.metadata["dose"] = "high"
    message = _refused(
        data, tmp_path, time_varying_covariates=["dose"], measurement_time_column="measured_at"
    )
    assert "carried as a number" in message

    # And the column it is measured at has to exist, which is a different mistake.
    assert "'when'" in _refused(
        data, tmp_path, time_varying_covariates=["dose"], measurement_time_column="when"
    )


# The "a covariate that changes needs a subject column" refusal is not reachable from a generated
# dataset: the manifest always states subject_id, and the config falls back to it.
