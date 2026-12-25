from typing import Annotated, Literal, Self

from pydantic import BaseModel, Field, StringConstraints, model_validator

from nexus.engines.base import EngineConfig

Label = Annotated[str, StringConstraints(min_length=1, max_length=200, strip_whitespace=True)]
MAX_GROUPS = 6


class SurvivalConfig(EngineConfig):
    time_column: str = Field(
        description=(
            "Metadata column holding how long each person was followed, in whatever unit the "
            "study used. It is the time to the event for those who had it and the time last "
            "seen for everyone else."
        )
    )
    event_column: str = Field(
        description=(
            "Metadata column saying whether the event happened. Anything the dataset writes "
            "for 'yes' may be named in event_value; otherwise 1, true, yes and dead are read "
            "as the event and 0, false, no and alive as a time still running."
        )
    )
    event_value: Label | None = Field(
        default=None,
        description="The value in event_column that means the event happened, where it is not 1",
    )
    time_unit: Label | None = Field(
        default=None,
        description=(
            "What the times are measured in: days, months, years. Written into the report so "
            "that a number is not left without its unit; nothing is converted."
        ),
    )
    competing_values: list[Label] = Field(
        default_factory=list,
        max_length=4,
        description=(
            "Values in event_column that are a different kind of event, such as a death from "
            "another cause. They cannot be read as 'still on the way to the event', which is "
            "what censoring means, so the run estimates a cumulative incidence for each."
        ),
    )
    group_column: str | None = Field(
        default=None, description="Metadata column whose groups are compared by the log-rank test"
    )
    groups: list[Label] = Field(
        default_factory=list,
        max_length=MAX_GROUPS,
        description="Which values of group_column to compare; empty compares every value",
    )
    categorical_covariates: list[str] = Field(
        default_factory=list,
        max_length=8,
        description="Metadata columns to hold fixed in the hazards model, as groups",
    )
    numeric_covariates: list[str] = Field(
        default_factory=list,
        max_length=8,
        description="Metadata columns to hold fixed in the hazards model, as numbers",
    )
    subdistribution: bool = Field(
        default=False,
        description=(
            "Also regress the covariates on the risk of the event itself rather than on its "
            "rate among the still-unaffected (Fine and Gray). Needs competing_values, and "
            "answers the question a sentence like 'this doubles the risk of relapse' asks."
        ),
    )
    subdistribution_resamples: int = Field(
        default=200,
        ge=0,
        le=2000,
        description=(
            "People-level resamples behind the subdistribution intervals. Zero takes the "
            "model-based interval instead, which for a weighted likelihood carries no "
            "guarantee of being the spread of the estimate. Each resample is a full fit, so "
            "this is the cost of the model; subdistribution_interval=sandwich avoids it."
        ),
    )
    censoring_model: Literal["kaplan_meier", "cox"] = Field(
        default="kaplan_meier",
        description=(
            "How the subdistribution weights read the censoring. kaplan_meier is one curve for "
            "the whole cohort, which is what the method assumes and is right where being "
            "censored has nothing to do with the covariates. cox gives each person their own "
            "curve from a model of the censoring, for a study where it does: with censoring "
            "drawn on a clock that leans on the predictor, one shared curve read a planted "
            "ratio of 2 as 2.15 or 1.76, and the model read it as 2.02 at the same spread. "
            "The one-pass interval is offered with it, leaving out the term written for a "
            "shared curve; the bootstrap refits the censoring model on every resample and is "
            "the slower answer that one was checked against."
        ),
    )
    subdistribution_interval: Literal["bootstrap", "sandwich", "model"] = Field(
        default="bootstrap",
        description=(
            "Where the subdistribution intervals come from. bootstrap refits the model on "
            "each resample of the people. sandwich is the robust variance in one pass, about "
            "a hundred times faster, and covers a planted ratio as often as the bootstrap on "
            "generated cohorts. It carries both of Fine and Gray's terms, the second being "
            "what the weights owe to the censoring curve being an estimate, which moved the "
            "interval by under a per cent on every cohort it was measured on. With "
            "censoring_model=cox that second term is left out, because it is written for one "
            "shared curve; the interval still covered a planted ratio 231 times in 240 "
            "generated cohorts, at the bootstrap's own width. "
            "model is the weighted likelihood's own variance, which carries no guarantee "
            "either way, though on generated cohorts it landed within a tenth of the others."
        ),
    )
    time_varying_covariates: list[str] = Field(
        default_factory=list,
        max_length=4,
        description=(
            "Numeric metadata columns measured more than once per person, each held at its "
            "measured value only from the moment it was measured. Needs a subject column and "
            "a measurement_time_column."
        ),
    )
    measurement_time_column: str | None = Field(
        default=None,
        description=(
            "Metadata column saying when each sample was measured, on the same clock as the "
            "time column. A sample is at risk from its own measurement onwards, which is what "
            "keeps a later value from explaining an earlier event."
        ),
    )
    subject_column: str | None = Field(
        default=None,
        description=(
            "Metadata column naming the person each sample came from, where the dataset's "
            "own manifest does not. Repeated samples get one voice between them in the "
            "intervals, rather than one each."
        ),
    )
    test_assumption: bool = Field(
        default=True,
        description=(
            "Test the proportional hazards assumption with scaled Schoenfeld residuals, "
            "instead of stating it and moving on. Each term and the terms together."
        ),
    )
    assumption_transform: Literal["rank", "identity", "log"] = Field(
        default="rank",
        description=(
            "How time enters that test. Ranks are the robust choice: one very long follow-up "
            "cannot then decide the slope on its own."
        ),
    )
    find_period_break: bool = Field(
        default=False,
        description=(
            "Search for the moment the grouping's effect changes instead of stating it. The "
            "people are split in two: the break is chosen on one half and the ratios and the "
            "p-value come from the other, so the test is not asked about the data that chose "
            "it. Both halves are smaller than the whole, so this finds less than a stated "
            "break would."
        ),
    )
    break_search: Literal["split_sample", "whole_cohort", "approximate"] = Field(
        default="whole_cohort",
        description=(
            "How a searched break is tested. whole_cohort searches every candidate on all of "
            "the people and prices the search: cohorts are drawn from a model with one "
            "constant effect and the whole search is repeated in each, so the p-value says "
            "how often a cohort with no change searches its way to a disagreement this large. "
            "split_sample instead chooses the break on half the people and tests it on the "
            "other half, which needs no simulation and is quick, but spends half the events "
            "on each step. approximate searches everybody as whole_cohort does and reads the "
            "p-value off a published approximation instead of drawing cohorts: it costs "
            "nothing, errs upward, and is a screen rather than an answer. It errs upward by "
            "two to four times on generated cohorts whatever the hazard's shape, and by three "
            "times over where follow-up is recorded to the nearest month, because tied event "
            "times leave the search fewer candidates to choose between."
        ),
    )
    break_simulations: int = Field(
        default=199,
        ge=19,
        le=2000,
        description=(
            "Cohorts drawn to price a whole_cohort search. More make the p-value steadier and "
            "the run slower; the whole search is repeated in every one of them."
        ),
    )
    break_search_seed: int = Field(
        default=0,
        ge=0,
        description=(
            "Which split of the people the break is searched on. Stored with the run, so the "
            "same data and the same seed give the same break and the same test"
        ),
    )
    period_breaks: list[float] = Field(
        default_factory=list,
        max_length=4,
        description=(
            "Times at which to cut the follow-up and give the grouping a hazard ratio of its "
            "own in each stretch. This is what to do when the assumption test says one ratio "
            "did not describe the whole follow-up. Needs a group_column."
        ),
    )
    screen_features: bool = Field(
        default=True,
        description=(
            "Test every feature of the matrix against the time to the event, by the score "
            "test, and correct over them together"
        ),
    )
    minimum_events: int = Field(
        default=10,
        ge=3,
        le=10_000,
        description=(
            "Fewer events than this and the run refuses: a hazard estimated from a handful of "
            "events is noise with a confidence interval around it"
        ),
    )

    @model_validator(mode="after")
    def _check_columns(self) -> Self:
        if self.competing_values and self.event_value is None:
            raise ValueError(
                "with more than one kind of event, name which one is the event of interest "
                "in event_value"
            )
        if self.event_value is not None and self.event_value in self.competing_values:
            raise ValueError("an event cannot be both the one of interest and a competing one")
        if len(set(self.competing_values)) != len(self.competing_values):
            raise ValueError("a competing value is named twice")
        if self.censoring_model == "cox" and not self.subdistribution:
            raise ValueError(
                "the censoring model is only behind the subdistribution weights, so it does "
                "nothing unless subdistribution is on"
            )
        if self.find_period_break:
            if self.period_breaks:
                raise ValueError(
                    "either state the breaks or search for one, not both: a searched break "
                    "that is then tested beside a stated one is no longer a clean test"
                )
            if self.group_column is None:
                raise ValueError(
                    "searching for a break looks for where a grouping's effect changes, so "
                    "name the column"
                )
        if self.period_breaks and self.group_column is None:
            raise ValueError(
                "a hazard ratio per period is a ratio for some grouping, so name the column"
            )
        if any(value <= 0 for value in self.period_breaks):
            raise ValueError("a break must fall after the start of the follow-up")
        if len(set(self.period_breaks)) != len(self.period_breaks):
            raise ValueError("a break is named twice")
        if self.groups and self.group_column is None:
            raise ValueError("naming groups needs the column they are values of")
        if len(set(self.groups)) != len(self.groups):
            raise ValueError("a group is named twice")
        if len(self.groups) == 1:
            raise ValueError("comparing survival needs at least two groups")
        clash = {self.time_column, self.event_column} & {
            *self.categorical_covariates,
            *self.numeric_covariates,
        }
        if clash:
            raise ValueError(
                "the time and the event are the outcome, not something to hold fixed: "
                f"{', '.join(sorted(clash))}"
            )
        if set(self.categorical_covariates) & set(self.numeric_covariates):
            raise ValueError("a covariate is either groups or numbers, not both")
        if self.subdistribution and not self.competing_values:
            raise ValueError(
                "a subdistribution model is about the events that compete with this one, so "
                "it needs competing_values"
            )
        if self.time_varying_covariates and self.measurement_time_column is None:
            raise ValueError(
                "a covariate that changes needs measurement_time_column to say when each "
                "value was measured"
            )
        if len(set(self.time_varying_covariates)) != len(self.time_varying_covariates):
            raise ValueError("a time-varying covariate is named twice")
        both = set(self.time_varying_covariates) & {
            *self.categorical_covariates,
            *self.numeric_covariates,
        }
        if both:
            raise ValueError(
                "a covariate is either held fixed or allowed to change, not both: "
                f"{', '.join(sorted(both))}"
            )
        return self


class CurveStep(BaseModel):
    time: float
    survival: float
    lower: float
    upper: float
    at_risk: int
    events: int


class CensoredMark(BaseModel):
    """Someone who left the study event-free, for the tick on the curve."""

    time: float
    survival: float


class GroupCurve(BaseModel):
    name: str
    samples: int
    events: int
    median_survival: float | None = Field(
        default=None, description="Time the estimate reaches a half, or null if it never does"
    )
    steps: list[CurveStep] = Field(
        description=(
            "The estimate at each time it changes, up to a cap. Past the cap the changes are "
            "thinned evenly over the follow-up, keeping the first and the last, so the curve "
            "keeps its shape and loses detail; `step_count` says how many there were and "
            "curves.csv holds every one of them."
        )
    )
    step_count: int = Field(
        default=0, description="Times the estimate changes, before the thinning cap"
    )
    censored: list[CensoredMark] = Field(
        default_factory=list,
        description=(
            "The times still-event-free observations ended, which a curve must show: a long "
            "flat tail over two people left is not the same picture as one over two hundred"
        ),
    )


class GroupComparison(BaseModel):
    test: str = "log-rank"
    statistic: float
    p_value: float
    degrees: int
    observed: dict[str, int]
    expected: dict[str, float]


class HazardEffect(BaseModel):
    name: str
    hazard_ratio: float | None = Field(
        default=None, description="Null where the term was screened but not fitted"
    )
    lower: float | None = None
    upper: float | None = None
    statistic: float | None = Field(
        default=None,
        description="Coefficient over its standard error. Missing where the error came out at "
        "zero, which is the same case that leaves the interval missing",
    )
    p_value: float | None = Field(
        default=None, description="Missing for the same reason the statistic can be"
    )
    q_value: float | None = Field(
        default=None, description="Controlled over the screen together, where there was one"
    )
    direction: str = Field(default="", description="'shorter' or 'longer' time as the value rises")
    separated: bool = Field(
        default=False, description="Whether the fit ran away because the term separates the outcome"
    )
    assumption_p_value: float | None = Field(
        default=None,
        description=(
            "Scaled Schoenfeld test for this term on its own. Small means the ratio moved "
            "over the follow-up, so the one reported is an average of a changing thing."
        ),
    )


class ResidualPoint(BaseModel):
    """One event, and the hazard ratio it would imply on its own."""

    time: float
    log_hazard: float
    fitted: float = Field(
        default=0.0,
        description=(
            "The trend line at this event. It is fitted in the transformed time the test "
            "used, so drawn against real time it may bend; drawing a straight line in real "
            "time instead would show a slope the test never measured."
        ),
    )


class AssumptionTerm(BaseModel):
    name: str
    correlation: float = Field(
        description="Between the scaled residual and the transformed time. Negative is fading."
    )
    statistic: float
    p_value: float
    points: list[ResidualPoint] = Field(
        default_factory=list,
        description=(
            "Scaled Schoenfeld residuals: the log hazard each event on its own implies, "
            "against its time. A trend in them is what the test measures, and the only way "
            "to see whether a failure is a drift, a crossing or one strange moment."
        ),
    )
    slope: float = Field(
        default=0.0,
        description="Least-squares slope of those points, per unit of the TRANSFORMED time",
    )
    intercept: float = Field(default=0.0)


class AssumptionCheck(BaseModel):
    method: str = "scaled Schoenfeld residuals (Grambsch and Therneau)"
    transform: str
    events: int
    terms: list[AssumptionTerm]
    global_statistic: float | None = Field(
        default=None, description="Missing where there were no terms to test"
    )
    global_p_value: float | None = Field(
        default=None, description="Missing where there were no terms to test"
    )
    degrees: int


class PeriodEffect(BaseModel):
    name: str
    start: float
    end: float
    events: int
    hazard_ratio: float
    lower: float | None = None
    upper: float | None = None


class PeriodHazardsResult(BaseModel):
    breaks: list[float]
    periods: list[PeriodEffect]
    searched: bool = Field(
        default=False,
        description="True when the break was found by searching rather than stated in the run",
    )
    search_method: Literal["split_sample", "whole_cohort", "approximate"] | None = Field(
        default=None,
        description=(
            "How a searched break was tested. split_sample: chosen on half the people, and "
            "the ratios and p-value below are the other half's, who had no part in choosing "
            "it. whole_cohort: chosen on everybody, so read search_p_value below and not "
            "difference_p_value, which is about the break that was picked for being the "
            "strongest and is optimistic by construction. approximate: chosen on everybody "
            "too, with search_p_value read off an approximation that errs upward"
        ),
    )
    search_p_value: float | None = Field(
        default=None,
        description=(
            "How often a cohort whose effect never changes searches its way to a "
            "disagreement as large as this one. This is the p-value of a whole_cohort search"
        ),
    )
    search_simulations: int | None = Field(
        default=None, description="Cohorts drawn to price a whole_cohort search"
    )
    candidates: list[float] = Field(
        default_factory=list, description="The breaks the search considered, where it searched"
    )
    searched_people: int | None = Field(default=None, description="People the break was chosen on")
    tested_people: int | None = Field(
        default=None, description="People the reported fit was made on"
    )
    difference_statistic: float
    difference_p_value: float
    degrees: int
    converged: bool = Field(
        description=(
            "The fit's steps became small enough to stop, and nothing separated the outcome. "
            "What a run reports from a fit that did not converge is not to be trusted"
        )
    )


class IncidenceStep(BaseModel):
    time: float
    incidence: float


class CauseIncidence(BaseModel):
    cause: str
    events: int
    final: float = Field(description="The share who had had it by the end of the follow-up")
    overstated_by: float | None = Field(
        default=None,
        description=(
            "How much larger one minus the Kaplan-Meier curve is at that time, as a share. "
            "Null for a competing cause, where the comparison is not the one anyone makes."
        ),
    )
    steps: list[IncidenceStep]


class CompetingRisks(BaseModel):
    censored_value: str
    causes: list[CauseIncidence]
    event_free: float = Field(description="The share who had had none of them at the end")


class TimeVaryingEffects(BaseModel):
    effects: list[HazardEffect]
    rows: int = Field(description="Counting-process rows: one per measurement still being followed")
    people: int
    events: int
    dropped_measurements: int = Field(
        default=0, description="Measurements taken after that person's follow-up had ended"
    )
    measurement_time_column: str
    converged: bool = Field(
        default=True,
        description=(
            "The fit's steps became small enough to stop, and nothing separated the outcome. "
            "What a run reports from a fit that did not converge is not to be trusted"
        ),
    )


class SubdistributionEffects(BaseModel):
    effects: list[HazardEffect]
    events: int
    competing: int
    resamples: int = Field(
        default=0, description="People-level resamples behind the intervals; 0 means none"
    )
    interval: Literal["bootstrap", "sandwich", "model"] = Field(
        default="bootstrap", description="Where the intervals came from"
    )
    converged: bool = Field(
        default=True,
        description=(
            "The fit's steps became small enough to stop, and nothing separated the outcome. "
            "What a run reports from a fit that did not converge is not to be trusted"
        ),
    )
    censoring_model: Literal["kaplan_meier", "cox"] = Field(
        default="kaplan_meier", description="What the censoring curve behind the weights came from"
    )
    censoring_check: AssumptionCheck | None = Field(
        default=None,
        description=(
            "Whether the censoring model's own hazard ratios held still over the follow-up. "
            "Only where a censoring model was fitted; the weights rest on it."
        ),
    )


class SurvivalResult(BaseModel):
    sample_count: int
    subject_count: int = Field(
        default=0, description="People behind those samples, where the dataset names them"
    )
    analysis_unit: str = Field(
        default="samples",
        description="'samples' or 'subjects with repeated samples', which the intervals reflect",
    )
    event_count: int
    censored_count: int
    median_follow_up: float = Field(
        description="Median time observed, over everyone, which says how long the study watched"
    )
    time_unit: str = Field(default="", description="What the study's times are measured in")
    overall: GroupCurve
    curves: list[GroupCurve] = Field(
        default_factory=list, description="One per compared group, where a grouping was given"
    )
    comparison: GroupComparison | None = None
    covariate_effects: list[HazardEffect] = Field(
        default_factory=list, description="Covariates fitted together in one hazards model"
    )
    assumption: AssumptionCheck | None = Field(
        default=None, description="The proportional hazards check, where one was asked for"
    )
    subdistribution: SubdistributionEffects | None = Field(
        default=None,
        description="Fine and Gray's model, where a run asked for it beside competing events",
    )
    time_varying: TimeVaryingEffects | None = Field(
        default=None,
        description="Covariates measured more than once per person, where a run named them",
    )
    period_hazards: PeriodHazardsResult | None = Field(
        default=None, description="One ratio per period, where breaks were asked for"
    )
    competing_risks: CompetingRisks | None = Field(
        default=None, description="Cumulative incidence per cause, where causes compete"
    )
    tested_features: int = 0
    features: list[HazardEffect] = Field(
        default_factory=list, description="The strongest features of the screen, strongest first"
    )
    adjusted_for: list[str] = Field(default_factory=list)
    methods: list[str]
    warnings: list[str]
    limitations: list[str]
