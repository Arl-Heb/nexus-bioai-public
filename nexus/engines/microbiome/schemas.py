from typing import Literal, Self

from pydantic import BaseModel, Field, model_validator

from nexus.engines.base import EngineConfig
from nexus.engines.biomarkers.schemas import Label


class MicrobiomeConfig(EngineConfig):
    group_column: str = Field(description="Metadata column that splits the samples into groups")
    first_group: Label = Field(description="Value in that column naming the first group")
    second_group: Label = Field(description="Value naming the group it is compared with")
    additional_groups: list[Label] = Field(
        default_factory=list,
        max_length=8,
        description=(
            "Further groups in the same column. With any of them, the separation, diversity and "
            "taxon tests ask whether all the groups differ at all, and the two named groups are "
            "still described side by side."
        ),
    )
    design: Literal["between", "paired"] = Field(
        default="between",
        description=(
            "between compares groups of subjects; paired compares each subject with itself, for "
            "a crossover or a before-and-after study, and needs the subject column"
        ),
    )
    separation_pairing: Literal["sampled", "exhaustive"] = Field(
        default="sampled",
        description=(
            "How the drawn test's separation pairs samples across the groups. sampled is what "
            "ALDEx2 does; exhaustive takes every pair, which leaves the spread across the draws "
            "holding the drawn composition alone instead of the pairing as well. Exhaustive is "
            "for small cohorts: past a few thousand pairs the run says so and samples instead."
        ),
    )
    condition_order: list[str] = Field(
        default_factory=list,
        description=(
            "The conditions of a paired design over three or more of them, in the order they "
            "were measured. Given, the difference between them is split into a trend along "
            "that order and whatever is left of it, which is the only way a drift with time "
            "can be told from a difference between treatments. Nothing in the counts carries "
            "the order, which is why it is named here rather than taken from how the groups "
            "happen to be listed."
        ),
    )
    period_column: str | None = Field(
        default=None,
        description=(
            "Metadata column saying which period of their own sequence each sample is, for a "
            "crossover where subjects took the conditions in different orders. Given, the "
            "comparison also carries what the period before left behind: ignoring a carry-over "
            "pulls the condition effect towards nothing, measured at a fifth of a planted "
            "effect for a carry-over of four fifths its size. The subjects have to differ in "
            "the order they took the conditions, and differ in more than a rotation of one "
            "order, which leaves almost nothing to tell the two terms apart; the run says so "
            "where that is what the periods look like."
        ),
    )
    carry_over_periods: int = Field(
        default=1,
        ge=1,
        le=2,
        description=(
            "How many periods a carry-over is held for, where period_column is given. 2 also "
            "holds what the period before that left behind, for an effect that outlasts one "
            "period: measured against a planted effect of 1.00 with two periods lingering, "
            "one period reads 0.85 and two read 1.00. It needs four conditions, and it costs "
            "precision where nothing lingers that long (spread 0.24 against 0.20 at four "
            "conditions and ten subjects), so it is asked for rather than assumed."
        ),
    )
    subject_column: str | None = Field(
        default=None,
        description=(
            "Metadata column naming the subject each sample came from. With it, repeated samples "
            "from one subject count once: the subject is the unit of the tests."
        ),
    )
    minimum_prevalence: float = Field(
        default=0.1,
        ge=0,
        le=1,
        description="Share of samples a taxon must appear in before it is tested",
    )
    rarefaction_depth: int | None = Field(
        default=None,
        ge=100,
        description="Reads per sample for alpha diversity. None uses the lowest depth present.",
    )
    equal_depth: bool | None = Field(
        default=None,
        description=(
            "Compare taxa on the rarefied counts, which costs reads and so some sensitivity. "
            "Unset, this is done when the groups' median depths differ by more than a quarter, "
            "because rare taxa then differ between them for that reason alone."
        ),
    )
    minimum_depth: int = Field(
        default=1000, ge=1, description="Samples read less deeply than this are left out"
    )
    permutations: int = Field(
        default=999,
        ge=99,
        le=99_999,
        description="Rearrangements behind the separation test; its smallest possible p-value is "
        "one over this many plus one",
    )

    @property
    def groups(self) -> list[str]:
        return [
            str(self.first_group),
            str(self.second_group),
            *(str(g) for g in self.additional_groups),
        ]

    @model_validator(mode="after")
    def _check_groups(self) -> Self:
        if len(set(self.groups)) != len(self.groups):
            raise ValueError("a group may be named only once")
        if self.design == "paired" and self.subject_column is None:
            raise ValueError("a paired design needs 'subject_column' to pair the samples")
        if self.condition_order:
            if self.design != "paired" or len(self.groups) < 3:
                raise ValueError(
                    "'condition_order' describes a paired design over three or more conditions"
                )
            if sorted(self.condition_order) != sorted(self.groups):
                raise ValueError(
                    "'condition_order' has to name every group of the run exactly once"
                )
        if self.period_column:
            if self.design != "paired" or len(self.groups) < 3:
                raise ValueError(
                    "'period_column' describes a crossover, which is a paired design over "
                    "three or more conditions"
                )
            if self.condition_order:
                raise ValueError(
                    "'condition_order' is one order for everybody and 'period_column' says "
                    "each subject followed their own, so they describe different studies"
                )
            if self.carry_over_periods == 2 and len(self.groups) < 4:
                raise ValueError(
                    "holding a carry-over for two periods needs at least four conditions: "
                    "with three, only each subject's last period has a condition two places "
                    "back and the term is estimated from almost nothing"
                )
        elif self.carry_over_periods != 1:
            raise ValueError(
                "'carry_over_periods' is part of the crossover comparison, so it needs "
                "'period_column'"
            )
        if self.categorical_covariates or self.numeric_covariates:
            if self.additional_groups or self.design == "paired":
                raise ValueError(
                    "covariates are adjusted for in the two-group between-subjects taxon test "
                    "only; a paired design already removes anything constant within a subject"
                )
            if set(self.categorical_covariates) & set(self.numeric_covariates):
                raise ValueError("a covariate is either categorical or numeric, not both")
            if self.group_column in {*self.categorical_covariates, *self.numeric_covariates}:
                raise ValueError("the group column cannot also be a covariate")
        if self.taxon_test == "monte_carlo" and self.design == "paired":
            raise ValueError(
                "the Monte Carlo taxon test compares groups of subjects, with covariates if "
                "you have them; use clr for a paired design"
            )
        if self.taxon_test == "bias_corrected" and self.design == "paired":
            raise ValueError(
                "the bias-corrected taxon test compares groups of subjects, with covariates "
                "and with more than two groups if you have them; use the centred log-ratio "
                "test for a paired design"
            )
        if self.factor_columns:
            if len(set(self.factor_columns)) != len(self.factor_columns):
                raise ValueError("a factor column may be named only once")
            clash = set(self.factor_columns) & {
                self.group_column,
                *self.gradient_columns,
                *self.categorical_covariates,
                *self.numeric_covariates,
            }
            if clash:
                raise ValueError(
                    f"a column is either a factor to test or part of the model it is tested "
                    f"against: {', '.join(sorted(clash))}"
                )
        for pair in self.cross_factors:
            names = [name.strip() for name in pair.split("*")]
            if len(names) != 2 or not all(names) or names[0] == names[1]:
                raise ValueError(
                    f"{pair!r} is not a pair of columns to cross: write them as 'first*second'"
                )
            missing = [name for name in names if name not in self.factor_columns]
            if missing:
                raise ValueError(
                    "a crossed pair is made of two factor columns, and "
                    f"{', '.join(missing)} is not one of them"
                )
        if len({tuple(sorted(pair.split("*"))) for pair in self.cross_factors}) != len(
            self.cross_factors
        ):
            raise ValueError("a pair of factors may be crossed only once")
        if self.blank_value is not None and str(self.blank_value) in self.groups:
            raise ValueError("the blank value cannot also be one of the groups being compared")
        if self.concentration_column is not None and self.concentration_column in {
            self.group_column,
            *self.categorical_covariates,
            *self.numeric_covariates,
            *self.gradient_columns,
            *self.factor_columns,
        }:
            raise ValueError(
                "the concentration column says how much DNA a sample held, which is a property "
                "of the handling rather than of the community; it cannot also be a variable the "
                "community is compared against"
            )
        if self.gradient_columns:
            if self.design == "paired":
                raise ValueError(
                    "a gradient is tested between samples; a paired design removes anything "
                    "constant within a subject, which is where such a variable usually sits"
                )
            if len(set(self.gradient_columns)) != len(self.gradient_columns):
                raise ValueError("a gradient column may be named only once")
            clash = set(self.gradient_columns) & {
                self.group_column,
                *self.categorical_covariates,
                *self.numeric_covariates,
            }
            if clash:
                raise ValueError(
                    f"a column is either a gradient or part of the model it is tested against: "
                    f"{', '.join(sorted(clash))}"
                )
        return self

    categorical_covariates: list[str] = Field(
        default_factory=list,
        max_length=8,
        description=(
            "Metadata columns to adjust the taxon test for, as groups of samples: batch, sex, "
            "sequencing run. The separation and diversity tests are not adjusted."
        ),
    )
    numeric_covariates: list[str] = Field(
        default_factory=list,
        max_length=8,
        description="Metadata columns to adjust the taxon test for, as numbers: age, body mass",
    )
    blank_value: Label | None = Field(
        default=None,
        description=(
            "Value in the group column that marks a negative control. Those samples are left "
            "out of every comparison and used only to judge which taxa came from the kit."
        ),
    )
    blank_share_ratio: float = Field(
        default=2.0,
        gt=1,
        description=(
            "A taxon is suspected when it makes up at least this many times as large a share "
            "of a blank's reads as of a sample's"
        ),
    )
    blank_prevalence_score: float = Field(
        default=0.1,
        gt=0,
        lt=1,
        description=(
            "A taxon is also suspected when Fisher's test gives at most this for the "
            "hypothesis that it is no more prevalent in the blanks than in the samples"
        ),
    )
    concentration_column: str | None = Field(
        default=None,
        description=(
            "Metadata column holding each sample's DNA concentration before sequencing, in "
            "any unit, as a positive number. Given one, the run also judges contamination by "
            "how a taxon's share follows it, which needs no negative control."
        ),
    )
    frequency_score_below: float = Field(
        default=0.1,
        gt=0,
        lt=1,
        description=(
            "A taxon is suspected from the concentrations when the falling line fits its "
            "frequencies better than the flat one at this p-value or smaller"
        ),
    )
    test_interactions: bool = Field(
        default=False,
        description=(
            "For each factor column, also test whether the compared groups differ differently "
            "within its levels: the interaction of the two. Without this a factor is only "
            "asked how much it adds on its own."
        ),
    )
    aggregate_rank: Literal[
        "none", "domain", "phylum", "class", "order", "family", "genus", "species"
    ] = Field(
        default="none",
        description=(
            "Sum the table to this rank before anything is measured, where the taxon names "
            "are lineages. A taxon the reference could not name at the rank is summed with "
            "the others sharing its deepest known ancestor, never dropped and never pooled "
            "with every other unnamed taxon."
        ),
    )
    dispersion_space: Literal["positive", "with_negative"] = Field(
        default="positive",
        description=(
            "Which axes the distance to a group's centre is measured over. positive uses the "
            "real part alone; with_negative subtracts the imaginary part too, as Anderson "
            "(2006) defines the distance for a dissimilarity no real space holds."
        ),
    )
    taxon_test: Literal["clr", "bias_corrected", "monte_carlo"] = Field(
        default="clr",
        description=(
            "clr compares centred log-ratios, which removes the sampling fraction by dividing "
            "each sample by its own geometric mean. bias_corrected compares log counts with "
            "the difference in sampling fraction estimated across taxa and subtracted, which "
            "assumes most taxa did not change. monte_carlo repeats the clr comparison over "
            "compositions drawn from each sample's own counts, so a finding that rests on how "
            "few reads a taxon was seen in does not survive; it costs power at any depth. With "
            "covariates it fits the adjusted model inside every draw instead."
        ),
    )
    monte_carlo_draws: int = Field(
        default=128,
        ge=16,
        le=1000,
        description=(
            "Compositions drawn per sample for the monte_carlo test. More draws steady the "
            "answer and cost time in proportion."
        ),
    )
    factor_columns: list[str] = Field(
        default_factory=list,
        max_length=4,
        description=(
            "Further metadata columns to test as groupings: sequencing run, site, sex. Each is "
            "tested for what it adds to a model already holding the grouping being compared "
            "and any covariates, which is how to ask whether a batch explains more than the "
            "condition does."
        ),
    )
    cross_factors: list[str] = Field(
        default_factory=list,
        max_length=4,
        description=(
            "Pairs of factor columns to cross with each other, written 'first*second'. The "
            "pair is tested for whether one factor's effect on the community is the same at "
            "every level of the other, over and above what each adds on its own. Both names "
            "must be factor columns, so that each one's own effect is reported beside the "
            "crossing."
        ),
    )
    gradient_columns: list[str] = Field(
        default_factory=list,
        max_length=4,
        description=(
            "Numeric metadata columns to test against the community as quantities rather than "
            "groups: age, pH, time on treatment. Each is tested for what it adds to a model "
            "already holding the grouping and any covariates."
        ),
    )
    ordination_axes: int = Field(
        default=3, ge=2, le=10, description="Axes kept from the ordination of the distances"
    )
    post_hoc: bool = Field(
        default=True,
        description=(
            "With more than two groups, follow a significant taxon with a test of every pair of "
            "groups, corrected over the follow-up as a whole"
        ),
    )
    post_hoc_q: float = Field(
        default=0.05,
        gt=0,
        le=1,
        description="A taxon is followed up when its one-way q-value is below this",
    )
    seed: int = Field(
        default=0,
        ge=0,
        description="Seed for the permutations and the draws; same seed, same answer",
    )


class SampleDiversity(BaseModel):
    sample_id: str
    group: str
    read_depth: int
    observed_taxa: int
    shannon: float
    simpson: float
    evenness: float = Field(description="Shannon divided by the logarithm of observed taxa")


class DiversityComparison(BaseModel):
    metric: str
    unit: str = Field(
        default="sample", description="What one value in the test is: a sample or a subject"
    )
    test: str = Field(default="Welch t-test", description="The test the p-value comes from")
    group_means: dict[str, float] = Field(
        default_factory=dict, description="The mean in each group the run compares"
    )
    first_mean: float
    second_mean: float
    difference: float
    sphericity_epsilon: float | None = Field(
        default=None,
        description="Greenhouse-Geisser epsilon, for a repeated-measures comparison",
    )
    p_value: float = Field(description="Two-sided Welch test on the rarefied values")


class Ordination(BaseModel):
    method: str
    axes: list[str]
    explained_fraction: list[float]
    coordinates: dict[str, list[float]]
    negative_eigenvalue_fraction: float = Field(
        description="Share of the total absolute eigenvalue that is negative, as Bray-Curtis gives"
    )


class GroupSeparation(BaseModel):
    test: str
    pseudo_f: float
    p_value: float
    permutations: int
    r_squared: float = Field(description="Share of the dissimilarity explained by the grouping")


class GradientAssociation(BaseModel):
    column: str
    samples: int
    pseudo_f: float
    p_value: float
    permutations: int
    r_squared: float = Field(description="Share of the dissimilarity this variable adds")
    adjusted_for: list[str] = Field(
        default_factory=list, description="What was already in the model when it was tested"
    )
    spearman_with_first_axis: float = Field(
        description=(
            "Rank correlation with the first ordination axis. Descriptive, for reading the "
            "ordination; the test above is what carries the evidence."
        )
    )


class ConcentrationSuspect(BaseModel):
    taxon_id: str
    in_samples: int
    fitted_slope: float = Field(
        description="Slope of log10 frequency on log10 concentration; a contaminant's is near -1"
    )
    frequency_score: float = Field(
        description="F-test p for the falling line fitting no better than the flat one"
    )


class SuspectedContaminant(BaseModel):
    taxon_id: str
    sample_prevalence: float
    blank_prevalence: float
    sample_share: float = Field(description="Mean share of a sample's reads")
    blank_share: float = Field(description="Mean share of a blank's reads")
    share_ratio: float
    prevalence_score: float = Field(
        description="Fisher p for being no more prevalent in the blanks; small means suspect"
    )
    reported_elsewhere: bool = Field(
        default=False, description="Whether laboratories have also reported this genus in blanks"
    )


class ContaminationPoint(BaseModel):
    """One taxon on the blank screen, flagged or not, so the two can be seen apart."""

    taxon_id: str
    sample_share: float
    blank_share: float
    share_ratio: float
    prevalence_score: float
    suspect: bool = Field(
        description="This taxon was reported as a suspected contaminant, by whichever of the "
        "three screens the run asked for"
    )


class FactorAssociation(BaseModel):
    column: str
    levels: int
    samples: int
    pseudo_f: float
    p_value: float
    permutations: int
    r_squared: float = Field(description="Share of the dissimilarity this factor adds")
    adjusted_for: list[str] = Field(
        default_factory=list, description="What was already in the model when it was tested"
    )
    interaction_pseudo_f: float | None = Field(
        default=None,
        description=(
            "Pseudo-F for the compared groups differing differently within this factor's "
            "levels. None when interactions were not tested, or could not be estimated."
        ),
    )
    interaction_p_value: float | None = None
    interaction_r_squared: float | None = Field(
        default=None, description="Share of the dissimilarity the interaction adds"
    )


class RankSummary(BaseModel):
    rank: str
    taxa_before: int
    taxa_after: int
    unplaced_taxa: int = Field(description="Taxa the reference did not name at this rank")
    unplaced_reads: int
    unplaced_share: float = Field(description="Share of all the reads in those taxa")
    unplaced_groups: list[str] = Field(
        default_factory=list, description="What those taxa were summed into, by ancestor"
    )


class CrossedFactors(BaseModel):
    first: str
    second: str
    first_levels: int
    second_levels: int
    samples: int
    cells: int = Field(description="Combinations of the two factors that any sample sits in")
    filled_cells: int = Field(description="How many of those combinations hold a sample")
    smallest_cell: int = Field(description="Samples in the smallest combination that holds any")
    pseudo_f: float
    p_value: float
    permutations: int
    r_squared: float = Field(description="Share of the dissimilarity the interaction adds")
    adjusted_for: list[str] = Field(
        default_factory=list, description="What was already in the model when it was tested"
    )


class SampleSpread(BaseModel):
    """One sample's distance to the centre it was measured against."""

    sample_id: str
    group: str
    distance: float
    level: str | None = Field(
        default=None, description="The covariate level the distance was measured within, if any"
    )


class Dispersion(BaseModel):
    test: str
    pseudo_f: float
    p_value: float
    permutations: int
    group_spread: dict[str, float] = Field(
        description="Mean distance to its own group's centre, in each group"
    )
    negative_share: float = Field(
        default=0.0,
        description=(
            "Share of the dissimilarity sitting on axes with negative eigenvalues, which is "
            "the part no real space holds. Large here and the measurement depends on whether "
            "those axes were kept"
        ),
    )
    keeps_negative: bool = Field(
        default=False, description="Whether those axes were kept in the distance to the centre"
    )
    adjusted_for: list[str] = Field(
        default_factory=list,
        description=(
            "Categorical covariates the labels were drawn within. A covariate held by different "
            "shares of each group moves where samples sit, which a free permutation reads as "
            "spread: on generated cohorts with nothing planted and a covariate split 0.95 to "
            "0.05, the free test called a difference in 9 of 40 and drawing within it in 3"
        ),
    )
    samples: list[SampleSpread] = Field(
        default_factory=list,
        description="Each sample's own distance, so the spread can be drawn and not just quoted",
    )
    cell_centres: bool = Field(
        default=False,
        description=(
            "Whether the distance was measured to the centre of the sample's own group and "
            "covariate level rather than the group's. Needs at least three samples in every "
            "such cell; with both, the same cohorts were called in 2 of 40"
        ),
    )


class SeparationPair(BaseModel):
    """One pair of groups, tested after a significant overall separation."""

    first_group: str
    second_group: str
    pseudo_f: float
    r_squared: float
    p_value: float
    q_value: float = Field(description="Controlled over every pair in this follow-up together")


class WithinLevel(BaseModel):
    """The comparison rerun inside one level of a factor."""

    column: str
    level: str
    samples: int
    first_group_samples: int
    second_group_samples: int
    pseudo_f: float
    r_squared: float
    p_value: float
    q_value: float = Field(description="Controlled over the levels of this follow-up together")


class TaxonDifference(BaseModel):
    taxon_id: str
    prevalence: float
    mean_first: float = Field(description="Mean centred log-ratio value in the first group")
    mean_second: float
    difference: float = Field(description="First group minus second, in log2 units")
    effect_size: float = Field(description="Hedges' g of the named pair's log-ratio values")
    group_means: dict[str, float] = Field(
        default_factory=dict, description="The mean in each group the run compares"
    )
    statistic: float | None = Field(
        default=None, description="F from the one-way test, when more than two groups are compared"
    )
    explained_fraction: float | None = Field(
        default=None, description="Share of the taxon's variance lying between the groups"
    )
    sample_separation: float | None = Field(
        default=None,
        description=(
            "How far apart the groups sit measured in the samples' own spread (ALDEx2's "
            "effect size): one means a typical sample's distance apart. Unlike a p-value it "
            "does not grow with the cohort"
        ),
    )
    separation_low: float | None = Field(
        default=None,
        description=(
            "5th percentile of the separation across the Monte Carlo draws. With the 95th it "
            "says how much the number depends on the drawn composition and on the random "
            "pairing of samples, not how precisely the groups are separated in the population"
        ),
    )
    separation_high: float | None = Field(
        default=None, description="95th percentile of the separation across the draws"
    )
    explained_spread: float | None = Field(
        default=None,
        description=(
            "Standard deviation across the Monte Carlo draws of the share of variance lying "
            "between the groups: how much of this taxon's uncertainty is the depth it was "
            "read at, where more than two groups are compared"
        ),
    )
    draw_spread: float | None = Field(
        default=None,
        description=(
            "Standard deviation of the difference across the Monte Carlo draws, in log2 units: "
            "how much of this taxon's uncertainty is the depth it was read at"
        ),
    )
    sphericity_epsilon: float | None = Field(
        default=None,
        description=(
            "Greenhouse-Geisser epsilon, when conditions measured in the same subjects are "
            "compared: 1 where the differences between conditions vary alike, lower where "
            "they do not and the degrees of freedom were cut for it"
        ),
    )
    trend_p_value: float | None = Field(
        default=None,
        description=(
            "Whether the taxon moves steadily along the order the conditions were measured in, "
            "where the run said that order is meaningful. Present only then"
        ),
    )
    trend_fraction: float | None = Field(
        default=None,
        description=(
            "Share of the difference between the conditions that a straight line along their "
            "order accounts for"
        ),
    )
    beyond_trend_p_value: float | None = Field(
        default=None,
        description="Whether the conditions differ by more than that straight line",
    )
    carry_over_p_value: float | None = Field(
        default=None,
        description=(
            "Whether what the period before left behind accounts for anything in this taxon, "
            "in a crossover. Present only where the run named the periods"
        ),
    )
    carry_over_fraction: float | None = Field(
        default=None,
        description=(
            "Share of what is left after the subjects that the preceding condition accounts for"
        ),
    )
    p_value: float
    q_value: float
    reported_contaminant: bool = Field(
        default=False,
        description="Whether laboratories have reported this genus in blank controls",
    )
    suspected_from_concentration: bool = Field(
        default=False,
        description="Whether the taxon's frequency falls with the sample's DNA concentration",
    )
    suspected_from_blanks: bool = Field(
        default=False,
        description="Whether this study's own blanks make the taxon doubtful",
    )


class DiversityPair(BaseModel):
    metric: str
    first_group: str
    second_group: str
    first_mean: float
    second_mean: float
    difference: float
    p_value: float
    q_value: float = Field(
        description="Controlled over every measure and pair in this follow-up together"
    )


class PairwiseDifference(BaseModel):
    taxon_id: str
    first_group: str
    second_group: str
    mean_first: float
    mean_second: float
    difference: float = Field(description="First group minus second, in log2 units")
    effect_size: float = Field(description="Hedges' g of this pair")
    p_value: float
    q_value: float = Field(
        description="Controlled over every pair and taxon in this follow-up together"
    )


class SampleComposition(BaseModel):
    sample_id: str
    group: str
    shares: list[float] = Field(
        description="One share per named taxon, in the block's order, and the rest last"
    )


class CompositionBlock(BaseModel):
    taxa: list[str] = Field(description="The commonest taxa, by their mean share of a sample")
    depth: int = Field(description="Reads per sample the shares were read at")
    samples_shown: int
    samples: list[SampleComposition]

    @property
    def thinned(self) -> bool:
        """True when some samples were left out."""
        return len(self.samples) < self.samples_shown


class MicrobiomeResult(BaseModel):
    groups: list[str] = Field(default_factory=list, description="The groups the run compared")
    sample_count: int
    subject_count: int = Field(
        default=0, description="Distinct subjects, which equals the sample count when none is named"
    )
    design: str = Field(
        default="between", description="between groups of subjects, or each subject with itself"
    )
    analysis_unit: str = Field(
        default="sample", description="The unit of the diversity and taxon tests"
    )
    excluded_samples: int
    taxon_count: int
    tested_taxa: int
    rarefaction_depth: int
    diversity: list[SampleDiversity]
    diversity_comparisons: list[DiversityComparison]
    ordination: Ordination
    composition: CompositionBlock | None = Field(
        default=None,
        description="What each sample is made of, at the rarefaction depth, commonest taxa first",
    )
    taxon_test: str = Field(default="clr", description="Which comparison the taxon table came from")
    monte_carlo_draws: int | None = Field(
        default=None,
        description="Compositions drawn per sample, when the Monte Carlo test was used",
    )
    sampling_fraction_shift: float | None = Field(
        default=None,
        description=(
            "log2 difference between the two groups' sampling fractions, estimated and "
            "removed by the bias-corrected test. None when that test was not used."
        ),
    )
    sampling_fraction_spread: float | None = Field(
        default=None,
        description=(
            "log2 distance between the largest and smallest per-sample sampling fraction, "
            "where the bias-corrected test carried one per sample because the design has "
            "covariates or more than two groups. None otherwise."
        ),
    )
    sampling_fraction_by_sample: dict[str, float] = Field(
        default_factory=dict,
        description=(
            "Each unit's own sampling fraction in log2, where the test carried one per sample. "
            "Keyed by sample, or by subject where a subject's samples were pooled."
        ),
    )
    concentration_column: str | None = Field(
        default=None, description="Metadata column the frequency method read, when it ran"
    )
    concentration_suspects: list[ConcentrationSuspect] = Field(
        default_factory=list,
        description=(
            "Taxa whose frequency falls with the DNA concentration, up to a cap. Reported, never "
            "removed. Where the cap cut the list, `concentration_suspect_count` is larger than "
            "its length."
        ),
    )
    concentration_suspect_count: int = Field(
        default=0,
        description="Taxa the concentrations made doubtful, before the reported list was capped",
    )
    blank_count: int = Field(default=0, description="Negative controls the run was given")
    contamination_screen: list[ContaminationPoint] = Field(
        default_factory=list,
        description=(
            "Every taxon the blanks were able to score, flagged or not, up to a cap. The flagged "
            "ones alone say nothing about how well the screen separates them from the rest."
        ),
    )
    suspected_contaminants: list[SuspectedContaminant] = Field(
        default_factory=list,
        description=(
            "Taxa the blanks make doubtful, most doubtful first, up to a cap. Reported, never "
            "removed by the run. Where the cap cut the list, `suspected_contaminant_count` is "
            "larger than its length."
        ),
    )
    suspected_contaminant_count: int = Field(
        default=0,
        description="Taxa the blanks made doubtful, before the reported list was capped",
    )
    separation: GroupSeparation
    gradients: list[GradientAssociation] = Field(
        default_factory=list,
        description="Continuous variables tested against the community, one at a time",
    )
    within_levels: list[WithinLevel] = Field(
        default_factory=list,
        description=(
            "The comparison run again inside each level of a factor whose interaction says "
            "the groups do not differ in the same way across it."
        ),
    )
    rank_summary: RankSummary | None = Field(
        default=None, description="Set when the table was summed to a rank before measuring"
    )
    crossed_factors: list[CrossedFactors] = Field(
        default_factory=list,
        description="Pairs of factors tested for acting on the community independently",
    )
    factors: list[FactorAssociation] = Field(
        default_factory=list,
        description="Further groupings tested against the community, one at a time",
    )
    differences: list[TaxonDifference]
    pairwise: list[PairwiseDifference] = Field(
        default_factory=list,
        description=(
            "Which groups differ, for the taxa the one-way test found. Empty when two groups "
            "were compared, since the comparison is then the pair itself."
        ),
    )
    pairwise_taxa: int = Field(default=0, description="Taxa the follow-up was run on")
    diversity_pairwise: list[DiversityPair] = Field(
        default_factory=list,
        description="Which groups differ in a diversity measure the one-way test found",
    )
    dispersion: Dispersion | None = Field(
        default=None,
        description="The spread comparison, or None where there were too many samples to run it",
    )
    separation_pairwise: list[SeparationPair] = Field(
        default_factory=list,
        description="Which pairs of groups separate, when the separation over all of them does",
    )
    adjusted_for: list[str] = Field(
        default_factory=list, description="Covariates the taxon test accounted for"
    )
    methods: list[str]
    warnings: list[str]
    limitations: list[str]
