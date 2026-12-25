"""The microbiome run: diversity, ordination, group separation and differential abundance."""

from collections.abc import Mapping, Sequence
from typing import Any, ClassVar

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from pydantic import BaseModel
from scipy import stats
from scipy.stats import spearmanr

from nexus.core.errors import InvalidInputError
from nexus.core.text import no_such_column
from nexus.datasets.expression import load_expression
from nexus.datasets.manifest import DatasetManifest, Modality
from nexus.datasets.taxonomy import aggregate
from nexus.engines.base import EngineConfig, EngineInputs, EngineOutput
from nexus.engines.linearmodel import design_matrix, effect_table
from nexus.engines.microbiome.analysis import (
    EXHAUSTIVE_PAIRS,
    LEAST_IN_A_CELL,
    added_term,
    bias_corrected,
    bias_corrected_model,
    bias_corrected_one_way,
    bray_curtis,
    carry_over_confounding,
    centred_log_ratio,
    composition,
    concentration_contamination,
    contamination,
    crossover,
    dispersion,
    evenness,
    gradient_permanova,
    log_counts,
    monte_carlo_clr,
    monte_carlo_model,
    monte_carlo_one_way,
    monte_carlo_pairwise,
    observed,
    one_way,
    paired,
    paired_difference,
    pairwise,
    partial_permanova,
    permanova,
    proportions,
    rarefy,
    repeated_measures,
    shannon,
    simpson,
    stratum_imbalance,
    welch,
)
from nexus.engines.microbiome.contaminants import SOURCE, is_reported_contaminant
from nexus.engines.microbiome.schemas import (
    CompositionBlock,
    ConcentrationSuspect,
    ContaminationPoint,
    CrossedFactors,
    Dispersion,
    DiversityComparison,
    DiversityPair,
    FactorAssociation,
    GradientAssociation,
    GroupSeparation,
    MicrobiomeConfig,
    MicrobiomeResult,
    Ordination,
    PairwiseDifference,
    RankSummary,
    SampleComposition,
    SampleDiversity,
    SampleSpread,
    SeparationPair,
    SuspectedContaminant,
    TaxonDifference,
    WithinLevel,
)
from nexus.engines.ordination import principal_coordinates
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

_REPORTED_ROWS = 50
_TANGLED_SEQUENCES = 0.6
_TANGLED_COVARIATE = 0.7
"""Above this share of a condition explained by what came before it, the sequences are too
tangled to read much from: a rotation of one order measures 0.82, and sequences drawn per
subject 0.12 to 0.43."""
_SIGNIFICANT = 0.05
# A follow-up over every pair of groups grows with the taxa it covers, so it is capped.
_FOLLOWED_TAXA = 200
# Each pair of groups costs a PERMANOVA of its own, so the follow-up stops being worth its time
# once there are many groups. Six groups make fifteen pairs.
_FOLLOWED_PAIRS = 15
# The spread comparison decomposes a samples-by-samples matrix, which grows as the cube of the
# sample count. Past this it is skipped rather than made to wait.
_DISPERSION_LIMIT = 1500
_LARGE_NEGATIVE_EIGENVALUES = 0.1
# Doubtful taxa named in the result. More than this and the list is the report; the count of all
# of them is carried beside it either way.
_REPORTED_CONTAMINANTS = 50
# Share of the scored taxa the blanks may doubt before the screen is saying more about the blanks
# than about the kit.
_SCREEN_DOUBTS_TOO_MUCH = 0.25
# Groups of unplaced taxa named in the result. More than this and the list is the report.
_REPORTED_UNPLACED = 25
# Fewer samples than this in a group inside one level, and the comparison there says nothing.
_MIN_LEVEL_SAMPLES = 3
# One group's median depth over the other's, past which rare taxa start to differ for that reason
# alone: measured on real data, false findings turn up in 6% of runs at 1.28 and 16% at 1.45.
_UNEVEN_DEPTH = 1.25
# Subjects measured in every group that a paired comparison needs before it will run.
_MINIMUM_PAIRS = 3
LIMITATIONS = [
    "Counts are compositional: they measure proportions, not absolute abundance. A taxon can "
    "appear to fall only because another one rose.",
    "The bias-corrected taxon test assumes most taxa did not change, which is what lets one "
    "number stand for the difference in sampling fraction. Where most of them did change, it "
    "loses the real ones rather than inventing new ones, and nothing in the counts can say "
    "which case you are in: a disagreement between the two taxon tests is worth taking "
    "seriously rather than resolving by preference.",
    "Removing the sampling fraction is not a cure for compositionality. On generated cohorts "
    "where three taxa holding a quarter of the reads were raised sixfold in one group of "
    "four, the bias-corrected test called 11 to 14 taxa that had not changed, as the centred "
    "log-ratio test did: the median estimate of the scale undershot the true one by about "
    "0.15 in log2, which is small and still larger than the spread of twenty samples.",
    "The Monte Carlo taxon test draws each sample's composition from the counts it gave, so "
    "it only propagates the uncertainty of the reads. It cannot see a taxon the primers do not "
    "amplify, a batch that ran differently, or the error of the taxonomy. It is also distinctly "
    "less powerful: on generated cohorts at 150-400 reads a sample it recovered 17 of 60 "
    "planted differences where the plain centred log-ratio test recovered 41, and the draws "
    "that cost it those findings are the honest ones.",
    "The separation reported beside each taxon of a Monte Carlo test carries a span from the "
    "draws, and that span is not a confidence interval. With samples paired at random across "
    "the groups, as ALDEx2 pairs them, it holds the randomness of that pairing as well as the "
    "uncertainty of the drawn composition; pairing every sample with every other leaves the "
    "composition alone in it, and halves it. Read it as how firm the number is, not as where "
    "the population's separation lies.",
    "The centred log-ratio replaces zeros with half a read, which is a choice, not a "
    "measurement. Taxa that are absent from most samples are affected by it most.",
    "Rarefaction throws reads away and adds its own randomness, so alpha diversity changes a "
    "little between seeds. It is used because diversity measured at unequal depths is not "
    "comparable.",
    "Bray-Curtis is not a Euclidean distance, so the ordination cannot represent it exactly; "
    "the share of negative eigenvalues says how badly.",
    "PERMANOVA tests whether groups differ in composition or in spread. The spread comparison "
    "beside it says which: a separation with no difference in spread is about composition, and "
    "one with a difference in spread may be about either. Neither says what caused it.",
    "Taxa are whatever the table calls them. Nothing here checks a taxonomy or a reference "
    "database. A genus marked as seen in blanks is one other laboratories have found in theirs; "
    "that neither shows it is a contaminant here nor clears a genus that is not marked.",
    "Nothing here is evidence that a difference in composition causes anything.",
    "Without a subject column every sample counts as independent evidence. A study with several "
    "samples from one subject has to name the subject column, or the p-values here are too small.",
    "A paired comparison asks whether each subject changed, which is a different question from "
    "whether two populations differ. It says nothing about subjects who were read once, it cannot "
    "separate the change from anything else that happened between the two measurements, such as "
    "the time between them or the order they were taken in, and with a crossover it assumes "
    "nothing carried over from the first condition into the second.",
    "Over more than two conditions the repeated-measures test asks only whether the conditions "
    "differ at all, and the follow-up says which pairs. The order they were measured in is used "
    "only where the run says the groups are named in that order, and a carry-over from one "
    "condition into the next is modelled only where the run names the period each sample "
    "belongs to.",
]
_CROSSOVER_LIMITATION = (
    "The conditions are compared with what the period before left behind held constant, which "
    "needs the subjects to have taken them in different orders. Only the condition immediately "
    "before is carried: an effect that lasts two periods, or one that depends on the condition "
    "it is carried into, is not modelled. Ignoring the carry-over altogether pulls the condition "
    "effect towards nothing, measured at a fifth of a planted effect where the carry-over was "
    "four fifths its size."
)
_TWO_PERIOD_LIMITATION = (
    "The conditions are compared with what the two periods before left behind held constant. "
    "An effect lasting longer than that, or one that depends on the condition it is carried "
    "into, is still not modelled: a term per ordered pair of conditions leaves the design "
    "short of full rank, and where the carry-over does depend on where it lands this "
    "overstates the condition by six to eight per cent on generated cohorts. Holding two "
    "periods costs precision where only one lingers: "
    "on generated cohorts of ten subjects over four conditions the condition effect's spread "
    "went from 0.20 to 0.24."
)


def _comparison(
    metric: str,
    values: pd.Series,
    groups: pd.Series,
    levels: Sequence[str],
    unit: str = "sample",
) -> DiversityComparison:
    """Welch for two groups, one-way ANOVA for more."""
    first, second = levels[0], levels[1]
    per_group = {name: values[groups == name].to_numpy(dtype=float) for name in levels}
    left, right = per_group[first], per_group[second]
    if len(levels) == 2:
        name, p_value = "Welch t-test", float(stats.ttest_ind(left, right, equal_var=False).pvalue)
    else:
        name = f"one-way analysis of variance over {len(levels)} groups"
        p_value = float(stats.f_oneway(*per_group.values()).pvalue)
    return DiversityComparison(
        metric=metric,
        unit=unit,
        test=name,
        group_means={group: float(sample.mean()) for group, sample in per_group.items()},
        first_mean=float(left.mean()),
        second_mean=float(right.mean()),
        difference=float(left.mean() - right.mean()),
        p_value=p_value,
    )


def _subjects(
    config: MicrobiomeConfig,
    metadata: pd.DataFrame,
    samples: pd.Index,
    groups: pd.Series,
    paired: bool = False,
) -> pd.Series | None:
    """None when the samples count as independent."""
    if config.subject_column is None:
        return None
    if config.subject_column not in metadata.columns:
        raise InvalidInputError(no_such_column(config.subject_column, metadata.columns))
    subjects = metadata[config.subject_column].astype("string").reindex(samples)
    blank = [str(sample) for sample in samples if not str(subjects[sample]).strip()]
    if blank:
        raise InvalidInputError(
            f"{many(len(blank), 'sample')} {agree(len(blank), 'names', 'name')} no subject in "
            f"{config.subject_column!r}, so they cannot be "
            "grouped by subject"
        )
    crossing = [
        str(subject)
        for subject, labels in groups.groupby(subjects).unique().items()
        if len(labels) > 1
    ]
    if crossing and not paired:
        raise InvalidInputError(
            f"{many(len(crossing), 'subject')} {agree(len(crossing), 'has', 'have')} samples in "
            "more than one group, for example "
            f"{', '.join(crossing[:3])}. Set design to 'paired' to compare each subject with "
            "itself, or give a subject column in which every subject sits in one group."
        )
    if paired:
        complete = int(subjects.nunique())
        if complete < _MINIMUM_PAIRS:
            raise InvalidInputError(
                f"{many(complete, 'subject')} {agree(complete, 'appears', 'appear')} in every "
                f"group; at least {_MINIMUM_PAIRS} are needed "
                "for a paired comparison"
            )
        return subjects
    for name in config.groups:
        present = int(subjects[groups == name].nunique())
        if present < 3:
            raise InvalidInputError(
                f"Group {name!r} has {present} subjects; at least 3 are needed when the subject "
                "is the unit of the comparison"
            )
    return subjects


def _per_subject(values: pd.DataFrame, subjects: pd.Series) -> pd.DataFrame:
    """Average each subject's samples, so everyone counts once."""
    return values.groupby(subjects.reindex(values.index), observed=True).mean()


def _covariate_design(
    config: MicrobiomeConfig,
    metadata: pd.DataFrame,
    units: pd.Index,
    unit_groups: pd.Series,
    subjects: pd.Series | None,
) -> pd.DataFrame:
    """Intercept, group as 0/1, then the covariates. A covariate that changes within a subject is
    refused.
    """
    names = [*config.categorical_covariates, *config.numeric_covariates]
    if subjects is None:
        values = metadata.loc[units, names]
    else:
        grouped = metadata.loc[subjects.index, names].groupby(subjects.to_numpy(), sort=False)
        if (grouped.nunique() > 1).to_numpy().any():
            raise InvalidInputError(
                "A covariate differs between repeated samples of one subject, so it cannot be used"
            )
        values = grouped.first().loc[units]
    label = pd.Series(
        (unit_groups.loc[units] == config.groups[0]).astype(float), index=units, name="label"
    )
    return design_matrix(
        label,
        values.set_axis(units),
        config.categorical_covariates,
        config.numeric_covariates,
        unit="subjects" if subjects is not None else "samples",
    )


def _gradients(
    config: MicrobiomeConfig,
    metadata: pd.DataFrame,
    samples: pd.Index,
    distances: NDArray[np.float64],
    coordinates: NDArray[np.float64],
    codes: NDArray[np.int64],
    covariate_columns: NDArray[np.float64] | None,
    blocks: NDArray[np.int64] | None,
) -> list[GradientAssociation]:
    """Test each quantity with the grouping already in the model. The rank correlation is only there
    to show direction.
    """
    if not config.gradient_columns:
        return []
    indicator = np.eye(len(np.unique(codes)))[np.searchsorted(np.unique(codes), codes)]
    parts = [indicator] if covariate_columns is None else [covariate_columns, indicator]
    nuisance = np.column_stack(parts)
    found = []
    for column in config.gradient_columns:
        if column not in metadata.columns:
            raise InvalidInputError(
                no_such_column(column, metadata.columns, purpose="to test as a gradient")
            )
        values = pd.to_numeric(metadata.loc[samples, column], errors="coerce")
        if values.isna().any():
            raise InvalidInputError(
                f"{column!r} is missing or not a number for "
                f"{int(values.isna().sum())} of {len(values)} samples, so it cannot be tested "
                "as a quantity"
            )
        if float(values.std()) == 0:
            raise InvalidInputError(f"{column!r} is the same for every sample")
        numbers = values.to_numpy(dtype=float)
        pseudo_f, p_value, share = gradient_permanova(
            distances, numbers, nuisance, config.permutations, config.seed, blocks
        )
        correlation = float(spearmanr(numbers, coordinates[:, 0]).statistic)
        found.append(
            GradientAssociation(
                column=column,
                samples=len(numbers),
                pseudo_f=pseudo_f,
                p_value=p_value,
                permutations=config.permutations,
                r_squared=share,
                adjusted_for=[
                    config.group_column,
                    *config.categorical_covariates,
                    *config.numeric_covariates,
                ],
                spearman_with_first_axis=correlation,
            )
        )
    return found


def _contaminant_lines(parsed: MicrobiomeResult) -> list[str]:
    if not parsed.suspected_contaminants:
        return []
    return [
        "## What the blanks hold",
        "",
        f"{many(parsed.blank_count, 'negative control')} "
        f"{agree(parsed.blank_count, 'was', 'were')} read, and "
        f"{many(parsed.suspected_contaminant_count, 'taxon', 'taxa')} came out doubtful"
        + (
            f", the {len(parsed.suspected_contaminants)} most doubtful of them below."
            if len(parsed.suspected_contaminants) < parsed.suspected_contaminant_count
            else "."
        )
        + " A taxon is listed when it makes up "
        "a larger share of a blank's reads than of a sample's, or when it is present in more "
        "of the blanks than of the samples. Nothing here was removed from the comparison: a "
        "low-biomass community really can share taxa with the kit, and which is which is a "
        "judgement about the study rather than a calculation.",
        "",
        *table(
            [
                "Taxon",
                "In samples",
                "In blanks",
                "Share of a sample",
                "Share of a blank",
                "Ratio",
                "Prevalence p",
                "Reported elsewhere",
            ],
            [
                [
                    escape(item.taxon_id),
                    f"{item.sample_prevalence:.0%}",
                    f"{item.blank_prevalence:.0%}",
                    f"{item.sample_share:.2%}",
                    f"{item.blank_share:.2%}",
                    number(item.share_ratio, 1),
                    number(item.prevalence_score),
                    "yes" if item.reported_elsewhere else "no",
                ]
                for item in parsed.suspected_contaminants
            ],
        ),
        "",
    ]


def _concentration_lines(parsed: MicrobiomeResult) -> list[str]:
    if not parsed.concentration_suspects:
        return []
    column = escape(str(parsed.concentration_column))
    return [
        "## What the DNA concentrations say",
        "",
        f"Each taxon's share of the reads was fitted against {column}, on logarithmic axes, "
        "twice: once as a line falling with slope -1, which is what a fixed quantity of kit DNA "
        "does as the sample's own DNA grows around it, and once as a flat line, which is what a "
        "taxon that was really in the sample does. The p-value is for the falling line fitting "
        "no better than the flat one, so a small value is the evidence for contamination. This "
        "asks nothing of the blanks, and it can see a taxon that reached every sample, which the "
        "blanks cannot. Nothing here was removed from the comparison."
        + (
            f" {many(parsed.concentration_suspect_count, 'taxon', 'taxa')} came out doubtful, the "
            f"{len(parsed.concentration_suspects)} most doubtful of them below."
            if len(parsed.concentration_suspects) < parsed.concentration_suspect_count
            else ""
        ),
        "",
        *table(
            ["Taxon", "In samples", "Fitted slope", "p"],
            [
                [
                    escape(item.taxon_id),
                    str(item.in_samples),
                    number(item.fitted_slope, 2),
                    number(item.frequency_score),
                ]
                for item in parsed.concentration_suspects
            ],
        ),
        "",
    ]


def _within_level_lines(parsed: MicrobiomeResult) -> list[str]:
    if not parsed.within_levels:
        return []
    columns = sorted({item.column for item in parsed.within_levels})
    named = ", ".join(escape(column) for column in columns)
    return [
        "## The comparison inside each level",
        "",
        f"The interaction says the compared groups differ differently across {named}, so the "
        "comparison was run again inside each level, on those samples alone. A level with "
        f"fewer than {_MIN_LEVEL_SAMPLES} samples in either group is left out, because a test "
        "there would answer nothing. The false discovery rate is controlled over these levels "
        "together, not with the comparison that led here.",
        "",
        *table(
            ["Factor", "Level", "Samples", "First", "Second", "pseudo-F", "R squared", "p", "q"],
            [
                [
                    escape(item.column),
                    escape(item.level),
                    str(item.samples),
                    str(item.first_group_samples),
                    str(item.second_group_samples),
                    number(item.pseudo_f, 2),
                    number(item.r_squared, 3),
                    number(item.p_value),
                    number(item.q_value),
                ]
                for item in parsed.within_levels
            ],
        ),
        "",
    ]


def _gradient_lines(parsed: MicrobiomeResult) -> list[str]:
    if not parsed.gradients:
        return []
    adjusted = ", ".join(parsed.gradients[0].adjusted_for)
    return [
        "## Along a measured quantity",
        "",
        f"Each variable is tested for what it adds to a model already holding {adjusted}, by "
        "PERMANOVA on the same dissimilarity, permuting what the rest of the model leaves "
        "behind. A share is of the whole dissimilarity, not of what the grouping left.",
        "",
        *table(
            ["Variable", "Samples", "pseudo-F", "p", "Share", "Rank correlation with PCo1"],
            [
                [
                    escape(item.column),
                    str(item.samples),
                    number(item.pseudo_f, 2),
                    number(item.p_value),
                    number(item.r_squared, 3),
                    number(item.spearman_with_first_axis, 2),
                ]
                for item in parsed.gradients
            ],
        ),
        "",
        "A correlation here says where a variable runs on the ordination, not that it explains "
        "it: the axes are drawn from the dissimilarity, not fitted to these variables.",
        "",
    ]


# Enough to see where the cloud of ordinary taxa sits without carrying a whole table of them.
_SCREENED_TAXA = 2_000


def _screen_points(
    scores: pd.DataFrame, flagged: pd.Index, cap: int = _SCREENED_TAXA
) -> list[ContaminationPoint]:
    """Every taxon the blanks scored, most doubtful first, so a reader can see the separation."""
    ordered = scores.sort_values("share_ratio", ascending=False).head(cap)
    return [
        ContaminationPoint(
            taxon_id=str(taxon),
            sample_share=float(row["sample_share"]),
            blank_share=float(row["blank_share"]),
            share_ratio=float(row["share_ratio"]),
            prevalence_score=float(row["prevalence_score"]),
            suspect=taxon in flagged,
        )
        for taxon, row in ordered.iterrows()
    ]


def _suspected(
    config: MicrobiomeConfig, counts: pd.DataFrame, blanks: pd.DataFrame
) -> tuple[list[SuspectedContaminant], list[ContaminationPoint]]:
    """Most doubtful first. Nothing is removed."""
    scores = contamination(counts, blanks)
    suspect = scores[
        (scores["share_ratio"] >= config.blank_share_ratio)
        | (scores["prevalence_score"] <= config.blank_prevalence_score)
    ]
    named = [
        SuspectedContaminant(
            taxon_id=str(taxon),
            sample_prevalence=float(row["sample_prevalence"]),
            blank_prevalence=float(row["blank_prevalence"]),
            sample_share=float(row["sample_share"]),
            blank_share=float(row["blank_share"]),
            share_ratio=float(row["share_ratio"]),
            prevalence_score=float(row["prevalence_score"]),
            reported_elsewhere=is_reported_contaminant(str(taxon)),
        )
        for taxon, row in suspect.sort_values("share_ratio", ascending=False).iterrows()
    ]
    return named, _screen_points(scores, suspect.index)


def _concentration_suspects(
    config: MicrobiomeConfig, metadata: pd.DataFrame, counts: pd.DataFrame
) -> list[ConcentrationSuspect]:
    """Taxa whose share falls as the DNA concentration rises. Flagged, not removed."""
    column = config.concentration_column
    if column is None:
        return []
    if column not in metadata.columns:
        raise InvalidInputError(no_such_column(column, metadata.columns))
    values = pd.to_numeric(metadata.loc[counts.index, column], errors="coerce")
    if values.isna().any():
        raise InvalidInputError(
            f"{many(int(values.isna().sum()), 'sample')} "
            f"{agree(int(values.isna().sum()), 'has', 'have')} no number in {column!r}. A DNA "
            "concentration is needed for every sample the method is run on."
        )
    if (values <= 0).any():
        raise InvalidInputError(
            f"{int((values <= 0).sum())} samples have a concentration of zero or less in "
            f"{column!r}. The method takes the logarithm of the concentration, so every value "
            "must be above zero; a sample read as zero was below the instrument's limit rather "
            "than free of DNA, and the limit itself is the honest stand-in."
        )
    scores = concentration_contamination(counts, values)
    suspect = scores[scores["frequency_score"] <= config.frequency_score_below]
    return [
        ConcentrationSuspect(
            taxon_id=str(taxon),
            in_samples=int(row["in_samples"]),
            fitted_slope=float(row["fitted_slope"]),
            frequency_score=float(row["frequency_score"]),
        )
        for taxon, row in suspect.sort_values("frequency_score").iterrows()
    ]


def _factors(
    config: MicrobiomeConfig,
    metadata: pd.DataFrame,
    samples: pd.Index,
    distances: NDArray[np.float64],
    codes: NDArray[np.int64],
    covariate_columns: NDArray[np.float64] | None,
    blocks: NDArray[np.int64] | None,
) -> list[FactorAssociation]:
    """What each extra grouping adds beside the main comparison, tested one at a time."""
    if not config.factor_columns:
        return []
    indicator = np.eye(len(np.unique(codes)))[np.searchsorted(np.unique(codes), codes)]
    parts = [indicator] if covariate_columns is None else [covariate_columns, indicator]
    nuisance = np.column_stack(parts)
    found = []
    for column in config.factor_columns:
        if column not in metadata.columns:
            raise InvalidInputError(
                no_such_column(column, metadata.columns, purpose="to test as a factor")
            )
        values = metadata.loc[samples, column].astype(str)
        levels = sorted(values.unique())
        if len(levels) < 2:
            raise InvalidInputError(f"{column!r} has one level, so there is nothing to compare")
        if len(levels) == len(values):
            raise InvalidInputError(
                f"{column!r} has a different value for every sample, so it is an identifier "
                "rather than a grouping"
            )
        design = np.eye(len(levels))[[levels.index(value) for value in values]]
        pseudo_f, p_value, share = added_term(
            distances,
            design,
            nuisance,
            degrees=len(levels) - 1,
            permutations=config.permutations,
            seed=config.seed,
            blocks=blocks,
        )
        crossed_f = crossed_p = crossed_share = None
        if config.test_interactions:
            # Every group column times every factor column. Degrees of freedom by rank, since the
            # design may not be fully crossed.
            main = np.column_stack([nuisance, design])
            products = np.column_stack(
                [
                    indicator[:, first] * design[:, second]
                    for first in range(indicator.shape[1])
                    for second in range(design.shape[1])
                ]
            )
            degrees = int(np.linalg.matrix_rank(np.column_stack([main, products]))) - int(
                np.linalg.matrix_rank(main)
            )
            if degrees > 0:
                crossed_f, crossed_p, crossed_share = added_term(
                    distances,
                    products,
                    main,
                    degrees=degrees,
                    permutations=config.permutations,
                    seed=config.seed,
                    blocks=blocks,
                )
        found.append(
            FactorAssociation(
                column=column,
                levels=len(levels),
                samples=len(values),
                pseudo_f=pseudo_f,
                p_value=p_value,
                permutations=config.permutations,
                r_squared=share,
                adjusted_for=[
                    config.group_column,
                    *config.categorical_covariates,
                    *config.numeric_covariates,
                ],
                interaction_pseudo_f=crossed_f,
                interaction_p_value=crossed_p,
                interaction_r_squared=crossed_share,
            )
        )
    return found


def _design_of(values: "pd.Series[Any]") -> tuple[NDArray[np.float64], list[str]]:
    """One column per level."""
    levels = sorted(values.unique())
    return np.eye(len(levels))[[levels.index(value) for value in values]], levels


def _crossed(
    config: MicrobiomeConfig,
    metadata: pd.DataFrame,
    samples: pd.Index,
    distances: NDArray[np.float64],
    codes: NDArray[np.int64],
    covariate_columns: NDArray[np.float64] | None,
    blocks: NDArray[np.int64] | None,
) -> list[CrossedFactors]:
    """Do two factors interact? Tested on top of the comparison, the covariates and both main
    effects.
    """
    if not config.cross_factors:
        return []
    indicator = np.eye(len(np.unique(codes)))[np.searchsorted(np.unique(codes), codes)]
    base = [indicator] if covariate_columns is None else [covariate_columns, indicator]
    found = []
    for pair in config.cross_factors:
        first, second = (name.strip() for name in pair.split("*"))
        for column in (first, second):
            if column not in metadata.columns:
                raise InvalidInputError(
                    no_such_column(column, metadata.columns, purpose="to cross")
                )
        left_values = metadata.loc[samples, first].astype(str)
        right_values = metadata.loc[samples, second].astype(str)
        left, left_levels = _design_of(left_values)
        right, right_levels = _design_of(right_values)
        if len(left_levels) < 2 or len(right_levels) < 2:
            raise InvalidInputError(
                f"{pair!r} cannot be crossed: a factor with one level has nothing to interact with"
            )
        cells = pd.crosstab(left_values, right_values)
        filled = int((cells.to_numpy() > 0).sum())
        main = np.column_stack([*base, left, right])
        products = np.column_stack(
            [
                left[:, one] * right[:, other]
                for one in range(left.shape[1])
                for other in range(right.shape[1])
            ]
        )
        # Counted by rank rather than by (a-1)(b-1): a design with an empty cell, or one whose
        # factors are partly confounded with the comparison, adds fewer than the formula says.
        degrees = int(np.linalg.matrix_rank(np.column_stack([main, products]))) - int(
            np.linalg.matrix_rank(main)
        )
        if degrees <= 0:
            raise InvalidInputError(
                f"{pair!r} adds nothing to cross: every combination of the two is already "
                "described by the factors on their own, which happens when they vary together"
            )
        pseudo_f, p_value, share = added_term(
            distances,
            products,
            main,
            degrees=degrees,
            permutations=config.permutations,
            seed=config.seed,
            blocks=blocks,
        )
        found.append(
            CrossedFactors(
                first=first,
                second=second,
                first_levels=len(left_levels),
                second_levels=len(right_levels),
                samples=len(left_values),
                cells=len(left_levels) * len(right_levels),
                filled_cells=filled,
                smallest_cell=int(cells.to_numpy()[cells.to_numpy() > 0].min()),
                pseudo_f=pseudo_f,
                p_value=p_value,
                permutations=config.permutations,
                r_squared=share,
                adjusted_for=[
                    config.group_column,
                    *config.categorical_covariates,
                    *config.numeric_covariates,
                    first,
                    second,
                ],
            )
        )
    return found


def _rank_lines(parsed: MicrobiomeResult) -> list[str]:
    summary = parsed.rank_summary
    if summary is None:
        return []
    placed = [
        f"## Summed to {summary.rank}",
        "",
        f"The {summary.taxa_before} taxa in the table were summed to {summary.taxa_after} "
        f"{summary.rank} groups by the lineages their names carry. Everything below is a "
        f"measurement of those groups, not of the taxa the table held.",
        "",
    ]
    if summary.unplaced_taxa:
        placed += [
            f"{summary.unplaced_taxa} of them carry no {summary.rank} in the reference, holding "
            f"{summary.unplaced_reads} reads, {number(summary.unplaced_share, 3)} of all of "
            "them. They were summed with the others sharing their deepest known ancestor rather "
            "than dropped or pooled into one unnamed group, so a group named 'unplaced' is as "
            "much of a measurement as any other and as little of a taxon.",
            "",
        ]
        if summary.unplaced_groups:
            placed += [
                "Those groups: " + ", ".join(summary.unplaced_groups) + ".",
                "",
            ]
    return placed


def _crossed_lines(parsed: MicrobiomeResult) -> list[str]:
    if not parsed.crossed_factors:
        return []
    rows = [
        "| "
        + " | ".join(
            [
                f"{item.first} x {item.second}",
                f"{item.first_levels} x {item.second_levels}",
                f"{item.filled_cells} of {item.cells}",
                str(item.smallest_cell),
                number(item.pseudo_f, 2),
                number(item.p_value, 3),
                number(item.r_squared, 3),
            ]
        )
        + " |"
        for item in parsed.crossed_factors
    ]
    return [
        "## Two factors against each other",
        "",
        "Each pair is tested for whether one factor's effect on the community is the same at "
        "every level of the other, over and above what each adds on its own. A small p means "
        "the two cannot be read separately: what one does depends on where the other stands.",
        "",
        "| Pair | Levels | Combinations | Smallest | pseudo-F | p | Share |",
        "| --- | --- | --- | --- | ---: | ---: | ---: |",
        *rows,
        "",
    ]


def _factor_lines(parsed: MicrobiomeResult) -> list[str]:
    if not parsed.factors:
        return []
    adjusted = ", ".join(parsed.factors[0].adjusted_for)
    crossed = any(item.interaction_p_value is not None for item in parsed.factors)
    headings = ["Grouping", "Levels", "Samples", "pseudo-F", "p", "Share"]
    if crossed:
        headings += ["Interaction F", "Interaction p", "Interaction share"]
    return [
        "## Other groupings",
        "",
        f"Each is tested for what it adds to a model already holding {adjusted}. The share is "
        f"of the whole dissimilarity, so it can be read beside the "
        f"{number(parsed.separation.r_squared, 3)} the comparison itself explains.",
        "",
        *(
            [
                "The interaction asks a different question: whether the difference between the "
                "compared groups is the same difference within each level of the factor. A "
                "small p there means the one comparison reported above is an average over "
                "groupings that do not agree, which is worth more than the average itself.",
                "",
            ]
            if crossed
            else []
        ),
        *table(
            headings,
            [
                [
                    escape(item.column),
                    str(item.levels),
                    str(item.samples),
                    number(item.pseudo_f, 2),
                    number(item.p_value),
                    number(item.r_squared, 3),
                    *(
                        [
                            number(item.interaction_pseudo_f, 2)
                            if item.interaction_pseudo_f is not None
                            else "not estimable",
                            number(item.interaction_p_value)
                            if item.interaction_p_value is not None
                            else "",
                            number(item.interaction_r_squared, 3)
                            if item.interaction_r_squared is not None
                            else "",
                        ]
                        if crossed
                        else []
                    ),
                ]
                for item in parsed.factors
            ],
        ),
        "",
    ]


def _dispersion_lines(spread: Dispersion | None) -> list[str]:
    if spread is None:
        return ["The spread comparison was not run on this many samples."]
    lines = []
    if spread.adjusted_for:
        lines.append(
            "A covariate held by different shares of each group moves where samples sit, which a "
            "free draw reads as spread, so the labels are drawn within "
            + ", ".join(spread.adjusted_for)
            + (
                " and the distance is to the centre of the sample's own group and level."
                if spread.cell_centres
                else ". Some group and level cells hold too few samples for a centre of their "
                "own, so the distance is measured to the group's."
            )
        )
        lines.append("")
    lines.append(
        f"{spread.test}: pseudo-F {number(spread.pseudo_f, 2)}, "
        f"p {number(spread.p_value)}. Mean distance to its own centre: "
        + ", ".join(
            f"{escape(name)} {number(value, 3)}" for name, value in spread.group_spread.items()
        )
        + "."
    )
    return lines


def _dispersion_strata(
    config: MicrobiomeConfig,
    metadata: pd.DataFrame,
    samples: pd.Index,
    codes: NDArray[np.int64],
    blocks: NDArray[np.int64] | None,
) -> tuple[NDArray[np.int64] | None, bool]:
    """The covariate levels to hold still in the spread test, and whether each group-and-level cell
    holds enough samples to be given its own centre.
    """
    if blocks is not None or not config.categorical_covariates:
        return None, False
    values = metadata.loc[samples, list(config.categorical_covariates)]
    strata = np.asarray(
        pd.factorize(pd.MultiIndex.from_frame(values))[0],
        dtype=np.int64,
    )
    if len(np.unique(strata)) < 2 or len(np.unique(strata)) >= len(strata):
        return None, False
    cells = [
        int(((codes == group) & (strata == stratum)).sum())
        for group in np.unique(codes)
        for stratum in np.unique(strata)
    ]
    return strata, all(size == 0 or size >= LEAST_IN_A_CELL for size in cells)


def _permutation_note(by_subject: bool, paired_design: bool) -> str:
    if paired_design:
        return ", permuted inside each subject"
    if by_subject:
        return ", subjects permuted whole"
    return ""


def _complete_subjects(
    config: MicrobiomeConfig, metadata: pd.DataFrame, counts: pd.DataFrame, groups: pd.Series
) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """Keep only subjects seen in every group."""
    if config.subject_column is None:
        raise InvalidInputError("A paired design needs subject_column, which names the subject")
    if config.subject_column not in metadata.columns:
        raise InvalidInputError(no_such_column(config.subject_column, metadata.columns))
    subjects = metadata[config.subject_column].astype("string").reindex(counts.index)
    seen = groups.groupby(subjects, observed=True).nunique()
    complete = set(seen[seen == len(config.groups)].index)
    missing = sorted(str(name) for name in set(seen.index) - complete)
    keep = subjects.isin(complete)
    return counts[keep], groups[keep], missing


def _condition_order(config: MicrobiomeConfig, named: Sequence[str]) -> list[int] | None:
    """Where each condition sits in the frames, in the order it was measured."""
    if not config.condition_order:
        return None
    places = {str(name): index for index, name in enumerate(named)}
    return [places[name] for name in config.condition_order]


def _crossover_periods(
    config: MicrobiomeConfig,
    metadata: pd.DataFrame,
    subjects: pd.Series,
    groups: pd.Series,
    frames: Mapping[str, pd.DataFrame],
) -> NDArray[np.int64] | None:
    """Where each condition sits in each subject's own sequence, as the crossover model wants it.

    The column may hold visit numbers, dates or anything that sorts; what the model uses is the
    order, so each subject's values are ranked.
    """
    if config.period_column is None:
        return None
    if config.period_column not in metadata.columns:
        raise InvalidInputError(
            no_such_column(config.period_column, metadata.columns),
            [{"code": "no_period_column", "column": config.period_column}],
        )
    levels = list(frames)
    order = list(frames[levels[0]].index)
    stated = metadata[config.period_column].reindex(subjects.index)
    places = np.zeros((len(order), len(levels)), dtype=int)
    for row, subject in enumerate(order):
        mine = {}
        for level_index, level in enumerate(levels):
            chosen = (subjects == subject) & (groups.reindex(subjects.index) == level)
            values = sorted({str(item) for item in stated[chosen].dropna().tolist()})
            if len(values) != 1:
                raise InvalidInputError(
                    f"Subject {subject!r} says {len(values)} different periods for condition "
                    f"{level!r} in {config.period_column!r}. A crossover needs one period per "
                    "condition per subject.",
                    [{"code": "period_unclear", "subject": str(subject), "condition": level}],
                )
            mine[level_index] = values[0]
        if len(set(mine.values())) != len(levels):
            raise InvalidInputError(
                f"Subject {subject!r} took two conditions in the same period according to "
                f"{config.period_column!r}, so their order cannot be read.",
                [{"code": "period_repeated", "subject": str(subject)}],
            )
        ranked = sorted(range(len(levels)), key=lambda index: mine[index])
        for place, level_index in enumerate(ranked):
            places[row, level_index] = place
    return places


def _paired_frames(
    values: pd.DataFrame, subjects: pd.Series, groups: pd.Series, levels: Sequence[str]
) -> dict[str, pd.DataFrame]:
    """One row per subject per group, in the same order everywhere."""
    index = subjects.reindex(values.index)
    frames = {}
    for name in levels:
        chosen = groups.reindex(values.index) == name
        frames[name] = values[chosen].groupby(index[chosen], observed=True).mean().sort_index()
    order = frames[levels[0]].index
    return {name: frame.reindex(order) for name, frame in frames.items()}


def _separation_pairs(
    distances: NDArray[np.float64],
    groups: pd.Series,
    levels: Sequence[str],
    blocks: NDArray[np.int64] | None,
    permutations: int,
    seed: int,
    within_blocks: bool = False,
) -> list[SeparationPair]:
    """PERMANOVA for each pair of groups, corrected over the pairs.

    `within_blocks` has to be passed down for paired designs, or every subject gets one label it
    doesn't have.
    """
    labels = groups.to_numpy()
    rows: list[tuple[str, str, float, float, float]] = []
    for index, first in enumerate(levels):
        for second in levels[index + 1 :]:
            chosen = np.flatnonzero((labels == first) | (labels == second))
            pair_distances = distances[np.ix_(chosen, chosen)]
            codes = np.asarray((labels[chosen] == first).astype(int), dtype=np.int64)
            pair_blocks = blocks[chosen] if blocks is not None else None
            pseudo_f, p_value, r_squared = permanova(
                pair_distances, codes, permutations, seed, pair_blocks, within_blocks
            )
            rows.append((first, second, pseudo_f, r_squared, p_value))
    if not rows:
        return []
    adjusted = stats.false_discovery_control([row[4] for row in rows])
    return [
        SeparationPair(
            first_group=first,
            second_group=second,
            pseudo_f=pseudo_f,
            r_squared=r_squared,
            p_value=p_value,
            q_value=float(q_value),
        )
        for (first, second, pseudo_f, r_squared, p_value), q_value in zip(
            rows, adjusted, strict=True
        )
    ]


def _within_levels(
    config: MicrobiomeConfig,
    factors: Sequence[FactorAssociation],
    metadata: pd.DataFrame,
    samples: pd.Index,
    distances: NDArray[np.float64],
    codes: NDArray[np.int64],
    blocks: NDArray[np.int64] | None,
) -> list[WithinLevel]:
    """Rerun the comparison inside each level of a factor that interacts with it."""
    crossing = [
        item
        for item in factors
        if item.interaction_p_value is not None and item.interaction_p_value < config.post_hoc_q
    ]
    rows: list[tuple[str, str, int, int, int, float, float, float]] = []
    for factor in crossing:
        values = metadata.loc[samples, factor.column].astype(str).to_numpy()
        for level in sorted(set(values)):
            chosen = np.flatnonzero(values == level)
            inside = codes[chosen]
            first_count = int((inside == inside.min()).sum())
            second_count = len(inside) - first_count
            if len(set(inside.tolist())) < 2 or min(first_count, second_count) < _MIN_LEVEL_SAMPLES:
                continue
            pseudo_f, p_value, r_squared = permanova(
                distances[np.ix_(chosen, chosen)],
                np.asarray(inside, dtype=np.int64),
                config.permutations,
                config.seed,
                blocks[chosen] if blocks is not None else None,
            )
            rows.append(
                (
                    factor.column,
                    level,
                    len(chosen),
                    first_count,
                    second_count,
                    pseudo_f,
                    r_squared,
                    p_value,
                )
            )
    if not rows:
        return []
    adjusted = stats.false_discovery_control([row[7] for row in rows])
    return [
        WithinLevel(
            column=column,
            level=level,
            samples=count,
            first_group_samples=first_count,
            second_group_samples=second_count,
            pseudo_f=pseudo_f,
            r_squared=r_squared,
            p_value=p_value,
            q_value=float(q_value),
        )
        for (
            column,
            level,
            count,
            first_count,
            second_count,
            pseudo_f,
            r_squared,
            p_value,
        ), q_value in zip(rows, adjusted, strict=True)
    ]


def _paired_diversity_pairs(
    comparisons: Sequence[DiversityComparison],
    per_subject: Mapping[str, pd.DataFrame],
    levels: Sequence[str],
    gate: float,
) -> list[DiversityPair]:
    """_diversity_pairs for paired designs."""
    found = [item.metric for item in comparisons if item.p_value < gate]
    rows: list[tuple[str, str, str, float, float, float]] = []
    for metric in found:
        for index, first in enumerate(levels):
            for second in levels[index + 1 :]:
                left = per_subject[first][metric].to_list()
                right = per_subject[second][metric].to_list()
                _, p_value = paired_difference(left, right)
                if not np.isfinite(p_value):
                    continue
                rows.append(
                    (
                        metric,
                        first,
                        second,
                        float(np.mean(left)),
                        float(np.mean(right)),
                        p_value,
                    )
                )
    if not rows:
        return []
    adjusted = stats.false_discovery_control([row[5] for row in rows])
    return [
        DiversityPair(
            metric=metric,
            first_group=first,
            second_group=second,
            first_mean=left,
            second_mean=right,
            difference=left - right,
            p_value=p_value,
            q_value=float(q_value),
        )
        for (metric, first, second, left, right, p_value), q_value in zip(
            rows, adjusted, strict=True
        )
    ]


def _diversity_pairs(
    comparisons: Sequence[DiversityComparison],
    measures: pd.DataFrame,
    groups: pd.Series,
    levels: Sequence[str],
    gate: float,
) -> list[DiversityPair]:
    """Welch for every pair, on the measures the one-way test found."""
    found = [item.metric for item in comparisons if item.p_value < gate]
    rows: list[tuple[str, str, str, float, float, float]] = []
    for metric in found:
        values = measures[metric]
        for index, first in enumerate(levels):
            for second in levels[index + 1 :]:
                left = values[groups == first].to_numpy(dtype=float)
                right = values[groups == second].to_numpy(dtype=float)
                if left.std(ddof=1) == 0.0 and right.std(ddof=1) == 0.0:
                    continue
                p_value = float(stats.ttest_ind(left, right, equal_var=False).pvalue)
                rows.append(
                    (metric, first, second, float(left.mean()), float(right.mean()), p_value)
                )
    if not rows:
        return []
    adjusted = stats.false_discovery_control([row[5] for row in rows])
    return [
        DiversityPair(
            metric=metric,
            first_group=first,
            second_group=second,
            first_mean=left,
            second_mean=right,
            difference=left - right,
            p_value=p_value,
            q_value=float(q_value),
        )
        for (metric, first, second, left, right, p_value), q_value in zip(
            rows, adjusted, strict=True
        )
    ]


class MicrobiomeEngine:
    kind: ClassVar[str] = "microbiome_profile"
    modality: ClassVar[Modality] = Modality.MICROBIOME
    config_type: ClassVar[type[EngineConfig]] = MicrobiomeConfig
    result_type: ClassVar[type[BaseModel]] = MicrobiomeResult

    def run(self, config: MicrobiomeConfig, inputs: EngineInputs) -> EngineOutput:
        inputs.report_stage("loading")
        reading: list[str] = []
        data = load_expression(inputs.manifest, inputs.files, reading)
        counts, metadata = data.values, data.metadata
        rank_summary: RankSummary | None = None
        if config.aggregate_rank != "none":
            try:
                summed = aggregate(counts, config.aggregate_rank)
            except ValueError as error:
                raise InvalidInputError(str(error)) from error
            total = float(counts.to_numpy().sum())
            rank_summary = RankSummary(
                rank=summed.rank,
                taxa_before=summed.taxa_before,
                taxa_after=summed.taxa_after,
                unplaced_taxa=summed.unplaced_taxa,
                unplaced_reads=summed.unplaced_reads,
                unplaced_share=summed.unplaced_reads / total if total else 0.0,
                unplaced_groups=summed.unplaced_groups[:_REPORTED_UNPLACED],
            )
            counts = summed.counts
        if config.group_column not in metadata.columns:
            raise InvalidInputError(no_such_column(config.group_column, metadata.columns))
        groups = metadata[config.group_column].astype("string")
        blanks = (
            counts[(groups == str(config.blank_value)).to_numpy()] if config.blank_value else None
        )
        if config.blank_value is not None and (blanks is None or blanks.empty):
            raise InvalidInputError(
                f"No sample is marked {str(config.blank_value)!r} in {config.group_column!r}, "
                "so there is no negative control to judge the taxa against"
            )
        wanted = groups.isin(config.groups)
        depths = counts.sum(axis=1)
        deep_enough = depths >= config.minimum_depth
        keep = wanted & deep_enough
        counts, groups = counts[keep], groups[keep]
        for name in config.groups:
            present = int((groups == name).sum())
            if present < 3:
                raise InvalidInputError(
                    f"Group {name!r} has {present} samples deep enough to use; at least 3 are "
                    "needed to compare groups"
                )

        paired_design = config.design == "paired"
        tangled = 0.0
        dropped: list[str] = []
        if paired_design:
            counts, groups, dropped = _complete_subjects(config, metadata, counts, groups)
        subjects = _subjects(config, metadata, counts.index, groups, paired=paired_design)
        unit = "subject" if subjects is not None else "sample"

        covariates = [*config.categorical_covariates, *config.numeric_covariates]
        missing = [name for name in covariates if name not in metadata.columns]
        if missing:
            raise InvalidInputError(
                no_such_column(missing, metadata.columns, purpose="to adjust for")
            )

        inputs.report_stage("diversity")
        depth = config.rarefaction_depth or int(counts.sum(axis=1).min())
        rarefied = rarefy(counts, depth, config.seed)
        taxa_shown, shares = composition(rarefied, groups)
        composition_block = CompositionBlock(
            taxa=taxa_shown,
            depth=depth,
            samples_shown=len(counts),
            samples=[
                SampleComposition(sample_id=sample, group=group, shares=values)
                for sample, group, values in shares
            ],
        )
        values = rarefied.to_numpy(dtype=float)
        measures = pd.DataFrame(
            {
                "observed_taxa": observed(values),
                "shannon": shannon(values),
                "simpson": simpson(values),
                "evenness": evenness(values),
            },
            index=counts.index,
        )
        diversity = [
            SampleDiversity(
                sample_id=str(sample),
                group=str(groups[sample]),
                read_depth=int(counts.loc[sample].sum()),
                observed_taxa=int(measures.loc[sample, "observed_taxa"]),
                shannon=float(measures.loc[sample, "shannon"]),
                simpson=float(measures.loc[sample, "simpson"]),
                evenness=float(measures.loc[sample, "evenness"]),
            )
            for sample in counts.index
        ]
        if subjects is not None:
            unit_measures = _per_subject(measures, subjects)
            unit_groups = groups.groupby(subjects, observed=True).first()
        else:
            unit_measures, unit_groups = measures, groups
        metrics = ("observed_taxa", "shannon", "simpson", "evenness")
        if paired_design and subjects is not None:
            per_subject = _paired_frames(measures, subjects, groups, config.groups)
            first, second = config.groups[0], config.groups[1]
            across_conditions: dict[str, dict[str, float]] = {}
            if len(config.groups) > 2:
                table = repeated_measures(
                    [per_subject[name][list(metrics)] for name in config.groups],
                    order=_condition_order(config, config.groups),
                )
                across_conditions = {
                    column: dict(
                        zip(
                            [str(name) for name in table.index],
                            table[column].to_numpy(dtype=float),
                            strict=True,
                        )
                    )
                    for column in ("p_value", "epsilon")
                }
            comparisons = []
            for metric in metrics:
                difference, p_value = paired_difference(
                    per_subject[first][metric].to_list(), per_subject[second][metric].to_list()
                )
                epsilon: float | None = None
                test = "paired t-test on each subject's own change"
                if across_conditions:
                    # The named pair's difference stays, and the p-value becomes the question
                    # the design asks: does this measure differ between any of the conditions?
                    p_value = across_conditions["p_value"][metric]
                    epsilon = across_conditions["epsilon"][metric]
                    test = (
                        "repeated-measures analysis of variance over the conditions, "
                        "Greenhouse-Geisser corrected"
                    )
                comparisons.append(
                    DiversityComparison(
                        metric=metric,
                        unit="subject difference",
                        test=test,
                        group_means={
                            name: float(frame[metric].mean()) for name, frame in per_subject.items()
                        },
                        first_mean=float(per_subject[first][metric].mean()),
                        second_mean=float(per_subject[second][metric].mean()),
                        difference=difference,
                        sphericity_epsilon=epsilon,
                        p_value=p_value,
                    )
                )
        else:
            comparisons = [
                _comparison(metric, unit_measures[metric], unit_groups, config.groups, unit)
                for metric in metrics
            ]
            if covariates:
                design = _covariate_design(
                    config, metadata, unit_measures.index, unit_groups, subjects
                )
                adjusted = effect_table(unit_measures[list(metrics)], design)
                effects = adjusted["effect"].astype(float)
                p_values = adjusted["p_value"].astype(float)
                comparisons = [
                    comparison.model_copy(
                        update={
                            "test": "linear model of the measure on the group and "
                            + ", ".join(covariates),
                            "difference": float(effects[comparison.metric]),
                            "p_value": float(p_values[comparison.metric]),
                        }
                    )
                    for comparison in comparisons
                ]

        inputs.report_stage("ordination")
        distances = bray_curtis(counts)
        coordinates, explained, negative = principal_coordinates(distances, config.ordination_axes)
        codes = np.asarray([config.groups.index(str(value)) for value in groups], dtype=np.int64)
        blocks = (
            np.asarray(pd.factorize(subjects.to_numpy())[0], dtype=np.int64)
            if subjects is not None
            else None
        )
        separation_test = (
            f"PERMANOVA on Bray-Curtis dissimilarity over {len(config.groups)} groups"
            + _permutation_note(subjects is not None, paired_design)
        )
        without_label: NDArray[np.float64] | None = None
        if covariates:
            # One row per sample: the design is built per analysis unit, and a covariate is
            # refused if it moves between a subject's samples, so a subject's row repeats.
            unit_design = _covariate_design(
                config, metadata, unit_groups.index, unit_groups, subjects
            )
            per_sample = (
                unit_design.loc[subjects.to_numpy()] if subjects is not None else unit_design
            )
            without_label = per_sample.drop(columns=["label"]).to_numpy(dtype=float)
            pseudo_f, p_value, r_squared = partial_permanova(
                distances, codes, without_label, config.permutations, config.seed, blocks
            )
            separation_test = (
                f"PERMANOVA on Bray-Curtis dissimilarity, adjusted for {', '.join(covariates)}, "
                "permuting what the covariates leave behind (Freedman-Lane)"
                + _permutation_note(subjects is not None, paired_design)
            )
        else:
            pseudo_f, p_value, r_squared = permanova(
                distances, codes, config.permutations, config.seed, blocks, paired_design
            )

        gradients = _gradients(
            config,
            metadata,
            counts.index,
            distances,
            coordinates,
            codes,
            without_label,
            blocks,
        )

        factors = _factors(config, metadata, counts.index, distances, codes, without_label, blocks)
        crossed_factors = _crossed(
            config, metadata, counts.index, distances, codes, without_label, blocks
        )
        within = _within_levels(config, factors, metadata, counts.index, distances, codes, blocks)

        suspected, screened = _suspected(config, counts, blanks) if blanks is not None else ([], [])
        doubtful = {item.taxon_id for item in suspected}
        by_concentration = _concentration_suspects(config, metadata, counts)
        falling = {item.taxon_id for item in by_concentration}

        inputs.report_stage("differential_abundance")
        medians = {
            name: float(counts.sum(axis=1)[groups == name].median()) for name in config.groups
        }
        deepest = max(medians, key=lambda name: medians[name])
        shallowest = min(medians, key=lambda name: medians[name])
        uneven = medians[deepest] > _UNEVEN_DEPTH * medians[shallowest]
        equal_depth = uneven if config.equal_depth is None else config.equal_depth
        # A taxon too rare to be read at a shallow depth becomes half a read there and several
        # reads at a deeper one, so groups read unequally differ in rare taxa for that reason.
        compared = rarefied if equal_depth else counts
        prevalence: pd.Series = (compared > 0).mean()
        tested = prevalence[prevalence >= config.minimum_prevalence].index
        if len(tested) == 0:
            raise InvalidInputError(
                f"No taxon appears in {config.minimum_prevalence:.0%} of samples; lower "
                "minimum_prevalence"
            )
        shift: float | None = None
        fraction_spread: float | None = None
        fraction_values: dict[str, float] = {}
        pooled_subjects = False
        drawn_across: pd.DataFrame | None = None
        corrected_across: pd.DataFrame | None = None
        adjusted_in_draws = False
        corrected_covariates = False
        clr = centred_log_ratio(compared[tested])
        unit_clr = _per_subject(clr, subjects) if subjects is not None else clr
        if paired_design and subjects is not None:
            by_group = _paired_frames(clr, subjects, groups, config.groups)
            results = paired(by_group[config.groups[0]], by_group[config.groups[1]])
        else:
            if config.taxon_test == "bias_corrected":
                # Log counts, not log ratios: the scale is removed once for the pair of groups
                # rather than once for every sample, so one taxon cannot move the others. The
                # counts go in as counts — the test takes their logs itself, and handing it
                # logs took the log of a log (decision 194).
                if subjects is not None:
                    # A subject's samples are reads of one community, so they are pooled read
                    # for read, as the drawn test pools them and for the same reason. Averaging
                    # the logs instead would leave the means and the test on different scales
                    # once a sampling fraction is subtracted per sample.
                    unit_counts = (
                        compared[tested].groupby(subjects.loc[compared.index]).sum()
                    ).loc[unit_clr.index]
                    pooled_subjects = True
                else:
                    unit_counts = compared.loc[unit_clr.index, tested]
                by_count = {name: unit_counts[unit_groups == name] for name in config.groups}
                unit_logs = log_counts(unit_counts)
                by_group = {name: unit_logs[unit_groups == name] for name in config.groups}
                results, shift = bias_corrected(
                    by_count[config.groups[0]], by_count[config.groups[1]]
                )
                if len(config.groups) > 2:
                    # One shift between two groups is a difference, and a difference needs two
                    # things; over four groups the same quantity has to be carried per sample.
                    corrected_across, fractions = bias_corrected_one_way(
                        [by_count[name] for name in config.groups]
                    )
                    fraction_spread = float(fractions.max() - fractions.min())
                    fraction_values = {str(name): float(value) for name, value in fractions.items()}
                if covariates:
                    # The fraction is a term of the model, not something subtracted before it:
                    # adjusting an already-corrected table afterwards would correct the
                    # covariate's own effect on the scale as well.
                    design = _covariate_design(
                        config, metadata, unit_clr.index, unit_groups, subjects
                    )
                    adjusted, fractions = bias_corrected_model(unit_counts, design)
                    results = results.drop(
                        columns=["difference", "effect_size", "p_value", "q_value"]
                    ).join(
                        adjusted.rename(
                            columns={"effect": "difference", "standardised_effect": "effect_size"}
                        )[["difference", "effect_size", "p_value", "q_value"]]
                    )
                    fraction_spread = float(fractions.max() - fractions.min())
                    fraction_values = {str(name): float(value) for name, value in fractions.items()}
                    corrected_covariates = True
            elif config.taxon_test == "monte_carlo":
                # The counts themselves, not their log-ratios: the draw needs the reads a
                # sample actually gave, and the transform happens inside each draw.
                if subjects is not None:
                    # Pool the reads per person. A deeper sample counts for more, and the run warns
                    # about it.
                    unit_counts = (
                        compared[tested].groupby(subjects.loc[compared.index]).sum()
                    ).loc[unit_clr.index]
                    pooled_subjects = True
                else:
                    unit_counts = compared.loc[unit_clr.index, tested]
                by_count = {name: unit_counts[unit_groups == name] for name in config.groups}
                pairs = len(by_count[config.groups[0]]) * len(by_count[config.groups[1]])
                exhaustive = config.separation_pairing == "exhaustive" and pairs <= EXHAUSTIVE_PAIRS
                if config.separation_pairing == "exhaustive" and not exhaustive:
                    reading.append(
                        f"The two groups make {pairs} cross-group pairs, more than the "
                        f"{EXHAUSTIVE_PAIRS} the exhaustive separation will take on, so samples "
                        "were paired at random as usual. The spread reported across the draws "
                        "then holds that pairing as well as the drawn composition."
                    )
                if exhaustive:
                    reading.append(
                        f"The separation paired every one of the {pairs} cross-group pairs "
                        "rather than sampling them, so the spread reported across the draws "
                        "holds the drawn composition alone. On generated cohorts that spread is "
                        "about half the one a sampled pairing gives, while the separation "
                        "itself is the same."
                    )
                results = monte_carlo_clr(
                    by_count[config.groups[0]],
                    by_count[config.groups[1]],
                    draws=config.monte_carlo_draws,
                    seed=config.seed,
                    pairing="exhaustive" if exhaustive else "sampled",
                )
                if len(config.groups) > 2:
                    # More than two groups: one-way test in the same draws. No separation, as it
                    # only works for a pair.
                    drawn_across = monte_carlo_one_way(
                        [by_count[name] for name in config.groups],
                        draws=config.monte_carlo_draws,
                        seed=config.seed,
                    )
                    results = results.drop(
                        columns=["sample_separation", "separation_low", "separation_high"]
                    )
                by_group = {name: unit_clr[unit_groups == name] for name in config.groups}
                if covariates:
                    # The adjustment belongs INSIDE the draws: fitting it afterwards on one
                    # transform of the observed counts would throw the draws away again.
                    drawn_design = _covariate_design(
                        config, metadata, unit_clr.index, unit_groups, subjects
                    )
                    drawn = monte_carlo_model(
                        unit_counts.loc[unit_clr.index],
                        drawn_design,
                        draws=config.monte_carlo_draws,
                        seed=config.seed,
                    )
                    results = results.drop(
                        columns=[
                            "difference",
                            "effect_size",
                            "p_value",
                            "q_value",
                            "draw_spread",
                            # The separation pairs samples across the groups, which says nothing
                            # once a covariate is what the groups differ in.
                            "sample_separation",
                            "separation_low",
                            "separation_high",
                        ]
                    ).join(drawn)
                    adjusted_in_draws = True
            else:
                by_group = {name: unit_clr[unit_groups == name] for name in config.groups}
                results = welch(by_group[config.groups[0]], by_group[config.groups[1]])
            if covariates and not adjusted_in_draws and not corrected_covariates:
                # Welch's means and effect size stay beside the adjusted estimate, so a reader
                # can see what the adjustment moved. The p-value becomes the model's.
                design = _covariate_design(config, metadata, unit_clr.index, unit_groups, subjects)
                adjusted = effect_table(unit_clr, design).rename(
                    columns={"effect": "difference", "standardised_effect": "effect_size"}
                )
                results = results.drop(
                    columns=["difference", "effect_size", "p_value", "q_value"]
                ).join(adjusted[["difference", "effect_size", "p_value", "q_value"]])
        means_by_taxon = {
            str(taxon): {str(name): float(value) for name, value in row.items()}
            for taxon, row in pd.DataFrame(
                {name: frame.mean() for name, frame in by_group.items()}
            ).iterrows()
        }
        if len(config.groups) > 2:
            # The pair's means and effect size stay, and the p-value becomes the question the
            # design actually asks: do any of these groups differ in this taxon?
            if drawn_across is not None:
                across = drawn_across
            elif corrected_across is not None:
                across = corrected_across
            elif paired_design and subjects is not None:
                places = _crossover_periods(config, metadata, subjects, groups, by_group)
                if places is not None:
                    across = crossover(
                        list(by_group.values()),
                        places,
                        carry_over_periods=config.carry_over_periods,
                    )
                    tangled = carry_over_confounding(places)
                else:
                    across = repeated_measures(
                        list(by_group.values()), order=_condition_order(config, list(by_group))
                    )
            else:
                across = one_way(list(by_group.values()))
            spare = [
                name
                for name in ("p_value", "q_value", "statistic", "explained_fraction")
                if name in results
            ]
            results = results.drop(columns=spare).join(across)
        results["prevalence"] = prevalence
        differences = [
            TaxonDifference(
                taxon_id=str(taxon),
                prevalence=float(row["prevalence"]),
                mean_first=float(row["mean_first"]),
                mean_second=float(row["mean_second"]),
                difference=float(row["difference"]),
                effect_size=float(row["effect_size"]),
                group_means=means_by_taxon[str(taxon)],
                statistic=float(row["statistic"]) if "statistic" in row else None,
                explained_fraction=float(row["explained_fraction"])
                if "explained_fraction" in row
                else None,
                sphericity_epsilon=float(row["epsilon"]) if "epsilon" in row else None,
                trend_p_value=float(row["trend_p_value"]) if "trend_p_value" in row else None,
                trend_fraction=float(row["trend_fraction"]) if "trend_fraction" in row else None,
                beyond_trend_p_value=(
                    float(row["beyond_trend_p_value"]) if "beyond_trend_p_value" in row else None
                ),
                carry_over_p_value=(
                    float(row["carry_over_p_value"]) if "carry_over_p_value" in row else None
                ),
                carry_over_fraction=(
                    float(row["carry_over_explained_fraction"])
                    if "carry_over_explained_fraction" in row
                    else None
                ),
                draw_spread=float(row["draw_spread"]) if "draw_spread" in row else None,
                explained_spread=(
                    float(row["explained_spread"]) if "explained_spread" in row else None
                ),
                sample_separation=(
                    float(row["sample_separation"]) if "sample_separation" in row else None
                ),
                separation_low=(float(row["separation_low"]) if "separation_low" in row else None),
                separation_high=(
                    float(row["separation_high"]) if "separation_high" in row else None
                ),
                separation=float(row["separation"]) if "separation" in row else None,
                p_value=float(row["p_value"]),
                q_value=float(row["q_value"]),
                reported_contaminant=is_reported_contaminant(str(taxon)),
                suspected_from_blanks=str(taxon) in doubtful,
                suspected_from_concentration=str(taxon) in falling,
            )
            for taxon, row in results.sort_values("p_value").iterrows()
            if row[["p_value", "q_value", "effect_size"]].notna().all()
        ]

        spread: Dispersion | None = None
        spread_notes: list[str] = []
        if len(counts) <= _DISPERSION_LIMIT:
            keeps_negative = config.dispersion_space == "with_negative"
            # A paired design already draws within subjects, which holds a covariate of theirs
            # still as well as stratifying would, so only an unpaired run stratifies here.
            strata, cells = _dispersion_strata(config, metadata, counts.index, codes, blocks)
            spread_f, spread_p, spread_means, negative_share, away = dispersion(
                distances,
                codes,
                config.permutations,
                config.seed,
                blocks,
                paired_design,
                keeps_negative,
                strata,
                cells,
            )
            spread = Dispersion(
                test="PERMDISP on distances to each group's"
                + (" and covariate's" if cells else "")
                + " centre"
                + (
                    ", over the real and imaginary axes both"
                    if keeps_negative
                    else ", over the real axes"
                )
                + (
                    f", drawing labels within {', '.join(config.categorical_covariates)}"
                    if strata is not None
                    else ""
                )
                + _permutation_note(subjects is not None, paired_design),
                pseudo_f=spread_f,
                p_value=spread_p,
                permutations=config.permutations,
                group_spread={
                    name: float(value)
                    for name, value in zip(config.groups, spread_means, strict=True)
                },
                negative_share=negative_share,
                keeps_negative=keeps_negative,
                adjusted_for=list(config.categorical_covariates) if strata is not None else [],
                cell_centres=cells,
                samples=[
                    SampleSpread(
                        sample_id=str(sample),
                        group=str(group),
                        distance=float(value),
                        level=(
                            " / ".join(
                                str(metadata.loc[sample, name])
                                for name in config.categorical_covariates
                            )
                            if strata is not None
                            else None
                        ),
                    )
                    for sample, group, value in zip(counts.index, groups, away, strict=True)
                ],
            )
            if strata is not None:
                imbalance = stratum_imbalance(codes, strata)
                if imbalance > _TANGLED_COVARIATE:
                    spread_notes.append(
                        f"{', '.join(config.categorical_covariates)} nearly follows the grouping "
                        f"({imbalance:.0%} of one level sits in one group), so holding it still "
                        "leaves little of the spread comparison to make. On generated cohorts a "
                        "mild planted difference was called 27 times in 40 at that imbalance, "
                        "against 38 where the covariate was balanced."
                    )
        separation_pairs: list[SeparationPair] = []
        if len(config.groups) > 2 and config.post_hoc and p_value < config.post_hoc_q:
            pairs = len(config.groups) * (len(config.groups) - 1) // 2
            if pairs <= _FOLLOWED_PAIRS:
                separation_pairs = _separation_pairs(
                    distances,
                    groups,
                    config.groups,
                    blocks,
                    config.permutations,
                    config.seed,
                    paired_design,
                )
        diversity_pairs: list[DiversityPair] = []
        if len(config.groups) > 2 and config.post_hoc:
            diversity_pairs = (
                _paired_diversity_pairs(comparisons, per_subject, config.groups, config.post_hoc_q)
                if paired_design and subjects is not None
                else _diversity_pairs(
                    comparisons, unit_measures, unit_groups, config.groups, config.post_hoc_q
                )
            )
        followed: list[PairwiseDifference] = []
        if len(config.groups) > 2 and config.post_hoc:
            to_follow = [item.taxon_id for item in differences if item.q_value < config.post_hoc_q]
            if to_follow:
                table = (
                    # The omnibus was drawn, so the follow-up is drawn too: a confident
                    # pairwise test here would hand back the caution the draws bought.
                    monte_carlo_pairwise(
                        {name: by_count[name] for name in config.groups},
                        to_follow[:_FOLLOWED_TAXA],
                        draws=config.monte_carlo_draws,
                        seed=config.seed,
                    )
                    if drawn_across is not None
                    else pairwise(
                        by_group,
                        to_follow[:_FOLLOWED_TAXA],
                        within_subject=paired_design and subjects is not None,
                    )
                )
                followed = [
                    PairwiseDifference(
                        taxon_id=str(row["taxon_id"]),
                        first_group=str(row["first_group"]),
                        second_group=str(row["second_group"]),
                        mean_first=float(row["mean_first"]),
                        mean_second=float(row["mean_second"]),
                        difference=float(row["difference"]),
                        effect_size=float(row["effect_size"]),
                        p_value=float(row["p_value"]),
                        q_value=float(row["q_value"]),
                    )
                    for _, row in table.iterrows()
                    if pd.notna(row["p_value"]) and pd.notna(row["effect_size"])
                ]

        warnings = [*reading, *spread_notes]
        if pooled_subjects:
            warnings.append(
                f"The {config.taxon_test.replace('_', ' ')} test pools each subject's samples "
                "read for read, so a deeper sample of a subject counts for more than a shallow "
                "one; the centred log-ratio test averages a subject's samples instead."
            )
        excluded = int((~keep).sum())
        if int((~deep_enough & wanted).sum()):
            warnings.append(
                f"{int((~deep_enough & wanted).sum())} samples were read less deeply than "
                f"{config.minimum_depth} reads and were left out."
            )
        if uneven:
            warnings.append(
                "The groups were read to different depths: a median of "
                f"{medians[deepest]:.0f} reads in {deepest!r} and {medians[shallowest]:.0f} in "
                f"{shallowest!r}. "
                + (
                    "Taxa are compared at equal depth, so this does not by itself produce "
                    "differences, but it may mean the groups were processed separately."
                    if equal_depth
                    else "Taxa were compared on all reads, so rare taxa can differ between the "
                    "groups for that reason alone. Leave equal_depth unset to compare them fairly."
                )
            )
        found = [item for item in differences if item.q_value < _SIGNIFICANT]
        if config.condition_order:
            along = [
                item
                for item in found
                if item.trend_p_value is not None and item.trend_p_value < _SIGNIFICANT
            ]
            beyond = [
                item
                for item in found
                if item.beyond_trend_p_value is not None
                and item.beyond_trend_p_value < _SIGNIFICANT
            ]
            warnings.append(
                f"Of the {len(found)} taxa that differ between the conditions, {len(along)} move "
                f"steadily along the order they were measured in and {len(beyond)} differ by more "
                "than that line. A steady move is what a drift with time looks like as well as "
                "what a dose does, and the order "
                + " then ".join(config.condition_order)
                + " is this run's assertion, not something the counts carry."
            )
        if config.period_column and tangled > _TANGLED_SEQUENCES:
            warnings.append(
                "These sequences leave the carry-over and the condition almost the same term: "
                f"{tangled:.0%} of a condition can be accounted for by what came before it and "
                "the subjects alone, which is what a rotation of one order does. The comparison "
                "still runs, and on generated cohorts a design like this called a planted effect "
                "in 1% of the taxa where sequences drawn per subject called it in 52%."
            )
        if config.period_column:
            carried = [
                item
                for item in found
                if item.carry_over_p_value is not None and item.carry_over_p_value < _SIGNIFICANT
            ]
            warnings.append(
                f"The conditions were compared as a crossover, by the period each sample belongs "
                f"to in {config.period_column!r}. What the period before left behind accounts for "
                f"something in {len(carried)} of the {len(found)} taxa that differ between the "
                "conditions, and in all of them the condition effect is the one with that held "
                "constant. "
                + (
                    "The two periods before are carried, which is for an effect that outlasts "
                    "one period and costs precision where none does."
                    if config.carry_over_periods == 2
                    else "Only the condition immediately before is carried."
                )
            )
        suspect = [item for item in found if item.reported_contaminant]
        if suspect:
            share = float(
                proportions(counts).mean()[[is_reported_contaminant(str(t)) for t in counts]].sum()
            )
            warnings.append(
                f"{len(suspect)} of the {len(found)} taxa that differ belong to genera reported in "
                f"laboratory blank controls ({SOURCE}), which make up {share:.0%} of the average "
                "sample. Without blank controls from this study, contamination is a possible "
                "explanation for them."
            )
        if spread is not None and spread.p_value < _SIGNIFICANT:
            widest = max(spread.group_spread, key=lambda name: spread.group_spread[name])
            tightest = min(spread.group_spread, key=lambda name: spread.group_spread[name])
            warnings.append(
                f"The groups are not equally spread: samples sit a mean "
                f"{spread.group_spread[widest]:.2f} from the centre of {widest!r} and "
                f"{spread.group_spread[tightest]:.2f} from the centre of {tightest!r}. "
                + (
                    "A PERMANOVA answers spread and composition with one p-value, so this "
                    "separation may be about either."
                    if p_value < _SIGNIFICANT
                    else "The groups do not separate, so this is a difference in spread alone."
                )
            )
        if suspected:
            significant = [item for item in differences if item.q_value < _SIGNIFICANT]
            doubted = [item for item in significant if item.suspected_from_blanks]
            warnings.append(
                f"{len(suspected)} taxa are more abundant, or more often present, in the "
                f"{len(blanks) if blanks is not None else 0} blanks than in the samples. They "
                "are reported, not removed: which of them is contamination and which is a "
                "real part of a low-biomass community is a judgement about the study."
            )
            if doubted:
                warnings.append(
                    f"{len(doubted)} of the {len(significant)} taxa the comparison calls are "
                    "among "
                    "them, so those findings rest on reads the blanks also hold."
                )
            # A screen that doubts a large share of everything it scored is describing the blank,
            # not the kit. Blanks drawn from the same community as the samples doubt 3-12% of the
            # taxa; blanks holding a few hundred reads spread evenly doubt more than 40%.
            scored = len(counts.columns)
            if scored and len(suspected) >= _SCREEN_DOUBTS_TOO_MUCH * scored:
                warnings.append(
                    f"The blanks make {len(suspected)} of the {scored} taxa they could "
                    "score doubtful. A blank read too shallowly looks like this as much as a "
                    "dirty kit does, because a handful of reads spread across many taxa is a "
                    "large share of a blank and a small share of a sample. Compare the depth of "
                    "the blanks with the depth of the samples before reading the list as "
                    "contamination."
                )
        crossing = [
            item
            for item in factors
            if item.interaction_p_value is not None and item.interaction_p_value < _SIGNIFICANT
        ]
        if crossing:
            named = ", ".join(repr(item.column) for item in crossing)
            warnings.append(
                f"The difference between the compared groups is not the same difference within "
                f"every level of {named}. The single comparison reported here averages over "
                "them, so it describes none of them exactly; the comparison inside each level "
                "is reported beside it."
            )
        if by_concentration:
            significant = [item for item in differences if item.q_value < _SIGNIFICANT]
            falling_calls = [item for item in significant if item.suspected_from_concentration]
            warnings.append(
                f"{len(by_concentration)} taxa take a smaller share of the reads as "
                f"{config.concentration_column!r} rises, which is how a fixed quantity of kit "
                "DNA behaves. They are reported, not removed."
            )
            if falling_calls:
                warnings.append(
                    f"{len(falling_calls)} of the {len(significant)} taxa the comparison calls "
                    "are among them. A taxon whose frequency follows the concentration is a "
                    "taxon whose difference between the groups may be a difference in handling."
                )
        if shift is not None:
            called = sum(1 for item in differences if item.q_value < _SIGNIFICANT)
            warnings.append(
                f"The two groups' sampling fractions were estimated to differ by "
                f"{shift:+.2f} in log2, and that difference was removed from every taxon. The "
                "estimate is the median of the per-taxon differences, so it assumes most taxa "
                "did not change."
            )
        if fraction_spread is not None:
            warnings.append(
                "The sampling fraction was carried as a term of the model, one per sample, "
                f"because the design has more than the two groups a single difference can "
                f"describe. The widest gap between two samples' fractions was "
                f"{fraction_spread:.2f} in log2. Each is the median of how far that sample's "
                "log counts sit from the cohort's, so the assumption is the one above, per "
                "sample: it corrects a scale only where most taxa did not change."
            )
            if called > len(differences) / 2:
                warnings.append(
                    f"{called} of {len(differences)} taxa were called, which is more than "
                    "half, so the assumption behind the correction does not hold here and the "
                    "estimate above is unreliable. Compare with the centred log-ratio test."
                )
        if spread is None:
            warnings.append(
                f"The spread comparison was skipped: it decomposes a {len(counts)} by "
                f"{len(counts)} matrix, which is past the {_DISPERSION_LIMIT}-sample limit."
            )
        if negative > _LARGE_NEGATIVE_EIGENVALUES:
            warnings.append(
                f"{negative:.0%} of the ordination's eigenvalue total is negative, so the "
                "picture distorts the dissimilarities. Read the PERMANOVA result instead."
            )
        if subjects is not None and int(subjects.nunique()) < len(counts):
            warnings.append(
                f"{many(len(counts), 'sample')} came from "
                f"{many(int(subjects.nunique()), 'subject')}. The "
                "diversity and taxon tests use each subject's mean, so a subject read several "
                "times counts once, and the PERMANOVA permutes whole subjects."
            )
        total_reads = int(counts.sum(axis=1).sum())
        thrown = total_reads - int(rarefied.to_numpy().sum())
        if thrown:
            warnings.append(
                f"Rarefaction to {many(depth, 'read')} discarded {thrown} of the "
                f"{total_reads} reads in the table, {thrown / total_reads:.0%} of them. The depth "
                + (
                    "is the shallowest sample's, so one sample read far less deeply than the rest "
                    "costs every other sample its depth."
                    if config.rarefaction_depth is None
                    else "was set in the configuration."
                )
            )
        if dropped:
            warnings.append(
                f"{many(len(dropped), 'subject')} "
                f"{agree(len(dropped), 'was', 'were')} read in only some of the groups and "
                "left out "
                f"of the paired comparison, for example {', '.join(dropped[:3])}. A subject with "
                "no second measurement carries no difference."
            )
        return EngineOutput(
            MicrobiomeResult(
                groups=config.groups,
                sample_count=len(counts),
                subject_count=int(subjects.nunique()) if subjects is not None else len(counts),
                analysis_unit="subject difference" if paired_design else unit,
                design=config.design,
                excluded_samples=excluded,
                taxon_count=int(counts.shape[1]),
                tested_taxa=len(differences),
                rarefaction_depth=depth,
                diversity=diversity,
                diversity_comparisons=comparisons,
                ordination=Ordination(
                    method="Principal coordinates of Bray-Curtis dissimilarity",
                    axes=[f"PCo{index + 1}" for index in range(coordinates.shape[1])],
                    explained_fraction=[float(value) for value in explained],
                    coordinates={
                        str(sample): [float(value) for value in row]
                        for sample, row in zip(counts.index, coordinates, strict=True)
                    },
                    negative_eigenvalue_fraction=negative,
                ),
                composition=composition_block,
                taxon_test=config.taxon_test,
                monte_carlo_draws=(
                    config.monte_carlo_draws if config.taxon_test == "monte_carlo" else None
                ),
                sampling_fraction_shift=shift,
                sampling_fraction_spread=fraction_spread,
                sampling_fraction_by_sample=fraction_values,
                separation=GroupSeparation(
                    test=separation_test,
                    pseudo_f=pseudo_f,
                    p_value=p_value,
                    permutations=config.permutations,
                    r_squared=r_squared,
                ),
                blank_count=0 if blanks is None else len(blanks),
                contamination_screen=screened,
                suspected_contaminants=suspected[:_REPORTED_CONTAMINANTS],
                suspected_contaminant_count=len(suspected),
                concentration_column=config.concentration_column,
                concentration_suspects=by_concentration[:_REPORTED_CONTAMINANTS],
                concentration_suspect_count=len(by_concentration),
                gradients=gradients,
                factors=factors,
                rank_summary=rank_summary,
                crossed_factors=crossed_factors,
                within_levels=within,
                differences=differences,
                pairwise=followed,
                diversity_pairwise=diversity_pairs,
                separation_pairwise=separation_pairs,
                dispersion=spread,
                pairwise_taxa=len({item.taxon_id for item in followed}),
                adjusted_for=covariates,
                methods=[
                    f"Alpha diversity: observed taxa, Shannon, Gini-Simpson and Pielou evenness "
                    f"on counts rarefied to {depth} reads",
                    "Beta diversity: Bray-Curtis dissimilarity of proportions",
                    f"Ordination: principal coordinates, {coordinates.shape[1]} axes",
                    "Groups compared: " + ", ".join(config.groups),
                    f"Spread: PERMDISP on distances to each group's centre, "
                    f"{config.permutations} permutations"
                    if spread is not None
                    else "Spread: not compared, too many samples",
                    f"Group separation: PERMANOVA with {config.permutations} permutations"
                    + (
                        ", permuted inside each subject so that each is compared with itself"
                        if paired_design
                        else ", permuted whole subjects so that repeated samples stay together"
                        if subjects is not None
                        else ", permuting samples freely"
                    ),
                    "Differential abundance: "
                    + (
                        "a linear model per taxon adjusted for " + ", ".join(covariates)
                        if covariates
                        else "a paired t-test on each subject's own change"
                        if paired_design and len(config.groups) == 2
                        else "Welch's t-test"
                        if len(config.groups) == 2
                        else (
                            "a crossover model over "
                            f"{len(config.groups)} conditions, carrying the subject, the "
                            "condition and the condition of the period before, with "
                            f"{config.groups[0]} and {config.groups[1]} also described side by "
                            "side"
                            if config.period_column
                            else "repeated-measures analysis of variance over "
                            f"{len(config.groups)} conditions measured in the same subjects, "
                            "Greenhouse-Geisser corrected, with "
                            f"{config.groups[0]} and {config.groups[1]} also described side by "
                            "side"
                            + (
                                ", and the difference split into a trend along the order "
                                + " then ".join(config.condition_order)
                                + ", tested as a contrast, and what is left of the difference "
                                "beyond that line"
                                if config.condition_order
                                else ""
                            )
                        )
                        if paired_design
                        else f"one-way analysis of variance over {len(config.groups)} groups, with "
                        f"{config.groups[0]} and {config.groups[1]} also described side by side"
                    )
                    + (
                        (
                            " on log counts with each sample's own sampling fraction estimated "
                            "across taxa and carried as a term of the model, of taxa "
                            if fraction_spread is not None
                            else " on log counts with the difference in sampling fraction "
                            "between the two groups estimated across taxa and subtracted, of "
                            "taxa "
                        )
                        if config.taxon_test == "bias_corrected"
                        else (
                            f" on centred log-ratio values of {config.monte_carlo_draws} "
                            "compositions drawn from each sample's own counts, the median "
                            "p-value and the mean corrected p-value across those draws, with "
                            "the separation of the groups in units of the samples' own spread, "
                            "of taxa "
                            if config.taxon_test == "monte_carlo"
                            else " on centred log-ratio values of taxa "
                        )
                    )
                    + f"present in at least {config.minimum_prevalence:.0%} of samples, "
                    + (
                        f"on counts rarefied to {depth} reads"
                        if equal_depth
                        else "on every read, whatever each sample's depth"
                    )
                    + ", with Benjamini-Hochberg control of the false discovery rate"
                    + (
                        ", computed on each subject's mean so that a subject counts once"
                        if subjects is not None
                        else ""
                    ),
                ],
                warnings=warnings,
                limitations=(
                    [
                        *LIMITATIONS,
                        _TWO_PERIOD_LIMITATION
                        if config.carry_over_periods == 2
                        else _CROSSOVER_LIMITATION,
                    ]
                    if config.period_column
                    else LIMITATIONS
                ),
            )
        )

    def render_report(
        self,
        result: Mapping[str, Any],
        manifest: DatasetManifest,
        provenance: Mapping[str, Any],
    ) -> str:
        parsed = MicrobiomeResult.model_validate(result)
        significant = [item for item in parsed.differences if item.q_value < _SIGNIFICANT]
        lines = [
            "# Microbiome report",
            "",
            BANNER,
            "",
            *dataset_section(manifest, provenance),
            "## Methods",
            "",
            *bullets(parsed.methods),
            "## Samples",
            "",
            *bullets(
                [
                    f"{parsed.sample_count} samples analysed, {parsed.excluded_samples} left out",
                    f"{parsed.subject_count} subjects; one {parsed.analysis_unit} is one value in "
                    "the diversity and taxon tests",
                    *(
                        [
                            "Design: each subject is compared with itself, so a difference "
                            "between subjects cannot produce a result here and a consistent "
                            "change within subjects shows up even when it is small."
                        ]
                        if parsed.design == "paired"
                        else []
                    ),
                    "Groups: " + ", ".join(escape(group) for group in parsed.groups),
                    f"{parsed.taxon_count} taxa in the table, {parsed.tested_taxa} tested",
                    f"Rarefaction depth: {parsed.rarefaction_depth} reads",
                ]
            ),
            "## Alpha diversity",
            "",
            f"p-values from the {parsed.diversity_comparisons[0].test}."
            if parsed.diversity_comparisons
            else "",
            "",
            *table(
                ["Metric", "First group", "Second group", "Difference", "p"],
                [
                    [
                        item.metric,
                        number(item.first_mean, 3),
                        number(item.second_mean, 3),
                        number(item.difference, 3),
                        number(item.p_value),
                    ]
                    for item in parsed.diversity_comparisons
                ],
            ),
            *_contaminant_lines(parsed),
            *_concentration_lines(parsed),
            *_gradient_lines(parsed),
            *_rank_lines(parsed),
            *_factor_lines(parsed),
            *_crossed_lines(parsed),
            *_within_level_lines(parsed),
            "## Composition",
            "",
            f"{parsed.separation.test}: pseudo-F {number(parsed.separation.pseudo_f, 2)}, "
            f"p = {number(parsed.separation.p_value)} over {parsed.separation.permutations} "
            f"permutations, R squared {number(parsed.separation.r_squared, 3)}.",
            "",
            f"{parsed.ordination.method}. Variation on each axis: "
            + ", ".join(
                f"{axis} {fraction:.1%}"
                for axis, fraction in zip(
                    parsed.ordination.axes, parsed.ordination.explained_fraction, strict=True
                )
            )
            + f". Negative eigenvalues: {parsed.ordination.negative_eigenvalue_fraction:.1%}.",
            "",
            "## Differential abundance",
            "",
            f"{len(significant)} taxa differ at a false discovery rate of 5%. At most "
            f"{_REPORTED_ROWS} rows are shown; the run's results contain all of them.",
            "",
            *(
                [
                    "The difference and its p-value come from a linear model adjusted for "
                    + ", ".join(parsed.adjusted_for)
                    + ". The group means beside them are the unadjusted ones, so the two can be "
                    "compared. The separation and diversity tests carry the same covariates.",
                    "",
                ]
                if parsed.adjusted_for
                else []
            ),
            *table(
                ["Taxon", "Prevalence", "CLR difference", "Hedges' g", "p", "q", "Seen in blanks"],
                [
                    [
                        escape(item.taxon_id),
                        f"{item.prevalence:.0%}",
                        number(item.difference, 2),
                        number(item.effect_size, 2),
                        number(item.p_value),
                        number(item.q_value),
                        "yes" if item.reported_contaminant else "",
                    ]
                    for item in parsed.differences[:_REPORTED_ROWS]
                ],
            ),
            "## Spread",
            "",
            *_dispersion_lines(parsed.dispersion),
            "",
            "## Which groups separate",
            "",
            (
                f"Each of {len(parsed.separation_pairwise)} pairs tested on its own, with the "
                "false discovery rate controlled over the pairs together."
                if parsed.separation_pairwise
                else "No pair was tested on its own: either the separation over all the groups was "
                "not significant, there are only two groups, or there are too many pairs."
            ),
            "",
            *(
                table(
                    ["First", "Second", "Pseudo-F", "R squared", "q"],
                    [
                        [
                            escape(item.first_group),
                            escape(item.second_group),
                            number(item.pseudo_f, 2),
                            number(item.r_squared, 3),
                            number(item.q_value),
                        ]
                        for item in parsed.separation_pairwise
                    ],
                )
                if parsed.separation_pairwise
                else []
            ),
            "## Which groups differ in diversity",
            "",
            (
                f"{len(parsed.diversity_pairwise)} comparisons over the measures the one-way test "
                "found, corrected over this follow-up alone."
                if parsed.diversity_pairwise
                else "No diversity measure was followed up."
            ),
            "",
            *(
                table(
                    ["Measure", "First", "Second", "Difference", "q"],
                    [
                        [
                            item.metric,
                            escape(item.first_group),
                            escape(item.second_group),
                            number(item.difference, 3),
                            number(item.q_value),
                        ]
                        for item in parsed.diversity_pairwise[:_REPORTED_ROWS]
                    ],
                )
                if parsed.diversity_pairwise
                else []
            ),
            "## Which groups differ",
            "",
            (
                f"{len(parsed.pairwise)} comparisons over {parsed.pairwise_taxa} taxa the one-way "
                "test found, each pair of groups against each other. The false discovery rate is "
                "controlled over this follow-up as a whole, and only taxa the one-way test found "
                "were followed, so these q-values do not undo the first test's control."
                if parsed.pairwise
                else "Two groups were compared, so the comparison above is the pair itself."
                if len(parsed.groups) == 2
                else "No taxon was followed up: either none was significant or the follow-up was "
                "turned off."
            ),
            "",
            *(
                table(
                    ["Taxon", "First", "Second", "CLR difference", "Hedges' g", "q"],
                    [
                        [
                            escape(item.taxon_id),
                            escape(item.first_group),
                            escape(item.second_group),
                            number(item.difference, 2),
                            number(item.effect_size, 2),
                            number(item.q_value),
                        ]
                        for item in parsed.pairwise[:_REPORTED_ROWS]
                    ],
                )
                if parsed.pairwise
                else []
            ),
            "## Warnings",
            "",
            *bullets(escape(warning) for warning in parsed.warnings),
            "## Limitations",
            "",
            *bullets(parsed.limitations),
            *reproducibility_section(provenance),
        ]
        return "\n".join(lines)
