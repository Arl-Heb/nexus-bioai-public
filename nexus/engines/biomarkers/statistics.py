"""Whole-cohort statistics. Model fitting must never use these."""

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA

from nexus.core.errors import InvalidInputError
from nexus.engines.biomarkers.preprocessing import AnalysisData
from nexus.engines.biomarkers.schemas import (
    CorrelatedPair,
    CorrelationResult,
    DifferentialResult,
    ExpressionBlock,
    FeatureStatistic,
    PcaResult,
)
from nexus.engines.clustering import clustered_order
from nexus.engines.linearmodel import design_matrix, effect_table

_CORRELATION_FEATURES = 200
# Results load whole, so only the top rows stay in the JSON. The full table goes to
# differential.csv.
REPORTED_FEATURES = 2000
_REPORTED_PAIRS = 20
# A heatmap of more than this is a picture of nothing, and the result is read over the network.
_BLOCK_FEATURES = 100
_BLOCK_SAMPLES = 300


def welch_table(positive: pd.DataFrame, negative: pd.DataFrame) -> pd.DataFrame:
    """Features with under two values in a group, or no variance, get NaN."""
    n1, n2 = positive.count(), negative.count()
    m1, m2 = positive.mean(), negative.mean()
    v1, v2 = positive.var(ddof=1), negative.var(ddof=1)
    difference = m1 - m2
    testable = (n1 >= 2) & (n2 >= 2) & (v1 + v2 > 0)
    n1, n2, v1, v2 = (column.where(testable) for column in (n1, n2, v1, v2))
    se1, se2 = v1 / n1, v2 / n2
    error = np.sqrt(se1 + se2)
    freedom = (se1 + se2) ** 2 / (se1**2 / (n1 - 1) + se2**2 / (n2 - 1))
    p_value = 2 * stats.t.sf((difference / error).abs(), freedom)
    margin = stats.t.ppf(0.975, freedom) * error
    pooled_sd = np.sqrt(((n1 - 1) * v1 + (n2 - 1) * v2) / (n1 + n2 - 2))
    small_sample_correction = 1 - 3 / (4 * (n1 + n2) - 9)
    table = pd.DataFrame(
        {
            "mean_positive": m1,
            "mean_negative": m2,
            "log2_fold_change": difference,
            "ci_low": difference - margin,
            "ci_high": difference + margin,
            "hedges_g": difference / pooled_sd * small_sample_correction,
            "p_value": p_value,
        }
    )
    tested = table["p_value"].notna()
    table["q_value"] = np.nan
    table.loc[tested, "q_value"] = stats.false_discovery_control(table.loc[tested, "p_value"])
    return table


def adjusted_table(values: pd.DataFrame, design: pd.DataFrame) -> pd.DataFrame:
    """linearmodel.effect_table in this engine's names: log2 fold change and Hedges' g."""
    table = effect_table(values, design)
    return table.rename(columns={"effect": "log2_fold_change", "standardised_effect": "hedges_g"})


def _covariate_design(
    units: pd.DataFrame, data: AnalysisData, categorical: Sequence[str], numeric: Sequence[str]
) -> pd.DataFrame:
    """One row per subject and class, in the order of `units`."""
    names = [*categorical, *numeric]
    per_unit = data.metadata[names].groupby([data.subjects.to_numpy(), data.labels.to_numpy()])
    if (per_unit.nunique() > 1).to_numpy().any():
        raise InvalidInputError(
            "A covariate differs between repeated samples of one subject, so it cannot be used"
        )
    covariates = per_unit.first().loc[units.index].set_axis(units.index)
    label = pd.Series(
        units.index.get_level_values("label").astype(float), index=units.index, name="label"
    )
    return design_matrix(label, covariates, categorical, numeric, unit="subjects")


def differential_analysis(
    data: AnalysisData,
    false_discovery_rate: float,
    categorical_covariates: Sequence[str] = (),
    numeric_covariates: Sequence[str] = (),
) -> DifferentialResult:
    """Subjects are the unit. Welch, or a linear model per feature with covariates."""
    keys = pd.MultiIndex.from_arrays([data.subjects, data.labels], names=["subject", "label"])
    units = data.log2.set_axis(keys).groupby(level=["subject", "label"]).mean()
    label = units.index.get_level_values("label")
    positive, negative = units[label == 1], units[label == 0]
    covariates = [*categorical_covariates, *numeric_covariates]
    if covariates:
        design = _covariate_design(units, data, categorical_covariates, numeric_covariates)
        table = adjusted_table(units, design)
        table["mean_positive"], table["mean_negative"] = positive.mean(), negative.mean()
        method = "Linear model per feature with Benjamini-Hochberg correction"
        assumptions = [
            "Residuals are roughly normal, with the same variance in both classes.",
            "Numeric covariates have a linear effect, and no covariate interacts with the class.",
            "Subjects are independent. Unlisted confounders are not adjusted for.",
        ]
    else:
        table = welch_table(positive, negative)
        method = "Welch's t-test with Benjamini-Hochberg correction"
        assumptions = [
            "Values are roughly normal within each class on the log2 scale.",
            "Subjects are independent. Batch and other covariates are not adjusted for.",
        ]
    if len(units) < len(data.log2):
        assumptions.append("Repeated samples were averaged within each subject and class.")
    if units.index.get_level_values("subject").has_duplicates:
        assumptions.append(
            "Some subjects are in both classes; the test ignores that pairing, "
            "so p-values are approximate."
        )
    rows = table.sort_values("p_value", kind="stable").rename_axis("feature_id").reset_index()
    kept = rows.head(REPORTED_FEATURES)
    # Object columns can hold None, which unlike NaN is valid JSON.
    records = kept.astype(object).where(kept.notna(), None).to_dict("records")
    return DifferentialResult(
        method=method,
        adjusted_for=covariates,
        positive_units=len(positive),
        negative_units=len(negative),
        tested_features=int(table["p_value"].notna().sum()),
        significant_features=int((table["q_value"] <= false_discovery_rate).sum()),
        false_discovery_rate=false_discovery_rate,
        assumptions=assumptions,
        features=[FeatureStatistic.model_validate(record) for record in records],
        features_in_table_only=max(len(rows) - len(kept), 0),
        full_table_csv=rows.to_csv(index=False).encode(),
    )


def strongest_correlations(log2: pd.DataFrame) -> CorrelationResult:
    variance = log2.var()
    chosen = variance[variance > 0].nlargest(_CORRELATION_FEATURES).index
    # Three values are the fewest for which a correlation is not trivially perfect.
    correlation = log2[chosen].corr(min_periods=3).to_numpy()
    first, second = np.triu_indices(len(chosen), k=1)
    values = correlation[first, second]
    usable = ~np.isnan(values)
    first, second, values = first[usable], second[usable], values[usable]
    order = np.argsort(-np.abs(values), kind="stable")[:_REPORTED_PAIRS]
    return CorrelationResult(
        features_considered=len(chosen),
        strongest_pairs=[
            CorrelatedPair(
                feature_a=str(chosen[first[i]]),
                feature_b=str(chosen[second[i]]),
                pearson_r=float(values[i]),
            )
            for i in order
        ],
    )


def expression_block(
    log2: pd.DataFrame,
    features: Sequence[str],
    labels: pd.Series,
    classes: tuple[str, str],
    seed: int,
) -> ExpressionBlock | None:
    """Standardised values for the heatmap, in clustered order. Only for looking at; no model uses
    it.
    """
    present = [name for name in features if name in log2.columns][:_BLOCK_FEATURES]
    if not present or len(log2) < 2:
        return None
    frame = log2.loc[:, present]
    drawn, sampled_from = frame, None
    if len(frame) > _BLOCK_SAMPLES:
        # Labelled, never silent: the analysis uses every sample, and only the picture is thinned.
        rows = np.random.default_rng(seed).choice(len(frame), _BLOCK_SAMPLES, replace=False)
        drawn, sampled_from = frame.iloc[np.sort(rows)], len(frame)
    values = drawn.to_numpy(dtype=float)
    values = np.where(np.isnan(values), np.nanmedian(values, axis=0), values)
    deviation = values.std(axis=0, ddof=1)
    values = (values - values.mean(axis=0)) / np.where(deviation > 0, deviation, 1.0)
    names = [str(name) for name in drawn.index]
    scaled = pd.DataFrame(values, index=names, columns=present)
    feature_order = clustered_order(values.T, present, metric="correlation")
    sample_order = clustered_order(values, names)
    block = scaled.loc[sample_order, feature_order]
    positive, negative = classes
    labelled = labels.loc[drawn.index]
    labelled.index = pd.Index(names)
    return ExpressionBlock(
        features=feature_order,
        sample_ids=sample_order,
        groups=[positive if labelled[name] else negative for name in sample_order],
        values=[[float(value) for value in block[feature]] for feature in feature_order],
        scale=(
            "standard deviations from the feature's own mean across the samples shown, after the "
            f"{len(present)} features the primary model used were taken from the analysed matrix"
        ),
        source=(
            f"every analysed sample ({len(frame)})"
            if sampled_from is None
            else f"{_BLOCK_SAMPLES} samples drawn at random from the {sampled_from} analysed"
        ),
        sampled_from=sampled_from,
    )


def principal_components(
    log2: pd.DataFrame,
    seed: int,
    count: int = 5,
    classes: tuple[str, str] | None = None,
    labels: pd.Series | None = None,
    batches: pd.Series | None = None,
) -> PcaResult:
    """PCA for plotting. Classes and batches only label the points."""
    present = log2.loc[:, log2.notna().any()]
    values = present.to_numpy()
    values = np.where(np.isnan(values), np.nanmedian(values, axis=0), values)
    deviation = values.std(axis=0, ddof=1)
    varying = values[:, deviation > 0]
    if not varying.size:
        return PcaResult(explained_variance_ratio=[], sample_ids=[], coordinates=[])
    scaled = (varying - varying.mean(axis=0)) / deviation[deviation > 0]
    pca = PCA(n_components=min(count, *scaled.shape), random_state=seed)
    coordinates = pca.fit_transform(scaled)
    groups: list[str] = []
    if classes is not None and labels is not None:
        positive, negative = classes
        groups = [positive if labels.loc[name] else negative for name in log2.index]
    return PcaResult(
        explained_variance_ratio=pca.explained_variance_ratio_.tolist(),
        sample_ids=[str(name) for name in log2.index],
        coordinates=coordinates.tolist(),
        groups=groups,
        batches=[] if batches is None else [str(batches.loc[name]) for name in log2.index],
    )
