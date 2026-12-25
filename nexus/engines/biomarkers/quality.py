"""Quality control."""

import numpy as np
import pandas as pd
from scipy import stats

from nexus.core.text import agree, many
from nexus.datasets.checks import Issue
from nexus.engines.biomarkers.preprocessing import AnalysisData
from nexus.engines.biomarkers.schemas import (
    GroupBatchCount,
    QualityReport,
    Quantiles,
    SampleQuality,
)

_OUTLIER_THRESHOLD = 3.5
_CONFOUNDING_THRESHOLD = 0.5
_IMBALANCE_THRESHOLD = 0.2


def quantiles(values: pd.Series) -> Quantiles:
    low, first, middle, third, high = np.nanquantile(values.to_numpy(), [0, 0.25, 0.5, 0.75, 1])
    return Quantiles(
        minimum=low, lower_quartile=first, median=middle, upper_quartile=third, maximum=high
    )


def robust_outliers(values: pd.Series) -> pd.Series:
    """Modified z-score above 3.5 (Iglewicz and Hoaglin)."""
    deviation = values - values.median()
    spread = deviation.abs().median()
    if spread == 0:
        return pd.Series(data=False, index=values.index)
    score: pd.Series = (0.6745 * deviation / spread).abs()
    return score.gt(_OUTLIER_THRESHOLD)


def cramers_v(first: pd.Series, second: pd.Series) -> float | None:
    """None if either column is constant."""
    table = pd.crosstab(first, second).to_numpy()
    smaller = min(table.shape) - 1
    if smaller == 0:
        return None
    statistic = stats.chi2_contingency(table, correction=False).statistic
    return float(min(1.0, np.sqrt(statistic / (table.sum() * smaller))))


def assess_quality(data: AnalysisData, positive: str, negative: str) -> QualityReport:
    issues: list[Issue] = []

    def warn(code: str, message: str) -> None:
        issues.append(Issue(severity="warning", code=code, message=message))

    missing = data.raw.isna()
    sample_median = data.log2.median(axis=1)
    outliers = robust_outliers(sample_median)
    # An all-missing feature has no variance to learn from either.
    zero_variance = int((data.raw.nunique() <= 1).sum())
    duplicates = data.profiles.duplicated(keep=False)
    positives = int(data.labels.sum())
    negatives = len(data.labels) - positives
    association = None if data.batches is None else cramers_v(data.batches, data.labels)

    if outliers.any():
        count = int(outliers.sum())
        warn(
            "outlier_samples",
            f"{many(count, 'sample')} {agree(count, 'has', 'have')} an unusual median expression",
        )
    if zero_variance:
        warn(
            "zero_variance",
            f"{many(zero_variance, 'feature')} {agree(zero_variance, 'does', 'do')} not vary and "
            f"{agree(zero_variance, 'is', 'are')} ignored by models",
        )
    if duplicates.any():
        same = int(duplicates.sum())
        warn(
            "duplicate_profiles",
            f"{many(same, 'sample')} {agree(same, 'has', 'have')} identical profiles",
        )
    if min(positives, negatives) / len(data.labels) < _IMBALANCE_THRESHOLD:
        warn("class_imbalance", f"Classes are imbalanced: {positives} {positive}, {negatives} "
             f"{negative}")  # fmt: skip
    if association is not None and association > _CONFOUNDING_THRESHOLD:
        warn(
            "batch_confounding",
            f"Batch and label are associated (Cramér's V {association:.2f}), so batch effects "
            "can look like biological differences",
        )
    if data.excluded_samples:
        warn("excluded_samples", f"{data.excluded_samples} samples with other labels were ignored")

    samples = pd.DataFrame(
        {
            "sample_id": data.raw.index,
            "missing_fraction": missing.mean(axis=1).to_numpy(),
            "zero_fraction": (data.raw == 0).mean(axis=1).to_numpy(),
            "median_expression": sample_median.to_numpy(),
            "outlier": outliers.to_numpy(),
        }
    )
    counts: list[GroupBatchCount] = []
    if data.batches is not None:
        named = pd.Series(np.where(data.labels.to_numpy() == 1, positive, negative))
        table = pd.crosstab(data.batches.reset_index(drop=True), named)
        # Cells of zero are kept: a batch holding none of one group is the thing worth seeing.
        block = table.to_numpy()
        for row, batch in enumerate(table.index):
            for column, group in enumerate(table.columns):
                counts.append(
                    GroupBatchCount(
                        batch=str(batch), group=str(group), samples=int(block[row, column])
                    )
                )

    return QualityReport(
        sample_count=len(data.raw),
        subject_count=data.subjects.nunique(),
        feature_count=data.raw.shape[1],
        class_counts={positive: positives, negative: negatives},
        missing_fraction=float(missing.to_numpy().mean()),
        zero_variance_features=zero_variance,
        duplicate_profile_samples=[str(name) for name in duplicates.index[duplicates]],
        feature_mean_distribution=quantiles(data.log2.mean()),
        feature_sd_distribution=quantiles(data.log2.std()),
        batch_label_association=association,
        group_batch_counts=counts,
        samples=[SampleQuality.model_validate(row) for row in samples.to_dict("records")],
        issues=issues,
    )
