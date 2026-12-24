"""One least-squares fit per column, with covariates. For the biomarker and microbiome engines."""

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy import stats

from nexus.core.errors import InvalidInputError

EFFECT_COLUMNS = ("effect", "ci_low", "ci_high", "standardised_effect", "p_value")


def effect_table(values: pd.DataFrame, design: pd.DataFrame, label: str = "label") -> pd.DataFrame:
    """Effect of the `label` column on each column of `values`.

    Missing values are dropped per column. Columns that can't be tested come back as NaN and are
    left out of the FDR.
    """
    table = pd.DataFrame(np.nan, index=values.columns, columns=list(EFFECT_COLUMNS))
    matrix, predictors = values.to_numpy(dtype=float), design.to_numpy(dtype=float)
    position = design.columns.get_loc(label)
    present = ~np.isnan(matrix)
    # Columns with the same missing rows share one fit.
    patterns, members = np.unique(present, axis=1, return_inverse=True)
    for index in range(patterns.shape[1]):
        rows, columns = patterns[:, index], np.flatnonzero(members == index)
        x, y = predictors[rows], matrix[np.ix_(rows, columns)]
        freedom = len(x) - np.linalg.matrix_rank(x)
        without_label = np.delete(x, position, axis=1)
        if freedom < 1 or np.linalg.matrix_rank(without_label) == np.linalg.matrix_rank(x):
            continue
        inverse = np.linalg.pinv(x)
        coefficients = inverse @ y
        variance = ((y - x @ coefficients) ** 2).sum(axis=0) / freedom
        # Rounding leaves a tiny residual even when a column is constant.
        usable = variance > 1e-20
        effect = coefficients[position]
        error = np.sqrt(variance * (inverse[position] ** 2).sum())
        with np.errstate(divide="ignore", invalid="ignore"):
            estimates = np.column_stack(
                [
                    effect,
                    effect - stats.t.ppf(0.975, freedom) * error,
                    effect + stats.t.ppf(0.975, freedom) * error,
                    effect / np.sqrt(variance) * (1 - 3 / (4 * freedom - 1)),
                    2 * stats.t.sf(np.abs(effect / error), freedom),
                ]
            )
        estimates[~usable] = np.nan
        table.iloc[columns] = estimates
    tested = table["p_value"].notna()
    table["q_value"] = np.nan
    table.loc[tested, "q_value"] = stats.false_discovery_control(table.loc[tested, "p_value"])
    return table


def design_matrix(
    label: pd.Series,
    covariates: pd.DataFrame,
    categorical: Sequence[str] = (),
    numeric: Sequence[str] = (),
    unit: str = "samples",
) -> pd.DataFrame:
    """Intercept, label as 0/1, then the covariates.

    Refuses a design with too few rows, or one where a covariate already decides the label.
    """
    design = pd.DataFrame({"intercept": 1.0, "label": label.astype(float)}, index=label.index)
    for name in numeric:
        values = pd.to_numeric(covariates[name], errors="coerce").astype(float)
        if not np.isfinite(values).all():
            raise InvalidInputError(f"The covariate {name!r} is not numeric")
        design[f"numeric:{name}"] = (values - values.mean()) / (values.std() or 1.0)
    for name in categorical:
        dummies = pd.get_dummies(covariates[name], drop_first=True, dtype=float)
        design = design.join(dummies.add_prefix(f"category:{name}:"))
    if len(design) - np.linalg.matrix_rank(design) < 1:
        raise InvalidInputError(f"There are too few {unit} for this many covariates")
    if np.linalg.matrix_rank(design.drop(columns="label")) == np.linalg.matrix_rank(design):
        raise InvalidInputError(
            "The groups cannot be separated from the covariates, for example because every "
            "batch contains only one group. No adjustment can fix this design."
        )
    return design
