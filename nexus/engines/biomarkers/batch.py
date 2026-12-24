"""Batch correction, fitted on training rows only.

The class stays in the model so the real difference isn't removed with the batch. Samples from a
batch we've never seen are left alone.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from nexus.core.errors import InvalidInputError


@dataclass(frozen=True)
class BatchCorrection:
    offsets: pd.DataFrame
    reference: str

    @property
    def batches(self) -> list[str]:
        return [str(name) for name in self.offsets.index]

    def apply(self, values: pd.DataFrame, batches: pd.Series) -> tuple[pd.DataFrame, int]:
        """Returns the values, and which rows were left alone."""
        known = self.offsets.reindex(columns=values.columns).fillna(0.0)
        names = batches.astype("string").to_numpy()
        shift = np.zeros(values.shape, dtype=float)
        untouched = 0
        for position, name in enumerate(names):
            if name in known.index:
                shift[position] = known.loc[name].to_numpy(dtype=float)
            else:
                untouched += 1
        return pd.DataFrame(values.to_numpy() - shift, values.index, values.columns), untouched


def fit_batch_correction(
    values: pd.DataFrame, batches: pd.Series, labels: pd.Series
) -> BatchCorrection:
    """Least squares with the class in the model. The first batch is the reference; which one
    doesn't matter.
    """
    names = batches.astype("string")
    levels = sorted({str(name) for name in names.dropna()})
    if len(levels) < 2:
        raise InvalidInputError(
            "The batch column names one batch, so there is no batch difference to remove"
        )
    for level in levels:
        if labels[names.to_numpy() == level].nunique() < 2:
            raise InvalidInputError(
                f"Batch {level!r} holds only one class, so its shift cannot be told from the "
                "difference between the classes. No correction can fix this design"
            )
    reference, others = levels[0], levels[1:]
    design = np.column_stack(
        [
            np.ones(len(values)),
            labels.to_numpy(dtype=float),
            *[(names.to_numpy() == level).astype(float) for level in others],
        ]
    )
    coefficients = np.linalg.pinv(design) @ values.to_numpy(dtype=float)
    offsets = pd.DataFrame(
        np.vstack([np.zeros(values.shape[1]), coefficients[2:]]),
        index=pd.Index([reference, *others], name="batch"),
        columns=values.columns,
    )
    return BatchCorrection(offsets=offsets, reference=reference)
