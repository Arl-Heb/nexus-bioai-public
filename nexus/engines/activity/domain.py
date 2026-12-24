"""Applicability domain: how close a compound is to the nearest one in training. Crude, but it flags
extrapolation.
"""

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from nexus import chem
from nexus.datasets.compounds import Compound

Similarities = NDArray[np.float64]


def fingerprints(compounds: Sequence[Compound]) -> list[chem.Fingerprint]:
    return [chem.fingerprint(item.molecule) for item in compounds]


def nearest_similarity(
    query: Sequence[chem.Fingerprint], reference: Sequence[chem.Fingerprint]
) -> Similarities:
    """Tanimoto similarity to the closest reference compound."""
    if not reference:
        return np.zeros(len(query), dtype=np.float64)
    reference_list = list(reference)
    return np.array(
        [max(chem.bulk_tanimoto(item, reference_list)) for item in query], dtype=np.float64
    )
