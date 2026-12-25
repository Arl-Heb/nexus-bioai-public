"""Turn distances into a 2D map. The axes mean nothing, only the gaps between points do."""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, Field

Floats = NDArray[np.float64]

MAXIMUM_POINTS = 3_000
"""Above this the eigendecomposition costs more than the picture is worth.

Measured on this machine: 0.4 s at 1,500 points, 2.3 s at 3,000, and the matrix itself is
72 MB at 3,000. The cost is cubic, so the next step up is minutes rather than seconds.
"""


def principal_coordinates(distances: Floats, axes: int) -> tuple[Floats, Floats, float]:
    """Classical MDS.

    Returns coordinates, the share of positive eigenvalues per axis, and the share that is negative.
    A big negative share means the flat picture is losing something.

    Nothing is added to the distances first. Lingoes' and Cailliez' constants, which make a
    dissimilarity Euclidean so every axis comes out real, were built and measured against this;
    decision 206 says what they did, which on Bray-Curtis was nothing to the picture.
    """
    squared = distances**2
    samples = len(squared)
    centring = np.eye(samples) - np.ones((samples, samples)) / samples
    gram = -0.5 * centring @ squared @ centring
    values, vectors = np.linalg.eigh(gram)
    order = np.argsort(values)[::-1]
    values, vectors = values[order], vectors[:, order]
    positive = values > 1e-12
    coordinates = vectors[:, positive] * np.sqrt(values[positive])
    explained = values[positive] / values[positive].sum()
    total = np.abs(values).sum()
    # Negating a sum of nothing gives -0.0, which prints as a negative share.
    negative = -values[values < 0].sum() / total if total and (values < 0).any() else 0.0
    kept = min(axes, coordinates.shape[1])
    return coordinates[:, :kept], explained[:kept], float(negative)


@dataclass(frozen=True)
class Placement:
    names: tuple[str, ...]
    coordinates: tuple[tuple[float, ...], ...]
    explained_fraction: tuple[float, ...]
    negative_eigenvalue_fraction: float


def place(names: list[str], distances: Floats, axes: int = 2) -> Placement | None:
    """None when there are too few or too many points."""
    if len(names) < 3 or len(names) > MAXIMUM_POINTS:
        return None
    coordinates, explained, negative = principal_coordinates(distances, axes)
    if coordinates.shape[1] < 2:
        return None
    return Placement(
        names=tuple(names),
        coordinates=tuple(tuple(float(value) for value in row) for row in coordinates),
        explained_fraction=tuple(float(value) for value in explained),
        negative_eigenvalue_fraction=negative,
    )


class SimilarityMap(BaseModel):
    method: str
    distance: str = Field(description="What the distance between two items means")
    names: list[str]
    coordinates: list[list[float]]
    labels: list[str] = Field(
        default_factory=list, description="A grouping of each item, in the order of names"
    )
    label_name: str = Field(default="Group", description="What that grouping is called")
    explained_fraction: list[float]
    negative_eigenvalue_fraction: float = Field(
        description="Share of the total absolute eigenvalue that is negative, which no flat "
        "picture can hold; one minus Tanimoto and Bray-Curtis both give some"
    )


def similarity_map(
    names: list[str],
    distances: Floats,
    *,
    distance: str,
    labels: Mapping[str, str] | None = None,
    label_name: str = "Group",
) -> SimilarityMap | None:
    """None when there is nothing to draw."""
    placement = place(names, distances)
    if placement is None:
        return None
    return SimilarityMap(
        method="Classical multidimensional scaling",
        distance=distance,
        names=list(placement.names),
        coordinates=[list(row) for row in placement.coordinates],
        labels=[(labels or {}).get(name, "") for name in placement.names] if labels else [],
        label_name=label_name,
        explained_fraction=list(placement.explained_fraction),
        negative_eigenvalue_fraction=placement.negative_eigenvalue_fraction,
    )
