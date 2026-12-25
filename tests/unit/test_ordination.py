"""Placing items from their distances, shared by the engines that have distances."""

import math

import numpy as np
import pytest
from scipy.spatial.distance import squareform

from nexus.engines.ordination import MAXIMUM_POINTS, place, principal_coordinates, similarity_map


def ring(count: int, radius: float = 1.0) -> np.ndarray:
    angles = np.linspace(0, 2 * np.pi, count, endpoint=False)
    return np.column_stack([radius * np.cos(angles), radius * np.sin(angles)])


def distances_of(points: np.ndarray) -> np.ndarray:
    return np.asarray(
        squareform(
            np.sqrt(((points[:, None, :] - points[None, :, :]) ** 2).sum(axis=2))[
                np.triu_indices(len(points), 1)
            ]
        )
    )


def test_euclidean_distances_are_reproduced_exactly() -> None:
    """Classical scaling is exact when the distances came from a flat arrangement."""
    points = ring(8)
    original = distances_of(points)
    coordinates, explained, negative = principal_coordinates(original, axes=2)
    recovered = distances_of(coordinates)
    assert np.allclose(recovered, original, atol=1e-8)
    assert negative == pytest.approx(0.0, abs=1e-9)
    assert sum(explained) == pytest.approx(1.0)


def test_a_map_needs_three_points_and_two_axes() -> None:
    points = ring(2)
    assert place(["a", "b"], distances_of(points)) is None
    # Three points on one line have a second axis of zero length, which is no map.
    collinear = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
    assert place(["a", "b", "c"], distances_of(collinear)) is None


def test_too_many_points_are_refused_rather_than_drawn_slowly() -> None:
    names = [str(index) for index in range(MAXIMUM_POINTS + 1)]
    assert place(names, np.zeros((len(names), len(names)))) is None


def test_a_map_carries_each_item_s_group_in_the_order_of_its_names() -> None:
    names = ["c", "a", "b"]
    built = similarity_map(
        names,
        distances_of(ring(3)),
        distance="One minus their similarity",
        labels={"a": "Cluster 1", "b": "Cluster 1"},
        label_name="Cluster",
    )
    assert built is not None
    assert built.names == names
    assert built.labels == ["", "Cluster 1", "Cluster 1"]
    assert built.label_name == "Cluster"
    assert built.distance == "One minus their similarity"
    assert len(built.coordinates[0]) == 2


def test_structure_a_plane_cannot_hold_shows_in_the_axes() -> None:
    """Four points all one apart need three dimensions, so no axis holds much of them."""
    simplex = np.array(
        [[0.0, 1.0, 1.0, 1.0], [1.0, 0.0, 1.0, 1.0], [1.0, 1.0, 0.0, 1.0], [1.0, 1.0, 1.0, 0.0]]
    )
    built = place(["a", "b", "c", "d"], simplex)
    assert built is not None
    assert built.explained_fraction[0] == pytest.approx(1 / 3)
    # The arrangement is Euclidean in three dimensions, so nothing is lost to a negative
    # eigenvalue; what the picture loses is the third axis it cannot draw.
    assert built.negative_eigenvalue_fraction == pytest.approx(0.0, abs=1e-9)


def test_the_negative_share_of_a_flat_arrangement_is_not_a_negative_zero() -> None:
    """Negating the sum of an empty selection gives -0.0, which a report prints with its sign."""
    simplex = np.array(
        [[0.0, 1.0, 1.0, 1.0], [1.0, 0.0, 1.0, 1.0], [1.0, 1.0, 0.0, 1.0], [1.0, 1.0, 1.0, 0.0]]
    )
    built = place(["a", "b", "c", "d"], simplex)
    assert built is not None
    assert built.negative_eigenvalue_fraction == 0.0
    assert math.copysign(1.0, built.negative_eigenvalue_fraction) == 1.0
    assert f"{built.negative_eigenvalue_fraction:.1%}" == "0.0%"
