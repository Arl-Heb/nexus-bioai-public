"""Link objects between the frames of a time series.

Uses the Hungarian algorithm, since nearest neighbour swaps objects that pass close by. It only
knows positions: no splits, no merges, no motion prediction. If two objects pass closer than they
move per frame, their identities can swap.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment

# A track seen in fewer frames than this is not reported: two positions give a displacement
# but no evidence that the two were the same object.
MIN_TRACK_FRAMES = 3


@dataclass(frozen=True)
class Track:
    identifier: int
    first_frame: int
    frames: tuple[int, ...]
    rows: tuple[float, ...]
    columns: tuple[float, ...]
    areas: tuple[float, ...]

    @property
    def length(self) -> int:
        return len(self.frames)

    @property
    def path_length(self) -> float:
        """In pixels."""
        return float(
            np.sum(np.hypot(np.diff(np.asarray(self.rows)), np.diff(np.asarray(self.columns))))
        )

    @property
    def displacement(self) -> float:
        """Start to end, in pixels."""
        return float(np.hypot(self.rows[-1] - self.rows[0], self.columns[-1] - self.columns[0]))

    @property
    def mean_step(self) -> float:
        """Pixels per frame."""
        steps = max(self.length - 1, 1)
        return self.path_length / steps

    @property
    def straightness(self) -> float:
        """1 is a straight line, 0 ends up where it began."""
        path = self.path_length
        return self.displacement / path if path > 0 else 0.0

    @property
    def mean_area(self) -> float:
        return float(np.mean(self.areas))


def _match(
    first: NDArray[np.float64], second: NDArray[np.float64], maximum_step: float
) -> list[tuple[int, int]]:
    """Pairs that minimise the total distance, dropping any that are too far apart."""
    if not len(first) or not len(second):
        return []
    distances = np.hypot(
        first[:, 0][:, None] - second[:, 0][None, :],
        first[:, 1][:, None] - second[:, 1][None, :],
    )
    # A pair beyond the step is made expensive rather than impossible, so that the algorithm
    # always has a solution; the pairs it chooses are then filtered by the step itself.
    cost = np.where(distances <= maximum_step, distances, maximum_step * 1e6)
    rows, columns = linear_sum_assignment(cost)
    return [
        (int(row), int(column))
        for row, column in zip(rows, columns, strict=True)
        if distances[row, column] <= maximum_step
    ]


def link(
    centroids: Sequence[NDArray[np.float64]],
    areas: Sequence[NDArray[np.float64]],
    maximum_step: float,
) -> list[Track]:
    """Join objects into tracks, longest first. A track ends when its object is missed; gaps aren't
    closed.

    `areas` must be in the same order as `centroids`.
    """
    if len(centroids) != len(areas):
        raise ValueError("every frame needs both its centroids and its areas")
    growing: dict[int, list[tuple[int, float, float, float]]] = {}
    current: dict[int, int] = {}
    next_identifier = 0
    for frame, (places, sizes) in enumerate(zip(centroids, areas, strict=True)):
        if len(places) != len(sizes):
            raise ValueError(f"frame {frame} has {len(places)} objects and {len(sizes)} areas")
        if frame == 0:
            matched: list[tuple[int, int]] = []
        else:
            matched = _match(np.asarray(centroids[frame - 1], dtype=float), places, maximum_step)
        carried = {second: current[first] for first, second in matched if first in current}
        started: dict[int, int] = {}
        for index, (place, size) in enumerate(zip(places, sizes, strict=True)):
            identifier = carried.get(index)
            if identifier is None:
                identifier = next_identifier
                next_identifier += 1
                growing[identifier] = []
            growing[identifier].append((frame, float(place[0]), float(place[1]), float(size)))
            started[index] = identifier
        current = started
    tracks = [
        Track(
            identifier=identifier,
            first_frame=steps[0][0],
            frames=tuple(step[0] for step in steps),
            rows=tuple(step[1] for step in steps),
            columns=tuple(step[2] for step in steps),
            areas=tuple(step[3] for step in steps),
        )
        for identifier, steps in growing.items()
    ]
    return sorted(tracks, key=lambda track: (-track.length, track.first_frame))
