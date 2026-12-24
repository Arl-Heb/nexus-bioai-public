"""Link objects between the frames of a time series.

Uses the Hungarian algorithm, since nearest neighbour swaps objects that pass close by. It knows
positions and areas: pairing is one object to one object, and an object that became two, or two
that became one, are reported as that rather than paired. If two objects pass closer than they
move per frame, their identities can still swap.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment

# A track seen in fewer frames than this is not reported: two positions give a displacement
# but no evidence that the two were the same object.
MIN_TRACK_FRAMES = 3

# How far the areas either side of a division or a join may be from each other, as a share.
# Nothing is lost when an object divides, but segmenting one that is pinching in two is noisy,
# and the frame before the parts separate holds them as one blob with a waist.
AREA_TOLERANCE = 0.35


@dataclass(frozen=True)
class Track:
    identifier: int
    first_frame: int
    frames: tuple[int, ...]
    rows: tuple[float, ...]
    columns: tuple[float, ...]
    areas: tuple[float, ...]
    parent: int | None = None
    """The track this one appeared out of, where an object became two and the areas agree.
    Only ever set when divisions were followed, and never more than a reading of what the
    pixels did: two objects that touched and parted look exactly like this."""
    merged_into: int | None = None
    """The track this one ran into, where two objects became one and the areas agree. Same
    caution: two objects that merely overlap are segmented as one."""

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


def _lineage(
    before: NDArray[np.float64],
    before_areas: NDArray[np.float64],
    after: NDArray[np.float64],
    after_areas: NDArray[np.float64],
    matched: Sequence[tuple[int, int]],
    current: dict[int, int],
    maximum_step: float,
) -> tuple[dict[int, int], dict[int, int]]:
    """What the one-to-one pairing could not say: which new object came out of which old one,
    and which old one ran into which new.

    Returns the parent track of each unpaired new object, and for each track that ended, the
    track that absorbed it. Both rest on the areas agreeing, which is what separates a division
    from an object that simply arrived next door.
    """
    # Which new object each paired old one became, and the other way round.
    became = {old_index: new_index for old_index, new_index in matched if old_index in current}
    came_from = {new_index: old_index for old_index, new_index in became.items()}
    daughters: dict[int, int] = {}
    for new_index in range(len(after)):
        if new_index in came_from:
            continue
        best: tuple[float, int] | None = None
        for sibling, old_index in came_from.items():
            parent_area = float(before_areas[old_index])
            if parent_area <= 0:
                continue
            # The two parts of something that has just divided are still inside the footprint
            # it had, so the parent's own width is the distance to allow between them, not the
            # step, which is about how far a whole object travels.
            width = 2.0 * float(np.sqrt(parent_area / np.pi))
            apart = float(np.hypot(*(after[new_index] - after[sibling])))
            from_parent = float(np.hypot(*(after[new_index] - before[old_index])))
            if apart > width or from_parent > maximum_step:
                continue
            together = float(after_areas[new_index] + after_areas[sibling])
            if abs(together - parent_area) > AREA_TOLERANCE * parent_area:
                continue
            if best is None or apart < best[0]:
                best = (apart, current[old_index])
        if best is not None:
            daughters[new_index] = best[1]
    absorbed: dict[int, int] = {}
    for old_index in range(len(before)):
        if old_index not in current or old_index in became:
            continue
        for new_index, other_old in came_from.items():
            moved = float(np.hypot(*(after[new_index] - before[old_index])))
            if moved > maximum_step:
                continue
            together = float(before_areas[old_index] + before_areas[other_old])
            blob = float(after_areas[new_index])
            if blob <= 0 or abs(blob - together) > AREA_TOLERANCE * together:
                continue
            absorbed[current[old_index]] = current[other_old]
            break
    return daughters, absorbed


def link(
    centroids: Sequence[NDArray[np.float64]],
    areas: Sequence[NDArray[np.float64]],
    maximum_step: float,
    predict: bool = False,
    follow_divisions: bool = False,
) -> list[Track]:
    """Join objects into tracks, longest first. A track ends when its object is missed; gaps aren't
    closed.

    `areas` must be in the same order as `centroids`. With `predict`, an object is looked for
    where its own speed and direction would have carried it rather than where it was, which is
    what tells two objects apart as they pass. With `follow_divisions`, an object that became
    two, or two that became one, are recorded on the tracks involved instead of simply starting
    and ending them.
    """
    if len(centroids) != len(areas):
        raise ValueError("every frame needs both its centroids and its areas")
    growing: dict[int, list[tuple[int, float, float, float]]] = {}
    current: dict[int, int] = {}
    velocity: dict[int, tuple[float, float]] = {}
    parents: dict[int, int] = {}
    joined: dict[int, int] = {}
    next_identifier = 0
    for frame, (places, sizes) in enumerate(zip(centroids, areas, strict=True)):
        if len(places) != len(sizes):
            raise ValueError(f"frame {frame} has {len(places)} objects and {len(sizes)} areas")
        if frame == 0:
            matched: list[tuple[int, int]] = []
        else:
            previous = np.asarray(centroids[frame - 1], dtype=float)
            if predict:
                previous = previous + np.asarray(
                    [
                        velocity.get(current.get(index, -1), (0.0, 0.0))
                        for index in range(len(previous))
                    ],
                    dtype=float,
                ).reshape(-1, 2)
            matched = _match(previous, places, maximum_step)
        carried = {second: current[first] for first, second in matched if first in current}
        daughters: dict[int, int] = {}
        if follow_divisions and frame:
            found, absorbed = _lineage(
                np.asarray(centroids[frame - 1], dtype=float),
                np.asarray(areas[frame - 1], dtype=float),
                np.asarray(places, dtype=float),
                np.asarray(sizes, dtype=float),
                matched,
                current,
                maximum_step,
            )
            daughters = found
            joined.update(absorbed)
        started: dict[int, int] = {}
        moved: dict[int, tuple[float, float]] = {}
        for index, (place, size) in enumerate(zip(places, sizes, strict=True)):
            identifier = carried.get(index)
            if identifier is None:
                identifier = next_identifier
                next_identifier += 1
                growing[identifier] = []
                if index in daughters:
                    parents[identifier] = daughters[index]
            steps = growing[identifier]
            if steps:
                moved[identifier] = (
                    float(place[0]) - steps[-1][1],
                    float(place[1]) - steps[-1][2],
                )
            steps.append((frame, float(place[0]), float(place[1]), float(size)))
            started[index] = identifier
        current = started
        velocity = moved
    tracks = [
        Track(
            identifier=identifier,
            first_frame=steps[0][0],
            frames=tuple(step[0] for step in steps),
            rows=tuple(step[1] for step in steps),
            columns=tuple(step[2] for step in steps),
            areas=tuple(step[3] for step in steps),
            parent=parents.get(identifier),
            merged_into=joined.get(identifier),
        )
        for identifier, steps in growing.items()
    ]
    return sorted(tracks, key=lambda track: (-track.length, track.first_frame))
