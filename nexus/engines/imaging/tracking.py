"""Link objects between the frames of a time series.

Uses the Hungarian algorithm, since nearest neighbour swaps objects that pass close by. It knows
positions and areas: pairing is one object to one object, and an object that became two, or two
that became one, are reported as that rather than paired. If two objects pass closer than they
move per frame, their identities can still swap.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import stats
from scipy.optimize import linear_sum_assignment

# A track seen in fewer frames than this is not reported: two positions give a displacement
# but no evidence that the two were the same object.
MIN_TRACK_FRAMES = 3

# How far the areas either side of a division or a join may be from each other, as a share.
# Nothing is lost when an object divides, but segmenting one that is pinching in two is noisy,
# and the frame before the parts separate holds them as one blob with a waist.
AREA_TOLERANCE = 0.35
TOUCH_MEMORY = 6
"""Frames an object that disappeared into another is still expected to come out of it."""

# Below this many frames a slope is a line through almost nothing: with 3 frames one noisy
# segmentation sets the whole rate.
LEAST_FRAMES_FOR_GROWTH = 5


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
    paused: tuple[int, ...] = ()
    """Frames this track spent inside another object, between running into it and coming out
    again at the area it went in with. Its frames skip those, so a step across the gap is
    several frames long."""

    @property
    def length(self) -> int:
        return len(self.frames)

    @property
    def area_per_frame(self) -> float | None:
        """Least-squares change in area per frame, in pixels. None where the track is too short.

        The frames a track spent inside another object are missing from its own, and the fit
        uses the frame numbers rather than their order, so a gap costs no more than the moments
        it holds.
        """
        if len(self.frames) < LEAST_FRAMES_FOR_GROWTH:
            return None
        moments = np.asarray(self.frames, dtype=float)
        if float(moments.std()) == 0.0:
            return None
        areas = np.asarray(self.areas, dtype=float)
        centred = moments - moments.mean()
        return float((centred @ (areas - areas.mean())) / (centred @ centred))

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
    waiting: Mapping[int, tuple[int, float, tuple[float, float]]] | None = None,
) -> tuple[dict[int, int], dict[int, int], dict[int, int]]:
    """What the one-to-one pairing could not say: which new object came out of which old one,
    and which old one ran into which new.

    Returns the parent track of each unpaired new object, for each track that ended the track
    that absorbed it, and any track that was waiting inside another and has come out again. All
    three rest on the areas agreeing, which is what separates a division from an object that
    simply arrived next door.

    ``waiting`` holds the tracks that ran into another one and have not come out: the track, the
    frame it went in, the area it had, and where it was. An object that appears beside the one
    that absorbed it, at the area it went in with, is that track coming back rather than a new
    daughter (decision 219).
    """
    # Which new object each paired old one became, and the other way round.
    became = {old_index: new_index for old_index, new_index in matched if old_index in current}
    came_from = {new_index: old_index for old_index, new_index in became.items()}
    daughters: dict[int, int] = {}
    resumed: dict[int, int] = {}
    for new_index in range(len(after)):
        if new_index in came_from:
            continue
        back = _came_back(
            after[new_index],
            float(after_areas[new_index]),
            waiting,
            maximum_step,
            set(resumed.values()),
        )
        if back is not None:
            resumed[new_index] = back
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
    return daughters, absorbed, resumed


def _came_back(
    place: NDArray[np.float64],
    area: float,
    waiting: Mapping[int, tuple[int, float, tuple[float, float]]] | None,
    maximum_step: float,
    claimed: set[int],
) -> int | None:
    """Which track that went into another object this new object is, if it is one of them.

    The area it went in with is what identifies it: two objects that overlapped come apart at
    the areas they had, while a division's daughters are each a part of their parent.
    """
    if not waiting or area <= 0:
        return None
    best: tuple[float, int] | None = None
    for track, (_, held, where) in waiting.items():
        if track in claimed:
            continue
        if held <= 0 or abs(area - held) > AREA_TOLERANCE * held:
            continue
        # It cannot have travelled further than its own steps while it was out of sight.
        apart = float(np.hypot(place[0] - where[0], place[1] - where[1]))
        if apart > maximum_step * 2.0:
            continue
        if best is None or apart < best[0]:
            best = (apart, track)
    return best[1] if best is not None else None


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
    # Tracks that ran into another object and may still come out of it: the frame they went in,
    # the area they had, and where they were when they went.
    waiting: dict[int, tuple[int, float, tuple[float, float]]] = {}
    paused: dict[int, list[int]] = {}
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
            found, absorbed, resumed = _lineage(
                np.asarray(centroids[frame - 1], dtype=float),
                np.asarray(areas[frame - 1], dtype=float),
                np.asarray(places, dtype=float),
                np.asarray(sizes, dtype=float),
                matched,
                current,
                maximum_step,
                waiting,
            )
            daughters = found
            joined.update(absorbed)
            for index, track in resumed.items():
                # It was never a new object: it is the one that went in, carrying on.
                carried[index] = track
                went_in = waiting.pop(track)[0]
                paused.setdefault(track, []).extend(range(went_in, frame))
                joined.pop(track, None)
            for track, into in absorbed.items():
                last = growing[track][-1]
                waiting[track] = (frame, last[3], (last[1], last[2]))
                del into
            for track in [
                track
                for track, (went_in, _, _) in waiting.items()
                if frame - went_in > TOUCH_MEMORY
            ]:
                del waiting[track]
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
            paused=tuple(paused.get(identifier, ())),
        )
        for identifier, steps in growing.items()
    ]
    return sorted(tracks, key=lambda track: (-track.length, track.first_frame))


@dataclass(frozen=True)
class Growth:
    """Whether the objects changed size over the frames, taking each track as one observation."""

    tracks: int
    median: float
    mean: float
    statistic: float
    p_value: float
    rates: tuple[float, ...]


def growth_over_frames(tracks: Sequence[Track]) -> Growth | None:
    """One rate per track, then a one-sample t test on those rates.

    The unit is the track and not the frame on purpose: a track's areas are its own object
    measured again and again, and counting them as independent would call a rate real in any
    cohort large enough.
    """
    rates = [track.area_per_frame for track in tracks]
    usable = [rate for rate in rates if rate is not None]
    if len(usable) < 3:
        return None
    values = np.asarray(usable, dtype=float)
    statistic, p_value = stats.ttest_1samp(values, 0.0)
    return Growth(
        tracks=len(usable),
        median=float(np.median(values)),
        mean=float(values.mean()),
        statistic=float(statistic),
        p_value=float(p_value),
        rates=tuple(float(value) for value in values),
    )
