"""Look for text burned into the pixels, because a DICOM's BurnedInAnnotation flag can be wrong.

No OCR. It looks for rows of small marks on one baseline at an extreme of the intensity range. Text
under about 14 px is often missed, so finding nothing doesn't prove there's nothing (decision 155).
"""

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage

# A mark darker or brighter than this share of the range counts as drawn on rather than
# photographed. Text burned into an image is written at an extreme; tissue rarely is.
_EXTREME = 0.80
# Glyph shapes, in pixels. Smaller than this is noise; larger is a structure in the image.
_MIN_HEIGHT = 5
_MAX_HEIGHT = 48
# A glyph is taller than it is wide, within reason: 'm' and 'w' are wider, '-' is not a glyph.
_MAX_ASPECT = 2.2
# A glyph fills some of its own box but not all of it: a solid block is a region, not a letter.
_MIN_FILLED = 0.12
_MAX_FILLED = 0.95
# Letters have gaps in their box, discs fill about four fifths of it.
_FILLED_ON_A_LINE = 0.72
# Marks on one line: how much of their height must overlap for them to share a baseline.
_BASELINE_OVERLAP = 0.55
# Widest gap between letters, as a multiple of their height.
_MAX_GAP = 1.2
# Names, dates and record numbers are longer than four characters. Fewer marks than this is usually
# specks.
_MARKS_IN_A_LINE = 5
# Letters of a line stand on the same baseline and are near enough the same height. Both are
# measured as a spread relative to the line's own height, which is what makes them scale free.
_BASELINE_SPREAD = 0.22
_HEIGHT_SPREAD = 0.3


@dataclass(frozen=True)
class TextLine:
    marks: int
    top: int
    left: int
    bottom: int
    right: int

    def where(self, rows: int, columns: int) -> str:
        """Rough position, in words."""
        vertical = ("top", "middle", "bottom")[min(2, int(3 * (self.top + self.bottom) / 2 / rows))]
        across = ("left", "centre", "right")[
            min(2, int(3 * (self.left + self.right) / 2 / columns))
        ]
        return f"{vertical} {across}"


@dataclass
class TextFound:
    lines: list[TextLine] = field(default_factory=list)

    @property
    def found(self) -> bool:
        return bool(self.lines)

    def describe(self, rows: int, columns: int) -> str:
        places = sorted({line.where(rows, columns) for line in self.lines})
        marks = sum(line.marks for line in self.lines)
        return (
            f"{len(self.lines)} line{'s' if len(self.lines) > 1 else ''} of {marks} marks at the "
            + ", ".join(places)
        )


def _marks(plane: NDArray[np.float64]) -> list[tuple[int, int, int, int, float]]:
    """Boxes of glyph-shaped marks at either extreme, and how full each one is."""
    low, high = float(np.min(plane)), float(np.max(plane))
    if high - low <= 0:
        return []
    scaled = (plane - low) / (high - low)
    boxes: list[tuple[int, int, int, int, float]] = []
    for mask in (scaled >= _EXTREME, scaled <= 1 - _EXTREME):
        if not mask.any():
            continue
        # Eight-connected: a thin font draws a letter in diagonal strokes, and four-connected
        # labelling breaks each one into separate pixels of a column.
        labelled, count = ndimage.label(mask, structure=np.ones((3, 3), dtype=int))
        if not count or count > 20_000:
            continue
        for top, left in ndimage.find_objects(labelled):
            height = top.stop - top.start
            width = left.stop - left.start
            if not _MIN_HEIGHT <= height <= _MAX_HEIGHT or width < 1:
                continue
            if width > height * _MAX_ASPECT:
                continue
            filled = float(mask[top, left].mean())
            if not _MIN_FILLED <= filled <= _MAX_FILLED:
                continue
            boxes.append((top.start, left.start, top.stop, left.stop, filled))
    return boxes


def _lines(boxes: list[tuple[int, int, int, int, float]]) -> list[TextLine]:
    """Group marks by baseline, then cut wherever the gap is wider than a letter.

    Without the cut, round objects at the same height look like writing.
    """
    found: list[TextLine] = []
    order = sorted(range(len(boxes)), key=lambda index: boxes[index][0])
    used = [False] * len(boxes)
    for index in order:
        if used[index]:
            continue
        top, _, bottom, _, _ = boxes[index]
        height = bottom - top
        cluster = [index]
        used[index] = True
        for other in order:
            if used[other]:
                continue
            other_height = boxes[other][2] - boxes[other][0]
            if min(height, other_height) / max(height, other_height) < 0.45:
                continue
            overlap = min(bottom, boxes[other][2]) - max(top, boxes[other][0])
            if overlap < _BASELINE_OVERLAP * min(height, other_height):
                continue
            cluster.append(other)
            used[other] = True
        cluster.sort(key=lambda member: boxes[member][1])
        run = [cluster[0]]
        for member in cluster[1:]:
            previous = boxes[run[-1]]
            tall = max(previous[2] - previous[0], boxes[member][2] - boxes[member][0])
            if boxes[member][1] - previous[3] <= _MAX_GAP * tall:
                run.append(member)
                continue
            found.extend(_line_of(boxes, run))
            run = [member]
        found.extend(_line_of(boxes, run))
    return found


def _line_of(boxes: list[tuple[int, int, int, int, float]], run: list[int]) -> list[TextLine]:
    """Text needs five marks of similar height on one baseline. Not all of them, since real writing
    has descenders and specks.
    """
    if len(run) < _MARKS_IN_A_LINE:
        return []
    heights = np.array([boxes[member][2] - boxes[member][0] for member in run], dtype=float)
    bottoms = np.array([boxes[member][2] for member in run], dtype=float)
    filled = np.array([boxes[member][4] for member in run], dtype=float)
    typical = float(np.median(heights))
    if typical <= 0:
        return []
    allowed = max(1.5, _BASELINE_SPREAD * typical)
    best: list[int] = []
    for baseline in bottoms:
        agreeing = [
            position
            for position, member in enumerate(run)
            if abs(bottoms[position] - baseline) <= allowed
            and 1 - _HEIGHT_SPREAD <= heights[position] / typical <= 1 + _HEIGHT_SPREAD
        ]
        if len(agreeing) > len(best):
            best = agreeing
    if len(best) < _MARKS_IN_A_LINE:
        return []
    if float(np.median(filled[best])) > _FILLED_ON_A_LINE:
        return []
    members = [run[position] for position in best]
    return [
        TextLine(
            marks=len(members),
            top=min(boxes[member][0] for member in members),
            left=min(boxes[member][1] for member in members),
            bottom=max(boxes[member][2] for member in members),
            right=max(boxes[member][3] for member in members),
        )
    ]


def look_for_text(plane: NDArray[np.float64]) -> TextFound:
    """`plane` can be in any range; it's scaled first."""
    values = np.asarray(plane, dtype=float)
    if values.ndim != 2 or values.size == 0:
        return TextFound()
    return TextFound(lines=_lines(_marks(values)))
