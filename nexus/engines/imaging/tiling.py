"""Measure images too big for memory, in overlapping tiles.

One Otsu threshold for the whole image, never per tile. An object belongs to the tile holding its
centre, so nothing is counted twice. Objects wider than the margin can't be measured; they are
counted and reported.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from skimage.filters import gaussian, laplace, threshold_otsu

from nexus.engines.imaging.analysis import Object, Quality, describe_objects, flatten_background
from nexus.engines.imaging.analysis import segment as segment_plane

HISTOGRAM_BINS = 16_384
"""Bins used for the accumulated intensity histogram, over the full intensity range.

Otsu's method needs only a histogram, so a threshold chosen from this one is the whole
image's threshold rather than any tile's. scikit-image's own default for a non-integer image
is 256 bins over the range the image occupies, so this is at least as fine for any image
spanning more than a sixty-fourth of the range, and a sixteen-bit image is quantised more
coarsely than this in the first place. Otsu's criterion is nearly flat around its maximum,
so the threshold still lands a thousandth of full scale or so from the one the whole image
gives; measured on planted fields, the objects and their areas come out the same.
"""

ReadTile = Callable[[slice, slice], NDArray[np.float64]]
ReadChannels = Callable[[slice, slice], NDArray[np.float64]]
"""Reads the same rectangle in every channel beside the one being segmented, shaped
(channels, rows, columns). A stain is measured where it was recorded and segmented where the
shapes are, so the two readers are deliberately separate."""
"""Reads one rectangle of the image. Given to this module so the source can be a memory map,
a page of a TIFF or, in a test, an array that is already in memory."""


@dataclass(frozen=True)
class TiledMeasurement:
    objects: list[Object]
    quality: Quality
    threshold: float
    shape: tuple[int, int]
    tiles: int
    tile_pixels: int
    margin: int
    objects_wider_than_the_margin: int
    """Objects whose own pixels reach the edge of the tile they were measured in. Their shape
    is cut off by the tile, so they are counted here and left out of ``objects``."""
    objects_found: int
    """Objects kept, before ``limit`` trimmed the list."""


def _edges(length: int, tile: int) -> list[tuple[int, int]]:
    return [(start, min(start + tile, length)) for start in range(0, length, tile)]


def tile_windows(shape: tuple[int, int], tile: int) -> Iterator[tuple[slice, slice]]:
    """Row and column slices of every tile, in reading order."""
    for top, bottom in _edges(shape[0], tile):
        for left, right in _edges(shape[1], tile):
            yield slice(top, bottom), slice(left, right)


def _grown(window: tuple[slice, slice], shape: tuple[int, int], margin: int) -> tuple[slice, slice]:
    rows, columns = window
    return (
        slice(max(rows.start - margin, 0), min(rows.stop + margin, shape[0])),
        slice(max(columns.start - margin, 0), min(columns.stop + margin, shape[1])),
    )


def measure_in_tiles(
    read: ReadTile,
    shape: tuple[int, int],
    *,
    tile: int = 2048,
    margin: int = 128,
    smoothing: float = 1.0,
    minimum_pixels: int = 50,
    split_touching: bool = True,
    exclude_border: bool = False,
    flatten_radius: int = 0,
    limit: int = 2000,
    read_channels: ReadChannels | None = None,
) -> TiledMeasurement:
    """`read` takes row and column slices and returns floats, `read_channels` the same but stacked.

    `margin` must be wider than the largest object and than `flatten_radius`.
    """
    if tile < 16:
        raise ValueError("a tile narrower than 16 pixels is all margin")
    if margin < 0:
        raise ValueError("the margin cannot be negative")
    if flatten_radius and margin < flatten_radius:
        raise ValueError(
            f"a margin of {margin} is narrower than the background radius of {flatten_radius}, "
            "so the flattened background would differ from tile to tile"
        )
    windows = list(tile_windows(shape, tile))
    counts, lowest, highest, total, square_total, pixels = _histogram(
        read,
        windows,
        shape,
        margin=margin,
        smoothing=smoothing,
        flatten_radius=flatten_radius,
    )
    if pixels == 0:
        raise ValueError("the image holds no pixels")
    centres = (np.arange(HISTOGRAM_BINS) + 0.5) / HISTOGRAM_BINS
    threshold = (
        float(threshold_otsu(hist=(counts, centres))) if counts[counts > 0].size > 1 else lowest
    )
    return _second_pass(
        read,
        windows,
        shape,
        threshold=threshold,
        highest=highest,
        total=total,
        square_total=square_total,
        pixels=pixels,
        tile=tile,
        margin=margin,
        smoothing=smoothing,
        minimum_pixels=minimum_pixels,
        split_touching=split_touching,
        exclude_border=exclude_border,
        flatten_radius=flatten_radius,
        limit=limit,
        read_channels=read_channels,
    )


def _histogram(
    read: ReadTile,
    windows: list[tuple[slice, slice]],
    shape: tuple[int, int],
    *,
    margin: int,
    smoothing: float,
    flatten_radius: int,
) -> tuple[NDArray[np.int64], float, float, float, float, int]:
    """First pass: a histogram for Otsu, on flattened and smoothed pixels, plus the raw mean and
    variance.
    """
    counts = np.zeros(HISTOGRAM_BINS, dtype=np.int64)
    lowest, highest = np.inf, -np.inf
    total = square_total = 0.0
    pixels = 0
    for window in windows:
        grown = _grown(window, shape, margin)
        patch = np.asarray(read(*grown), dtype=float)
        rows = slice(window[0].start - grown[0].start, window[0].stop - grown[0].start)
        columns = slice(window[1].start - grown[1].start, window[1].stop - grown[1].start)
        prepared = flatten_background(patch, flatten_radius) if flatten_radius else patch
        if smoothing:
            prepared = np.asarray(gaussian(prepared, sigma=smoothing), dtype=float)
        core = prepared[rows, columns]
        counts += np.bincount(
            np.clip((core.ravel() * HISTOGRAM_BINS).astype(np.int64), 0, HISTOGRAM_BINS - 1),
            minlength=HISTOGRAM_BINS,
        )
        raw = patch[rows, columns]
        lowest = min(lowest, float(raw.min()))
        highest = max(highest, float(raw.max()))
        total += float(raw.sum())
        square_total += float(np.square(raw).sum())
        pixels += raw.size
    return counts, lowest, highest, total, square_total, pixels


def _second_pass(
    read: ReadTile,
    windows: list[tuple[slice, slice]],
    shape: tuple[int, int],
    *,
    threshold: float,
    highest: float,
    total: float,
    square_total: float,
    pixels: int,
    tile: int,
    margin: int,
    smoothing: float,
    minimum_pixels: int,
    split_touching: bool,
    exclude_border: bool,
    flatten_radius: int,
    limit: int,
    read_channels: ReadChannels | None,
) -> TiledMeasurement:
    """Segment every tile with the one threshold."""
    found: list[Object] = []
    cut_off = 0
    foreground_total = background_total = background_square_total = 0.0
    foreground_pixels = background_pixels = 0
    laplace_total = laplace_square_total = 0.0
    saturated = 0
    saturated_at = highest - 1e-6 if highest >= 1.0 - 1e-6 else np.inf
    for window in windows:
        grown = _grown(window, shape, margin)
        patch = np.asarray(read(*grown), dtype=float)
        rows = slice(window[0].start - grown[0].start, window[0].stop - grown[0].start)
        columns = slice(window[1].start - grown[1].start, window[1].stop - grown[1].start)
        prepared = flatten_background(patch, flatten_radius) if flatten_radius else patch
        labels, _ = segment_plane(
            prepared,
            smoothing=smoothing,
            minimum_pixels=minimum_pixels,
            exclude_border=False,
            split_touching=split_touching,
            threshold=threshold,
        )
        core = patch[rows, columns]
        inside = labels[rows, columns] > 0
        foreground_total += float(core[inside].sum())
        foreground_pixels += int(inside.sum())
        background_total += float(core[~inside].sum())
        background_square_total += float(np.square(core[~inside]).sum())
        background_pixels += int((~inside).sum())
        edges = laplace(patch)[rows, columns]
        laplace_total += float(edges.sum())
        laplace_square_total += float(np.square(edges).sum())
        saturated += int((core >= saturated_at).sum())
        # The channels are read raw: a stain's brightness is what was recorded, not what the
        # background flattening left behind, which is a transform for finding shapes.
        companions = (
            [np.asarray(plane, dtype=float) for plane in np.asarray(read_channels(*grown))]
            if read_channels is not None
            else []
        )
        kept, cut = _objects_centred_in(
            labels, prepared, grown, rows, columns, shape, exclude_border, companions
        )
        found.extend(kept)
        cut_off += cut
    found.sort(key=lambda item: -item.area)
    mean = total / pixels
    background_mean = background_total / background_pixels if background_pixels else float("nan")
    background_spread = (
        float(np.sqrt(max(background_square_total / background_pixels - background_mean**2, 0.0)))
        if background_pixels
        else float("nan")
    )
    foreground_mean = foreground_total / foreground_pixels if foreground_pixels else float("nan")
    quality = Quality(
        mean_intensity=mean,
        intensity_spread=float(np.sqrt(max(square_total / pixels - mean**2, 0.0))),
        focus=float(max(laplace_square_total / pixels - (laplace_total / pixels) ** 2, 0.0)),
        saturated_fraction=saturated / pixels if np.isfinite(saturated_at) else 0.0,
        signal_to_noise=(
            float("nan")
            if not foreground_pixels or not background_pixels
            else float("inf")
            if background_spread == 0.0
            else (foreground_mean - background_mean) / background_spread
        ),
    )
    return TiledMeasurement(
        objects=found[:limit],
        quality=quality,
        threshold=threshold,
        shape=shape,
        tiles=len(windows),
        tile_pixels=tile * tile,
        margin=margin,
        objects_wider_than_the_margin=cut_off,
        objects_found=len(found),
    )


def _objects_centred_in(
    labels: NDArray[np.int32],
    prepared: NDArray[np.float64],
    grown: tuple[slice, slice],
    rows: slice,
    columns: slice,
    shape: tuple[int, int],
    exclude_border: bool,
    channels: Sequence[NDArray[np.float64]] = (),
) -> tuple[list[Object], int]:
    """Objects whose centre is in this tile, in whole-image coordinates."""
    if not labels.max():
        return [], 0
    described = describe_objects(labels, prepared, limit=int(labels.max()), channels=channels)
    touching = set(np.unique(labels[0, :])) | set(np.unique(labels[-1, :]))
    touching |= set(np.unique(labels[:, 0])) | set(np.unique(labels[:, -1]))
    at_image_edge = (
        grown[0].start == 0,
        grown[0].stop == shape[0],
        grown[1].start == 0,
        grown[1].stop == shape[1],
    )
    kept: list[Object] = []
    cut_off = 0
    for item in described:
        row = item.centroid_row
        column = item.centroid_column
        if not (rows.start <= row < rows.stop and columns.start <= column < columns.stop):
            continue
        if item.label in touching:
            if not _only_at_the_image_edge(labels, item.label, at_image_edge):
                # The object runs off the side of what was read, which is not the image's own
                # side, so the margin was too narrow to see it whole.
                cut_off += 1
                continue
            if exclude_border:
                continue
        kept.append(
            Object(
                label=item.label,
                area=item.area,
                equivalent_diameter=item.equivalent_diameter,
                perimeter=item.perimeter,
                eccentricity=item.eccentricity,
                solidity=item.solidity,
                mean_intensity=item.mean_intensity,
                centroid_row=row + grown[0].start,
                centroid_column=column + grown[1].start,
                channel_means=item.channel_means,
            )
        )
    return kept, cut_off


def _only_at_the_image_edge(
    labels: NDArray[np.int32], label: int, at_image_edge: tuple[bool, bool, bool, bool]
) -> bool:
    """True if every edge it touches is the image's own."""
    sides = (labels[0, :], labels[-1, :], labels[:, 0], labels[:, -1])
    return all(
        is_image_edge
        for side, is_image_edge in zip(sides, at_image_edge, strict=True)
        if label in side
    )


def memory_mapped_reader(
    path: Path, *, scale: float, segment_on: int | None = None
) -> tuple[ReadTile, tuple[int, int], ReadChannels | None]:
    """Read rectangles of a big TIFF without loading it. Only works on uncompressed, contiguous
    files.
    """
    import tifffile

    try:
        mapped = tifffile.memmap(path, mode="r")
    except Exception as error:
        raise ValueError(
            f"{path.name} cannot be read in tiles ({type(error).__name__}: {error}); "
            "a tiled pass needs the pixels stored uncompressed"
        ) from error
    array = np.asarray(mapped)
    if array.ndim == 2:
        if segment_on not in (None, 0):
            raise ValueError(f"{path.name} holds one plane, so there is no channel {segment_on}")

        def read(rows: slice, columns: slice) -> NDArray[np.float64]:
            patch: NDArray[np.float64] = np.asarray(array[rows, columns], dtype=float) / scale
            return patch

        return read, (int(array.shape[0]), int(array.shape[1])), None
    if array.ndim != 3:
        raise ValueError(
            f"{path.name} holds {array.ndim} axes; a tiled pass reads one plane or one "
            "stack of channels"
        )
    # Channels come first. The other way round would look like thousands of channels.
    if array.shape[0] > array.shape[1] or array.shape[0] > array.shape[2]:
        raise ValueError(
            f"{path.name} is shaped {array.shape}; a tiled pass reads channels first, so a "
            "stack stored with the channels last has to be rewritten before it is measured"
        )
    chosen = 0 if segment_on is None else segment_on
    if not 0 <= chosen < array.shape[0]:
        raise ValueError(f"{path.name} holds {array.shape[0]} channels, so there is no {chosen}")
    others = [index for index in range(array.shape[0]) if index != chosen]

    def read_plane(rows: slice, columns: slice) -> NDArray[np.float64]:
        patch: NDArray[np.float64] = np.asarray(array[chosen, rows, columns], dtype=float) / scale
        return patch

    def read_rest(rows: slice, columns: slice) -> NDArray[np.float64]:
        patch: NDArray[np.float64] = np.asarray(array[others, rows, columns], dtype=float) / scale
        return patch

    return (
        read_plane,
        (int(array.shape[1]), int(array.shape[2])),
        read_rest if others else None,
    )
