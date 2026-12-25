"""Measure images too big for memory, in overlapping tiles.

One Otsu threshold for the whole image, never per tile. An object belongs to the tile holding its
centre, so nothing is counted twice. An object wider than the margin is read again in a window
grown around it, under the same threshold; one too big even for that is counted and reported.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import label as ndimage_label
from scipy.ndimage import maximum as ndimage_maximum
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
    """Objects still cut off after the second look, so their shape was never seen whole. They
    are counted here and left out of ``objects``."""
    objects_measured_after_growing: int
    """Objects that reached the edge of their tile and were measured in a grown window instead."""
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
    second_look: bool = True,
) -> TiledMeasurement:
    """`read` takes row and column slices and returns floats, `read_channels` the same but stacked.

    `margin` must be wider than `flatten_radius`. An object wider than the margin is read again
    in a window grown around it unless `second_look` is off.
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
        second_look=second_look,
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
    second_look: bool,
) -> TiledMeasurement:
    """Segment every tile with the one threshold."""
    found: list[Object] = []
    cut_off: list[tuple[int, int, float]] = []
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
        cut_off.extend(cut)
    grown_objects: list[Object] = []
    beyond_reach = len(cut_off)
    if second_look and cut_off:
        grown_objects, beyond_reach = _measure_by_growing(
            read,
            cut_off,
            shape,
            threshold=threshold,
            tile=tile,
            margin=margin,
            smoothing=smoothing,
            minimum_pixels=minimum_pixels,
            split_touching=split_touching,
            flatten_radius=flatten_radius,
            read_channels=read_channels,
            already=found,
        )
        found.extend(grown_objects)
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
            None
            if not foreground_pixels
            or not background_pixels
            # Same floating-point floor as the whole-image path in analysis.py.
            or background_spread <= np.finfo(np.float64).eps * max(1.0, abs(background_mean))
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
        objects_wider_than_the_margin=beyond_reach,
        objects_measured_after_growing=len(grown_objects),
        objects_found=len(found),
    )


def _foreground_patches(
    labels: NDArray[np.int32], at_image_edge: tuple[bool, bool, bool, bool]
) -> tuple[dict[int, int], set[int], set[int]]:
    """Which patch of foreground each object belongs to, and which patches the window cut.

    Splitting objects that touch cuts a crowd into parts, and a part of something the window cut
    through need not reach the window's edge itself. So what counts as cut off is the patch of
    foreground, not the part: anything sharing foreground with a pixel on a side that is not the
    image's own was seen through a hole in the window.
    """
    blobs, _ = ndimage_label(labels > 0)
    sides = ((0, slice(None)), (-1, slice(None)), (slice(None), 0), (slice(None), -1))
    cut_blobs: set[int] = set()
    edge_blobs: set[int] = set()
    for side, is_image_edge in zip(sides, at_image_edge, strict=True):
        on_side = set(np.unique(blobs[side]).tolist()) - {0}
        if is_image_edge:
            edge_blobs |= on_side
        else:
            cut_blobs |= on_side
    blob_of = {
        label: int(value)
        for label, value in enumerate(
            np.atleast_1d(
                ndimage_maximum(blobs, labels=labels, index=range(1, int(labels.max()) + 1))
            ),
            start=1,
        )
    }
    return blob_of, cut_blobs, edge_blobs


def _objects_centred_in(
    labels: NDArray[np.int32],
    prepared: NDArray[np.float64],
    grown: tuple[slice, slice],
    rows: slice,
    columns: slice,
    shape: tuple[int, int],
    exclude_border: bool,
    channels: Sequence[NDArray[np.float64]] = (),
) -> tuple[list[Object], list[tuple[int, int, float]]]:
    """Objects whose centre is in this tile, in whole-image coordinates.

    The second value is one pixel of each object the tile cut off, for a second look at it.
    """
    if not labels.max():
        return [], []
    described = describe_objects(labels, prepared, limit=int(labels.max()), channels=channels)
    at_image_edge = (
        grown[0].start == 0,
        grown[0].stop == shape[0],
        grown[1].start == 0,
        grown[1].stop == shape[1],
    )
    blob_of, cut_blobs, edge_blobs = _foreground_patches(labels, at_image_edge)
    kept: list[Object] = []
    cut_off: list[tuple[int, int, float]] = []
    for item in described:
        row = item.centroid_row
        column = item.centroid_column
        if not (rows.start <= row < rows.stop and columns.start <= column < columns.stop):
            continue
        blob = blob_of.get(item.label, 0)
        if blob in cut_blobs:
            # The margin was too narrow to see this one whole. Keep one of its pixels to find
            # it again in a wider window. A pixel in the middle of the part, not the first one
            # found: a pixel on the boundary can fall below the threshold once the smoothing
            # around it comes from a different window.
            inside = np.argwhere(labels == item.label)
            middle = inside[int(np.argmin(np.square(inside - inside.mean(axis=0)).sum(axis=1)))]
            cut_off.append(
                (int(middle[0]) + grown[0].start, int(middle[1]) + grown[1].start, item.area)
            )
            continue
        if exclude_border and blob in edge_blobs:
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


def _measure_by_growing(
    read: ReadTile,
    seeds: Sequence[tuple[int, int, float]],
    shape: tuple[int, int],
    *,
    threshold: float,
    tile: int,
    margin: int,
    smoothing: float,
    minimum_pixels: int,
    split_touching: bool,
    flatten_radius: int,
    read_channels: ReadChannels | None,
    already: Sequence[Object],
) -> tuple[list[Object], int]:
    """Read each cut-off object again in a window grown around it until it fits.

    Returns what it measured and how many objects are still cut off. Several tiles can hold
    pieces of one object, so the seeds are matched up by where the object turns out to be.

    The threshold is the whole image's, as in every other pass, so an object measured here is
    measured the same way as one that fitted its tile. Where split_touching is on, a crowd can
    be divided differently in a different window, which is why this runs only for objects the
    tiling could not measure at all.
    """
    # As much as one object may be read in. Four tiles' worth, or a megapixel where the tiles
    # are small, which is 8 MB in memory and still far less than the image. Past that the point
    # of tiling is lost and the object is reported instead of measured.
    budget = max(4 * tile * tile, 1 << 20)
    measured: dict[tuple[int, int], Object] = {}
    # Two windows measure one object a hair apart, so the same object is recognised by where
    # it is and not by an exact centroid.
    seen = [(item.centroid_row, item.centroid_column) for item in already]
    beyond_reach = 0
    for seed_row, seed_column, part_area in seeds:
        reach = margin
        failed = True
        while True:
            window = (slice(seed_row, seed_row + 1), slice(seed_column, seed_column + 1))
            grown = _grown(window, shape, reach)
            height = grown[0].stop - grown[0].start
            width = grown[1].stop - grown[1].start
            if height * width > budget:
                break
            patch = np.asarray(read(*grown), dtype=float)
            prepared = flatten_background(patch, flatten_radius) if flatten_radius else patch
            labels, _ = segment_plane(
                prepared,
                smoothing=smoothing,
                minimum_pixels=minimum_pixels,
                exclude_border=False,
                split_touching=split_touching,
                threshold=threshold,
            )
            label = int(labels[seed_row - grown[0].start, seed_column - grown[1].start])
            at_image_edge = (
                grown[0].start == 0,
                grown[0].stop == shape[0],
                grown[1].start == 0,
                grown[1].stop == shape[1],
            )
            patch_of, cut_through, _ = _foreground_patches(labels, at_image_edge)
            whole = bool(label) and patch_of.get(label, 0) not in cut_through
            if whole:
                companions = (
                    [np.asarray(plane, dtype=float) for plane in np.asarray(read_channels(*grown))]
                    if read_channels is not None
                    else []
                )
                for item in describe_objects(
                    labels, prepared, limit=int(labels.max()), channels=companions
                ):
                    if item.label != label:
                        continue
                    if item.area < part_area:
                        # The wider window split this crowd somewhere else, so what the seed
                        # landed in is smaller than the part that was cut off. Report it rather
                        # than measure a different object.
                        break
                    row = item.centroid_row + grown[0].start
                    column = item.centroid_column + grown[1].start
                    failed = False
                    if any(
                        abs(seen_row - row) < 1.0 and abs(seen_column - column) < 1.0
                        for seen_row, seen_column in seen
                    ):
                        # Another tile held this object whole, or another seed of it got here
                        # first, so it is already in the list.
                        continue
                    seen.append((row, column))
                    measured[(round(row * 10), round(column * 10))] = Object(
                        label=item.label,
                        area=item.area,
                        equivalent_diameter=item.equivalent_diameter,
                        perimeter=item.perimeter,
                        eccentricity=item.eccentricity,
                        solidity=item.solidity,
                        mean_intensity=item.mean_intensity,
                        centroid_row=row,
                        centroid_column=column,
                        channel_means=item.channel_means,
                    )
                break
            if height >= shape[0] and width >= shape[1]:
                break
            reach *= 2
        beyond_reach += int(failed)
    return list(measured.values()), beyond_reach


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
    # A TIFF says which axis holds the channels: S, the samples of one pixel, comes last.
    with tifffile.TiffFile(path) as opened:
        channels_last = opened.series[0].axes.endswith("S")
    if array.ndim == 3 and channels_last:
        array = np.moveaxis(array, -1, 0)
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
    # Channels come first here, after the move above. A file that does not say which axis is
    # which and holds its channels last would look like thousands of channels.
    if array.shape[0] > array.shape[1] or array.shape[0] > array.shape[2]:
        raise ValueError(
            f"{path.name} is shaped {array.shape} and does not say which axis holds its "
            "channels; a tiled pass reads channels first, so a stack stored with the channels "
            "last has to be written with its axes named before it is measured"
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


@contextmanager
def page_reader(
    path: Path, *, scale: float, segment_on: int | None = None, cached_chunks: int = 16
) -> Iterator[tuple[ReadTile, tuple[int, int], ReadChannels | None]]:
    """Read rectangles of a big TIFF through the file's own tiles or strips.

    Slower than a memory map and far more general: it decodes only the tiles a rectangle covers,
    so a compressed or tiled file is read in pieces rather than whole. The file stays open for
    the length of the block, which is why this is a context manager.
    """
    import tifffile

    opened = tifffile.TiffFile(path)
    try:
        page = opened.series[0].levels[0].pages[0]
        # A frame is a page without its own tags, which happens in a stack; the first page of a
        # series always carries them.
        if not isinstance(page, tifffile.TiffPage) or not page.chunks:
            raise ValueError(f"{path.name} holds no page that can be read in pieces")
        axes = opened.series[0].axes
        samples = int(page.samplesperpixel)
        if (
            page.planarconfig is not None
            and samples > 1
            and str(page.planarconfig).endswith("SEPARATE")
        ):
            raise ValueError(
                f"{path.name} stores each channel as its own plane; a tiled pass reads the "
                "channels of one plane, so it has to be written interleaved to be measured"
            )
        # One plane, rows then columns, with the samples of a pixel last where there are several.
        if axes[:2] != "YX":
            raise ValueError(
                f"{path.name} is stored as {axes}; a tiled pass reads one plane of rows and "
                "columns, so a stack has to be split before it is measured"
            )
        height, width = int(page.imagelength), int(page.imagewidth)
        chunk_rows, chunk_columns = int(page.chunks[0]), int(page.chunks[1])
        down, across = int(page.chunked[0]), int(page.chunked[1])
        chosen = 0 if segment_on is None else segment_on
        if not 0 <= chosen < samples:
            raise ValueError(f"{path.name} holds {samples} channels, so there is no {chosen}")
        handle = opened.filehandle

        @lru_cache(maxsize=max(cached_chunks, 1))
        def chunk(index: int) -> NDArray[np.float64]:
            count = int(page.databytecounts[index])
            if not count:
                return np.zeros((chunk_rows, chunk_columns, samples), dtype=float)
            handle.seek(int(page.dataoffsets[index]))
            decoded, _, _ = page.decode(handle.read(count), index)
            # The last strip or tile of an image holds only the rows or columns that are left, so
            # it is laid into a full-sized chunk. Nothing past the image's own edge is ever read.
            held = np.asarray(decoded, dtype=float).reshape(-1, chunk_columns, samples)
            patch: NDArray[np.float64] = np.zeros((chunk_rows, chunk_columns, samples))
            patch[: held.shape[0]] = held
            return patch / scale

        def gather(rows: slice, columns: slice, wanted: Sequence[int]) -> NDArray[np.float64]:
            out = np.zeros((len(wanted), rows.stop - rows.start, columns.stop - columns.start))
            for down_index in range(rows.start // chunk_rows, (rows.stop - 1) // chunk_rows + 1):
                for across_index in range(
                    columns.start // chunk_columns, (columns.stop - 1) // chunk_columns + 1
                ):
                    if down_index >= down or across_index >= across:
                        continue
                    top, left = down_index * chunk_rows, across_index * chunk_columns
                    patch = chunk(down_index * across + across_index)
                    first_row = max(rows.start, top)
                    first_column = max(columns.start, left)
                    last_row = min(rows.stop, top + chunk_rows, height)
                    last_column = min(columns.stop, left + chunk_columns, width)
                    if first_row >= last_row or first_column >= last_column:
                        continue
                    out[
                        :,
                        first_row - rows.start : last_row - rows.start,
                        first_column - columns.start : last_column - columns.start,
                    ] = np.moveaxis(
                        patch[
                            first_row - top : last_row - top,
                            first_column - left : last_column - left,
                            wanted,
                        ],
                        -1,
                        0,
                    )
            return out

        def read(rows: slice, columns: slice) -> NDArray[np.float64]:
            plane: NDArray[np.float64] = gather(rows, columns, [chosen])[0]
            return plane

        others = [index for index in range(samples) if index != chosen]

        def read_rest(rows: slice, columns: slice) -> NDArray[np.float64]:
            return gather(rows, columns, others)

        yield read, (height, width), read_rest if others else None
    finally:
        opened.close()
