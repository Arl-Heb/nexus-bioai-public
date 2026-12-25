"""Flat-field correction, for microscopes that light the middle more than the corners.

The top hat in analysis.py is fine for finding objects but ruins their brightness. Dividing by a
measured flat field keeps it (decision 162).
"""

from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage

from nexus.core.errors import InvalidInputError
from nexus.datasets.images import ReferenceField, SampleImage

# Below this, a field states that the illumination is even and dividing by it only adds noise.
_LEAST_UNEVENNESS = 0.02
# A gain this small is not a measurement of the illumination; dividing by it multiplies the
# read noise of that pixel into the result.
_LEAST_GAIN = 1e-3


# The field is reported as a grid of block means, small enough to travel in a result and
# large enough to show the shape of the lighting. The field itself stays in the dataset.
PROFILE_BLOCKS = 24


def block_means(plane: NDArray[np.float64], blocks: int = PROFILE_BLOCKS) -> list[list[float]]:
    """Average a field into blocks, for the figure."""
    height, width = plane.shape
    rows = np.array_split(np.asarray(plane, dtype=float), min(blocks, height), axis=0)
    grid: list[list[float]] = []
    for band in rows:
        columns = np.array_split(band, min(blocks, width), axis=1)
        grid.append([float(cell.mean()) for cell in columns])
    return grid


@dataclass(frozen=True)
class Illumination:
    flat_field: str
    dark_field: str | None
    unevenness: tuple[float, ...]
    """Per channel: the spread of the gain across the field, as a share of its own mean."""
    clipped_pixels: int
    """Pixels pushed above the top of the range by the division, counted over every image."""
    corrected_images: int
    profile: list[list[float]]
    """The gain of one channel averaged into blocks, so that the shape of the lighting can be
    drawn. A summary of the field, never a replacement for it."""
    profile_channel: int
    estimated: bool = False
    """True where the field was read off the images themselves rather than photographed."""
    crowding: float = 0.0


def unevenness(plane: NDArray[np.float64]) -> float:
    """1st to 99th percentile spread over the mean. Percentiles, so one hot pixel doesn't count."""
    mean = float(plane.mean())
    if mean <= 0.0:
        return float("nan")
    low, high = np.percentile(plane, [1.0, 99.0])
    return float(high - low) / mean


def gain_field(
    flat: ReferenceField, dark: ReferenceField | None, channels: int, shape: tuple[int, int]
) -> tuple[NDArray[np.float64], ...]:
    """Flat minus dark, scaled to a mean of 1 per channel so overall brightness doesn't change."""
    if flat.shape != shape:
        raise InvalidInputError(
            f"The flat field {flat.name} is {flat.shape[0]}x{flat.shape[1]} pixels and the images "
            f"are {shape[0]}x{shape[1]}. A flat field describes one field of view, so it has to "
            "have been photographed at the same size.",
            [{"code": "field_size_differs", "file": flat.name}],
        )
    if dark is not None and dark.shape != shape:
        raise InvalidInputError(
            f"The dark field {dark.name} is {dark.shape[0]}x{dark.shape[1]} pixels and the images "
            f"are {shape[0]}x{shape[1]}.",
            [{"code": "field_size_differs", "file": dark.name}],
        )
    for field in (flat, dark):
        if field is not None and len(field.planes) not in (1, channels):
            raise InvalidInputError(
                f"{field.name} holds {len(field.planes)} channels and the images hold {channels}. "
                "Illumination differs between wavelengths, so a field either states every "
                "channel or states one for a single-channel gallery.",
                [{"code": "field_channels_differ", "file": field.name}],
            )
    gains: list[NDArray[np.float64]] = []
    for index in range(channels):
        light = flat.planes[index if len(flat.planes) > 1 else 0]
        gain = np.asarray(light, dtype=float)
        if dark is not None:
            gain = gain - np.asarray(dark.planes[index if len(dark.planes) > 1 else 0], dtype=float)
        mean = float(gain.mean())
        if mean <= 0.0:
            raise InvalidInputError(
                f"Channel {index} of {flat.name} averages {mean:g} once the dark field is taken "
                "off it, so it is not a photograph of the illumination.",
                [{"code": "field_not_positive", "file": flat.name, "channel": index}],
            )
        gain = gain / mean
        if float(gain.min()) < _LEAST_GAIN:
            raise InvalidInputError(
                f"Channel {index} of {flat.name} reads as little as {float(gain.min()):.2g} of its "
                "own mean somewhere in the field. Dividing by that multiplies the noise of those "
                "pixels into every image; mask or recapture the field instead.",
                [{"code": "field_too_dark", "file": flat.name, "channel": index}],
            )
        gains.append(gain)
    return tuple(gains)


def correct_illumination(
    image: SampleImage,
    gains: tuple[NDArray[np.float64], ...],
    dark: ReferenceField | None,
) -> tuple[SampleImage, int]:
    """Subtract the dark field, then divide by the gain. Also returns the pixels pushed past the top
    of the range.
    """
    clipped = 0

    def one(plane: NDArray[np.float64], index: int) -> NDArray[np.float64]:
        nonlocal clipped
        values = np.asarray(plane, dtype=float)
        if dark is not None:
            offset = np.asarray(dark.planes[index if len(dark.planes) > 1 else 0], dtype=float)
            values = values - offset
        values = values / gains[min(index, len(gains) - 1)]
        clipped += int((values > 1.0).sum())
        return np.asarray(np.clip(values, 0.0, 1.0), dtype=float)

    channels = tuple(one(plane, index) for index, plane in enumerate(image.channel_pixels))
    pixels = (
        np.asarray(np.mean(np.stack(channels), axis=0), dtype=float)
        if channels
        else one(image.pixels, 0)
    )
    return replace(image, pixels=pixels, channel_pixels=channels), clipped


# The field is estimated over block means, not pixels, so that no image has to be held whole
# (decision 157). It is smooth to begin with, and the block version measured as well as the
# full-resolution one wherever either can be trusted at all.
ESTIMATE_BLOCKS = 64
# Below this many images the median is noisy: measured 0.015 rms at 8 images against 0.005 at 16,
# on a field spanning 1.00 to 0.60.
LEAST_IMAGES_TO_ESTIMATE = 16
# Share of blocks bright in more than half the images. Every cohort the estimate recovered well
# measured 0.000 here; every one it failed on measured 0.034 or more.
CROWDED = 0.02


@dataclass(frozen=True)
class FieldEstimate:
    """A flat field read off the images themselves, where the dataset carries none."""

    gains: tuple[NDArray[np.float64], ...]
    crowding: float
    images: int
    blocks: int

    @property
    def usable(self) -> bool:
        """Whether the estimate is the lighting at all. Read when the run decides, not stored,
        so a test can move the thresholds and see the decision move with them.
        """
        return self.images >= LEAST_IMAGES_TO_ESTIMATE and self.crowding <= CROWDED


def field_blocks(
    planes: Sequence[NDArray[np.float64]], blocks: int = ESTIMATE_BLOCKS
) -> list[NDArray[np.float64]]:
    """One grid of block means per channel, which is all an estimate needs from an image."""
    grids: list[NDArray[np.float64]] = []
    for plane in planes:
        values = np.asarray(plane, dtype=float)
        bands = np.array_split(values, min(blocks, values.shape[0]), axis=0)
        grids.append(
            np.asarray(
                [
                    [float(cell.mean()) for cell in np.array_split(band, blocks, axis=1)]
                    for band in bands
                ],
                dtype=float,
            )
        )
    return grids


def _crowding(grids: NDArray[np.float64]) -> float:
    """Share of blocks that are bright in more than half the images.

    A block like that never shows the lighting on its own, whatever the median holds there.
    """
    middle = float(np.percentile(grids, 50))
    level = middle + 0.5 * (float(np.percentile(grids, 99)) - middle)
    return float(((grids > level).mean(axis=0) > 0.5).mean())


def estimate_field(
    collected: Sequence[Sequence[NDArray[np.float64]]],
    shape: tuple[int, int],
    smoothing: float = 2.0,
) -> FieldEstimate:
    """The per-block median over the images, smoothed, stretched back and scaled to a mean of 1.

    What this divides out is the lighting and anything else that holds still across the images, a
    background of its own included: it cannot tell them apart. See decision 222 for what that
    costs.
    """
    channels = max(len(grids) for grids in collected)
    gains: list[NDArray[np.float64]] = []
    crowding = 0.0
    for channel in range(channels):
        stacked = np.stack(
            [np.asarray(grids[min(channel, len(grids) - 1)], dtype=float) for grids in collected]
        )
        crowding = max(crowding, _crowding(stacked))
        median = np.median(stacked, axis=0)
        smoothed = np.asarray(
            ndimage.gaussian_filter(median, smoothing, mode="nearest"), dtype=float
        )
        stretched = np.asarray(
            ndimage.zoom(
                smoothed,
                (shape[0] / smoothed.shape[0], shape[1] / smoothed.shape[1]),
                order=1,
                mode="nearest",
            ),
            dtype=float,
        )
        mean = float(stretched.mean())
        gains.append(stretched / mean if mean > 0 else np.ones(shape, dtype=float))
    return FieldEstimate(
        gains=tuple(gains),
        crowding=crowding,
        images=len(collected),
        blocks=ESTIMATE_BLOCKS,
    )
