"""Flat-field correction, for microscopes that light the middle more than the corners.

The top hat in analysis.py is fine for finding objects but ruins their brightness. Dividing by a
measured flat field keeps it (decision 162).
"""

from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray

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
