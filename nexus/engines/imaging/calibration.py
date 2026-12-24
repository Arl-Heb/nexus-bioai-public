"""Measure channel bleed-through from single-stain controls.

This only measures the matrix. A run applies it when its config says so (decisions 160 and 161).
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from nexus.core.errors import InvalidInputError
from nexus.datasets.images import SampleImage
from nexus.engines.imaging.analysis import segment

# A control whose stained channel is not clearly brighter inside the objects than outside them
# has not stained anything, so there is nothing to measure the other channels against.
_LEAST_CONTRAST = 1.5
# Shares below this are noise rather than bleed-through, and reporting them as a matrix invites
# a correction that moves nothing but rounding.
_LEAST_SHARE = 0.005
# A detector recording more than this share of another channel is not bleeding through; the
# channels have been mixed up. The same bound the configuration refuses (decision 160).
_MOST_SHARE = 0.5
# Too many clipped pixels means the control was overexposed and its ratios are wrong.
_MOST_CLIPPED = 0.005
# How close to the top of the range counts as having run off it. A 16-bit camera records 65535
# as its last step, which is 1.0 once the loader has scaled it.
_CEILING = 0.999


@dataclass(frozen=True)
class ControlReading:
    image: str
    stained_channel: int
    object_pixels: int
    inside: tuple[float, ...]
    """Mean intensity inside the objects, per channel, with the background taken off."""
    contrast: float
    """How much brighter the stained channel is inside its own objects than outside them."""
    clipped: float
    """Share of the object pixels whose stained channel sits at the top of the range."""


@dataclass(frozen=True)
class BleedMeasurement:
    matrix: tuple[tuple[float, ...], ...]
    readings: tuple[ControlReading, ...]
    channel_names: tuple[str, ...]
    notes: tuple[str, ...]

    def as_configuration(self) -> list[list[float]]:
        return [list(row) for row in self.matrix]

    def describe(self) -> str:
        width = max([len(name) for name in self.channel_names] + [8])
        header = " " * (width + 2) + "  ".join(f"{name:>{width}}" for name in self.channel_names)
        rows = [
            f"{self.channel_names[index]:<{width}}  "
            + "  ".join(f"{share:>{width}.3f}" for share in row)
            for index, row in enumerate(self.matrix)
        ]
        return "\n".join(
            [
                "Share of each channel's signal (columns) recorded by each detector (rows):",
                header,
                *rows,
            ]
        )


def _objects_of(plane: NDArray[np.float64], minimum_pixels: int) -> NDArray[np.bool_]:
    """Where the stain is in one control."""
    labels, _ = segment(
        plane,
        smoothing=1.0,
        minimum_pixels=minimum_pixels,
        exclude_border=False,
        split_touching=False,
    )
    return np.asarray(labels > 0)


def _read_control(
    image: SampleImage, stained: int, channels: int, minimum_pixels: int
) -> ControlReading:
    """Every channel, read inside the objects of the stained one."""
    if stained >= len(image.channel_pixels):
        raise InvalidInputError(
            f"{image.name} is a control for channel {stained} and has "
            f"{len(image.channel_pixels) or 1} channels",
            [{"code": "missing_channel", "image": image.name, "channel": stained}],
        )
    if len(image.channel_pixels) != channels:
        raise InvalidInputError(
            f"{image.name} has {len(image.channel_pixels)} channels and another control has "
            f"{channels}. Every control has to be photographed through the same channels.",
            [{"code": "channels_differ", "image": image.name}],
        )
    own = np.asarray(image.channel_pixels[stained], dtype=float)
    objects = _objects_of(own, minimum_pixels)
    outside = ~objects
    if not objects.any() or not outside.any():
        raise InvalidInputError(
            f"{image.name} holds no objects in channel {stained}, so there is nothing to measure "
            "the other channels against",
            [{"code": "no_objects", "image": image.name}],
        )
    inside: list[float] = []
    for index in range(channels):
        channel = np.asarray(image.channel_pixels[index], dtype=float)
        background = float(channel[outside].mean())
        inside.append(float(channel[objects].mean()) - background)
    own_background = float(own[outside].mean())
    contrast = float(own[objects].mean()) / own_background if own_background > 0 else float("inf")
    return ControlReading(
        image=image.name,
        stained_channel=stained,
        object_pixels=int(objects.sum()),
        inside=tuple(inside),
        contrast=contrast,
        clipped=float((own[objects] >= _CEILING).mean()),
    )


def measure_bleed(
    images: Sequence[SampleImage],
    stained_of: Mapping[str, int],
    *,
    channel_names: Sequence[str] = (),
    minimum_pixels: int = 30,
) -> BleedMeasurement:
    """Bleed matrix from at least one single-stain control per channel.

    Each column is the background-corrected means divided by the stained channel's, so exposure and
    gain cancel out. Saturation doesn't, so saturated controls are left out and reported.
    """
    if not images:
        raise InvalidInputError("Measuring a bleed matrix needs at least one control image")
    channels = len(images[0].channel_pixels)
    if channels < 2:
        raise InvalidInputError(
            f"A bleed matrix describes two channels or more; {images[0].name} has {channels or 1}",
            [{"code": "too_few_channels", "image": images[0].name}],
        )
    missing = [image.name for image in images if image.name not in stained_of]
    if missing:
        raise InvalidInputError(
            f"These images do not say which channel they are a control for: {', '.join(missing)}",
            [{"code": "stain_not_stated", "images": missing}],
        )
    readings = [
        _read_control(image, int(stained_of[image.name]), channels, minimum_pixels)
        for image in images
    ]
    columns: dict[int, list[tuple[float, ...]]] = {}
    notes: list[str] = []
    for reading in readings:
        own = reading.inside[reading.stained_channel]
        if reading.clipped > _MOST_CLIPPED:
            notes.append(
                f"{reading.image} is saturated in {reading.clipped:.1%} of the pixels of its "
                f"own objects in channel {reading.stained_channel}: what was recorded there is "
                "the top of the range rather than the stain, which makes every other channel's "
                "share read too high. It was left out. Photograph it at a shorter exposure."
            )
            continue
        if reading.contrast < _LEAST_CONTRAST or own <= 0.0:
            notes.append(
                f"{reading.image} is {reading.contrast:.2f} times brighter inside its objects "
                f"than outside them in channel {reading.stained_channel}, which is not a stain. "
                "It was left out."
            )
            continue
        columns.setdefault(reading.stained_channel, []).append(
            tuple(float(value) / own for value in reading.inside)
        )
    unmeasured = sorted(set(range(channels)) - set(columns))
    if unmeasured:
        raise InvalidInputError(
            "No usable control for channel"
            + ("s " if len(unmeasured) > 1 else " ")
            + ", ".join(str(index) for index in unmeasured)
            + ". Every channel needs a sample carrying its stain and no other, or its column "
            "would be a guess."
            # The notes say which controls were left out and why, which is usually the answer
            # to "but I gave you one for that channel".
             + ("" if not notes else " " + " ".join(notes)),
            [{"code": "channel_without_control", "channels": unmeasured, "notes": notes}],
        )
    matrix = np.eye(channels)
    for source, measured in columns.items():
        column = np.asarray(measured, dtype=float).mean(axis=0)
        for detector in range(channels):
            share = float(column[detector])
            if detector == source:
                continue
            if share < _LEAST_SHARE:
                share = 0.0
            elif share > _MOST_SHARE:
                notes.append(
                    f"Channel {detector} records {share:.2f} of channel {source}'s signal, which "
                    f"is over the {_MOST_SHARE:g} a correction will accept: at that point the two "
                    "channels are not telling the stains apart."
                )
            matrix[detector, source] = share
    for source, measured in sorted(columns.items()):
        if len(measured) > 1:
            notes.append(f"Channel {source} was measured on {len(measured)} controls, averaged.")
    names = (
        tuple(channel_names)
        if channel_names
        else tuple(f"channel {index}" for index in range(channels))
    )
    if len(names) != channels:
        raise InvalidInputError(
            f"{len(names)} channel names for {channels} channels",
            [{"code": "channel_names_disagree"}],
        )
    return BleedMeasurement(
        matrix=tuple(tuple(float(value) for value in row) for row in matrix),
        readings=tuple(readings),
        channel_names=names,
        notes=tuple(notes),
    )
