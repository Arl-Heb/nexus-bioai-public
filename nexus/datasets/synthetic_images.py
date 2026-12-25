"""Fake microscopy images: blurred, noisy discs with known positions and sizes."""

import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import imageio.v3 as iio
import numpy as np
import pandas as pd
import tifffile
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy import ndimage

from nexus.datasets.images import PIXEL_SIZE_COLUMN
from nexus.datasets.manifest import (
    Access,
    Biology,
    DatasetManifest,
    FileRole,
    Imaging,
    ManifestFile,
    MetadataColumns,
    Modality,
    Projection,
    Source,
    StackAxis,
    Study,
)

METADATA_NAME = "sample_metadata.csv"
ID_COLUMN = "image"
GROUP_COLUMN = "condition"
_DEPTH = np.iinfo(np.uint16).max


class SyntheticImageConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    dataset_id: str = Field(
        default="synthetic-images", description="Name the dataset is written under"
    )
    seed: int = Field(default=1, ge=0, description="Seed for the images; same seed, same pixels")
    images: int = Field(default=8, ge=2, le=200, description="Images drawn, split between groups")
    size: int = Field(default=256, ge=64, le=2048, description="Images are square")
    objects: int = Field(default=25, ge=1, le=500, description="Discs in a control image")
    extra_objects: int = Field(
        default=10, ge=0, le=500, description="Added in the affected group, the planted effect"
    )
    radius: float = Field(default=7.0, gt=1, le=50, description="Mean disc radius, in pixels")
    radius_spread: float = Field(
        default=1.0, ge=0, le=20, description="Spread of the radii around it, in pixels"
    )
    brightness: float = Field(default=0.45, gt=0, le=1, description="Disc intensity above noise")
    background: float = Field(
        default=0.12, ge=0, le=0.9, description="Level the empty image sits at, as a fraction"
    )
    blur: float = Field(default=1.5, ge=0, le=10, description="Point spread, in pixels")
    noise: float = Field(default=0.01, ge=0, le=0.5, description="Read noise, as a fraction")
    stain: float | None = Field(
        default=None,
        gt=0,
        le=1,
        description=(
            "Brightness of a second channel inside the discs, as a stain recorded in its own "
            "channel is. None writes a single-channel image."
        ),
    )
    stain_contrast: float = Field(
        default=0.0,
        ge=0,
        le=5,
        description="How much brighter the stain is in the affected group, as a fraction",
    )
    pixel_size_um: float | None = Field(
        default=None,
        gt=0,
        le=10_000,
        description=(
            "Width of one pixel in micrometres, written into the metadata. None leaves the set "
            "without a scale, as an instrument that records none would."
        ),
    )
    frames: int = Field(
        default=0,
        ge=0,
        le=50,
        description=(
            "Write each image as a time series of this many frames, with every disc moving at "
            "its own constant speed plus a little wander. 0 writes one frame per image, as a "
            "fixed field of view."
        ),
    )
    interleaved_stain: bool = Field(
        default=False,
        description=(
            "Record the stain as a channel of its own at every moment, so the file holds "
            "channels and moments at once, the way a multi-channel time lapse is written: every "
            "moment of the shapes, then every moment of the stain. Needs 'frames' and 'stain'."
        ),
    )
    step: float = Field(
        default=4.0,
        ge=0,
        le=50,
        description="Mean distance a disc moves between frames, in pixels",
    )
    wander: float = Field(
        default=1.0,
        ge=0,
        le=20,
        description="Random part of a step, in pixels: 0 makes every path a straight line",
    )
    divide_at_frame: int = Field(
        default=0,
        ge=0,
        le=50,
        description=(
            "Frame at which the first discs split in two, each daughter holding half the "
            "parent's area and travelling beside it. 0 divides nothing."
        ),
    )
    dividing_discs: int = Field(
        default=0,
        ge=0,
        le=100,
        description="How many of each image's discs divide at that frame",
    )
    growth_per_frame: float = Field(
        default=0.0,
        ge=-2,
        le=2,
        description=(
            "How much each disc's radius changes per frame, in pixels. Positive grows them, "
            "negative shrinks them. 0 leaves every disc the size it started."
        ),
    )
    illumination_falloff: float = Field(
        default=0.0,
        ge=0,
        le=0.8,
        description=(
            "How much dimmer the corners are than the middle, as a share. The whole image is "
            "multiplied by it, objects included, which is what uneven lighting does and what a "
            "flat field undoes. 0 lights the field evenly."
        ),
    )
    touching_pairs: int = Field(
        default=0,
        ge=0,
        le=20,
        description=(
            "Pairs of discs sent at one another so they overlap for a few frames and then part, "
            "which looks like a division to anything reading areas and positions alone. 0 sends "
            "none."
        ),
    )

    @model_validator(mode="after")
    def _check_lapse(self) -> "SyntheticImageConfig":
        if self.interleaved_stain and not (self.frames and self.stain is not None):
            raise ValueError(
                "'interleaved_stain' writes a channel beside every moment, so it needs both "
                "'frames' and 'stain'"
            )
        return self


@dataclass(frozen=True)
class SyntheticImages:
    manifest: DatasetManifest
    planes: dict[str, NDArray[np.float64]]
    metadata: pd.DataFrame
    masks: dict[str, NDArray[np.bool_]] = field(default_factory=dict)
    # Per image: the discs that were drawn, as centre and radius.
    objects: dict[str, list[tuple[float, float, float]]] = field(default_factory=dict)
    # Per image, per disc: where its centre sat in each frame. Empty unless frames were drawn.
    tracks: dict[str, list[list[tuple[float, float]]]] = field(default_factory=dict)
    # Per image, per disc: the frame its track starts at. All zero unless discs divided.
    track_starts: dict[str, list[int]] = field(default_factory=dict)
    # Per image: (frame, parent disc, daughter disc) for every division drawn.
    divisions: dict[str, list[tuple[int, int, int]]] = field(default_factory=dict)
    # Per image: (frame they are closest, first disc, second disc) for every pair sent to touch.
    touches: dict[str, list[tuple[int, int, int]]] = field(default_factory=dict)

    def write(self, directory: Path) -> None:
        """One channel goes out as 16-bit PNG, several as TIFF, since PNG can't do 16-bit colour
        here.
        """
        directory.mkdir(parents=True, exist_ok=True)
        for name, plane in self.planes.items():
            pixels = np.round(plane * _DEPTH).astype(np.uint16)
            colour = plane.ndim >= 3 and plane.shape[-1] in (3, 4)
            if colour:
                tifffile.imwrite(directory / name, pixels, photometric="rgb")
            elif plane.ndim == 3:
                # A stack of greyscale frames: one page each, which is how a time series of a
                # single channel is recorded.
                tifffile.imwrite(directory / name, pixels, photometric="minisblack")
            else:
                iio.imwrite(directory / name, pixels)
        self.metadata.to_csv(directory / METADATA_NAME, index=False, lineterminator="\n")
        (directory / "manifest.json").write_text(
            self.manifest.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )
        (directory / "known_truth.json").write_text(
            json.dumps(
                {name: [list(item) for item in items] for name, items in self.objects.items()},
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )


def _stain_channel(
    config: SyntheticImageConfig,
    mask: NDArray[np.bool_],
    level: float,
    generator: np.random.Generator,
) -> NDArray[np.float64]:
    """A second channel that holds the stain and nothing else, blurred and noised alike."""
    plane = level * mask
    if config.blur:
        plane = np.asarray(ndimage.gaussian_filter(plane, config.blur), dtype=float)
    plane = plane + generator.normal(0.0, config.noise, plane.shape)
    return np.clip(plane, 0.0, 1.0)


def _place(
    config: SyntheticImageConfig, count: int, generator: np.random.Generator
) -> list[tuple[float, float, float]]:
    """Far enough apart that each disc is one object."""
    size = config.size
    drawn: list[tuple[float, float, float]] = []
    margin = config.radius + 3 * config.radius_spread + 2
    attempts = 0
    while len(drawn) < count and attempts < count * 200:
        attempts += 1
        row, column = generator.uniform(margin, size - margin, size=2)
        radius = float(
            np.clip(generator.normal(config.radius, config.radius_spread), 2.0, config.radius * 3)
        )
        # Keep a gap of two pixels, so that blurring cannot merge two discs into one object.
        if any(
            np.hypot(row - other_row, column - other_column) < radius + other_radius + 4
            for other_row, other_column, other_radius in drawn
        ):
            continue
        drawn.append((row, column, radius))
    if len(drawn) < count:
        raise ValueError(
            f"Only {len(drawn)} of {count} discs fit in a {size} by {size} image; use a larger "
            "image, fewer objects or a smaller radius"
        )
    return drawn


def illumination_gain(size: int, falloff: float) -> NDArray[np.float64]:
    """A radial vignette: 1 in the middle, 1 - falloff at the corners, as a lens gives."""
    axis = (np.arange(size, dtype=float) - (size - 1) / 2.0) / ((size - 1) / 2.0)
    rows, columns = np.meshgrid(axis, axis, indexing="ij")
    radius = np.sqrt(rows**2 + columns**2) / np.sqrt(2.0)
    return np.asarray(1.0 - falloff * radius**2, dtype=float)


def _render(
    config: SyntheticImageConfig,
    discs: list[tuple[float, float, float]],
    generator: np.random.Generator,
    stain: float = 0.0,
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Draw the discs, blur them and add noise, as an instrument would."""
    size = config.size
    rows, columns = np.mgrid[0:size, 0:size].astype(float)
    mask = np.zeros((size, size), dtype=bool)
    for row, column, radius in discs:
        mask |= (rows - row) ** 2 + (columns - column) ** 2 <= radius**2

    # A shaded background, as uneven illumination produces.
    gradient = config.background * (0.6 + 0.8 * rows / size)
    plane = gradient + config.brightness * mask
    if config.blur:
        plane = np.asarray(ndimage.gaussian_filter(plane, config.blur), dtype=float)
    if config.illumination_falloff:
        # The lighting multiplies what is there, so it dims an object and its background alike.
        plane = plane * illumination_gain(size, config.illumination_falloff)
    # Shot noise scales with intensity; read noise does not.
    plane = plane + generator.normal(0.0, config.noise, plane.shape)
    plane = (
        plane + generator.normal(0.0, 1.0, plane.shape) * np.sqrt(np.clip(plane, 0, None)) * 0.01
    )
    plane = np.clip(plane, 0.0, 1.0)
    if stain:
        # Channel 0 holds the shapes, channel 1 the stain, channel 2 nothing, which is how a
        # two-colour acquisition arrives once it is saved as RGB.
        plane = np.stack(
            [plane, _stain_channel(config, mask, stain, generator), np.zeros_like(plane)], axis=-1
        )
    return plane, mask


def _draw(
    config: SyntheticImageConfig, count: int, generator: np.random.Generator, stain: float = 0.0
) -> tuple[NDArray[np.float64], NDArray[np.bool_], list[tuple[float, float, float]]]:
    """One frame: place the discs, then draw them."""
    discs = _place(config, count, generator)
    plane, mask = _render(config, discs, generator, stain)
    return plane, mask, discs


def _series(
    config: SyntheticImageConfig, count: int, generator: np.random.Generator, stain: float = 0.0
) -> tuple[
    NDArray[np.float64],
    NDArray[np.bool_],
    list[tuple[float, float, float]],
    list[list[tuple[float, float]]],
    list[int],
    list[tuple[int, int, int]],
    list[tuple[int, int, int]],
]:
    """A time series: the same discs drawn frame by frame, each moving at its own speed.

    Where the configuration asks for it, a disc divides into two of half its area travelling
    beside one another, which is the one event a tracker cannot read from positions alone.
    """
    discs = _place(config, count, generator)
    angles = [float(value) for value in generator.uniform(0.0, 2.0 * np.pi, len(discs))]
    drawn_speeds = np.abs(generator.normal(config.step, config.step / 3.0, len(discs)))
    speeds = [float(value) for value in drawn_speeds]
    positions = [(row, column) for row, column, _ in discs]
    radii = [radius for _, _, radius in discs]
    alive = [True] * len(discs)
    born = [0] * len(discs)
    tracks: list[list[tuple[float, float]]] = [[place] for place in positions]
    divisions: list[tuple[int, int, int]] = []
    touches = _send_together(config, generator, positions, radii, angles, speeds)
    for which, place in enumerate(positions):
        tracks[which] = [place]
    frames, masks = [], []
    for index in range(config.frames):
        if index and index == config.divide_at_frame:
            for parent in range(min(config.dividing_discs, len(discs))):
                if not alive[parent]:
                    continue
                alive[parent] = False
                row, column = positions[parent]
                half = float(radii[parent] / np.sqrt(2.0))
                across = angles[parent] + np.pi / 2.0
                for side in (1.0, -1.0):
                    offset = side * (half + 1.0)
                    place = (row + offset * np.sin(across), column + offset * np.cos(across))
                    positions.append(place)
                    radii.append(half)
                    # The daughters keep their parent's heading, so they stay beside one
                    # another and drift apart rather than flying off in a single frame.
                    angles.append(angles[parent] + side * 0.15)
                    speeds.append(speeds[parent])
                    alive.append(True)
                    born.append(index)
                    tracks.append([place])
                    divisions.append((index, parent, len(tracks) - 1))
        if index:
            for which, (place, angle, speed) in enumerate(
                zip(positions, angles, speeds, strict=True)
            ):
                if not alive[which] or born[which] == index:
                    continue
                if config.growth_per_frame:
                    # A radius, not an area: a disc growing steadily is what a cell does, and
                    # the area then grows faster than the frame count, which is the point.
                    radii[which] = max(1.0, radii[which] + config.growth_per_frame)
                step = (
                    speed * np.sin(angle) + generator.normal(0.0, config.wander),
                    speed * np.cos(angle) + generator.normal(0.0, config.wander),
                )
                positions[which] = (place[0] + step[0], place[1] + step[1])
                tracks[which].append(positions[which])
        inside = [
            (row, column, radius)
            for which, ((row, column), radius) in enumerate(zip(positions, radii, strict=True))
            if alive[which] and 0 <= row < config.size and 0 <= column < config.size
        ]
        plane, mask = _render(config, inside, generator, stain)
        frames.append(plane)
        masks.append(mask)
    return np.stack(frames), np.stack(masks), discs, tracks, born, divisions, touches


def _imaging_for(config: SyntheticImageConfig) -> Imaging:
    if config.interleaved_stain:
        return Imaging(
            planes_are=StackAxis.CHANNEL,
            moments_per_channel=config.frames,
            time_index=0,
            channel_names=["shapes", "stain"],
        )
    if config.frames:
        return Imaging(projection=Projection.PLANE, plane_index=0, planes_are=StackAxis.TIME)
    return Imaging()


def _send_together(
    config: SyntheticImageConfig,
    generator: np.random.Generator,
    positions: list[tuple[float, float]],
    radii: list[float],
    angles: list[float],
    speeds: list[float],
) -> list[tuple[int, int, int]]:
    """Send pairs of discs at one another so they overlap in the middle of the series and part.

    They pass each other at constant speed, which is all it takes: while they overlap the
    renderer draws one object, and what comes out the other side is two objects of the areas
    that went in. That is the case a division detector has to tell apart from a division, and
    positions and areas on their own cannot (decision 219).
    """
    touches: list[tuple[int, int, int]] = []
    pairs = min(config.touching_pairs, len(positions) // 2)
    if not pairs or config.frames < 4:
        return touches
    meet = config.frames // 2
    for pair in range(pairs):
        first, second = 2 * pair, 2 * pair + 1
        radius = max(radii[first], radii[second])
        radii[first] = radii[second] = radius
        heading = float(generator.uniform(0.0, 2.0 * np.pi))
        speed = max(config.step, radius / 2.0)
        # Far enough apart at the start that they are two objects until they meet.
        reach = speed * meet
        middle = (
            float(generator.uniform(reach + radius, config.size - reach - radius)),
            float(generator.uniform(reach + radius, config.size - reach - radius)),
        )
        across = heading + np.pi / 2.0
        # They pass shoulder to shoulder rather than through one another's centres, so what the
        # renderer draws while they overlap is two discs pressed together, not one disc.
        offset = radius * 0.7
        for which, side in ((first, 1.0), (second, -1.0)):
            positions[which] = (
                middle[0] - side * reach * np.sin(heading) + side * offset * np.sin(across),
                middle[1] - side * reach * np.cos(heading) + side * offset * np.cos(across),
            )
            angles[which] = heading if side > 0 else heading + np.pi
            speeds[which] = speed
        touches.append((meet, first, second))
    return touches


def generate_images(config: SyntheticImageConfig) -> SyntheticImages:
    """One configuration always gives the same images, in both groups."""
    generator = np.random.default_rng(config.seed)
    planes, masks, objects, rows = {}, {}, {}, []
    tracks: dict[str, list[list[tuple[float, float]]]] = {}
    starts: dict[str, list[int]] = {}
    divisions: dict[str, list[tuple[int, int, int]]] = {}
    touches: dict[str, list[tuple[int, int, int]]] = {}
    for index in range(config.images):
        affected = index % 2 == 1
        expected = config.objects + (config.extra_objects if affected else 0)
        # Poisson, because a field of view holds a random number of objects, not a fixed one.
        count = max(1, int(generator.poisson(expected)))
        stacked = config.frames > 0
        name = (
            f"image_{index:03d}.tif"
            if config.stain is not None or stacked
            else f"image_{index:03d}.png"
        )
        stain = (
            config.stain * (1.0 + config.stain_contrast if affected else 1.0)
            if config.stain is not None
            else 0.0
        )
        if stacked:
            plane, mask, drawn, path, born, divided, met = _series(
                config, count, generator, 0.0 if config.interleaved_stain else min(stain, 1.0)
            )
            tracks[name], starts[name], divisions[name] = path, born, divided
            touches[name] = met
            if config.interleaved_stain:
                # Channel-major: every moment of the shapes, then every moment of the stain.
                lit = [_stain_channel(config, frame, min(stain, 1.0), generator) for frame in mask]
                plane = np.concatenate([plane, np.stack(lit)])
        else:
            plane, mask, drawn = _draw(config, count, generator, min(stain, 1.0))
        planes[name], masks[name], objects[name] = plane, mask, drawn
        rows.append(
            {
                ID_COLUMN: name,
                GROUP_COLUMN: "case" if affected else "control",
                "subject_id": f"SUBJ{index:03d}",
                "planted_objects": count,
                **(
                    {PIXEL_SIZE_COLUMN: config.pixel_size_um}
                    if config.pixel_size_um is not None
                    else {}
                ),
            }
        )
    manifest = DatasetManifest(
        dataset_id=config.dataset_id,
        name="Synthetic image set",
        description=(
            "Computer-generated images of bright discs on a shaded background. They are not "
            "pictures of tissue, cells or a patient, and no instrument recorded them. Generator "
            f"settings: {config.model_dump_json()}"
        ),
        source=Source(repository="synthetic", retrieved_at=datetime.now(UTC).date()),
        access=Access(classification="synthetic", license_or_terms="Generated by NEXUS BioAI"),
        biology=Biology(organism="synthetic", modality=Modality.IMAGING),
        imaging=_imaging_for(config),
        study=Study(design="Simulated image set with planted objects", sample_count=len(planes)),
        metadata_columns=MetadataColumns(sample_id=ID_COLUMN, subject_id="subject_id"),
        files=[
            *(ManifestFile(name=name, role=FileRole.IMAGE) for name in planes),
            ManifestFile(name=METADATA_NAME, role=FileRole.SAMPLE_METADATA),
        ],
    )
    return SyntheticImages(
        manifest, planes, pd.DataFrame(rows), masks, objects, tracks, starts, divisions, touches
    )
