"""Read image datasets as greyscale floats from 0 to 1.

Stacks are refused unless the manifest says how to flatten them.
"""

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import imageio.v3 as iio
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from pydantic import BaseModel

from nexus.core.errors import InvalidInputError
from nexus.datasets.burnin import look_for_text
from nexus.datasets.checks import DatasetCheck, examples
from nexus.datasets.dicom import DicomRead, read_dicom, stack_series
from nexus.datasets.imagescale import ScaleRead, file_pixel_size
from nexus.datasets.manifest import (
    _MAX_CHANNELS,
    DatasetManifest,
    FileRole,
    Imaging,
    PlaneOrder,
    Projection,
    StackAxis,
)
from nexus.datasets.nifti import read_nifti

_SUFFIXES = {".png", ".tif", ".tiff"}
_TIFF_SUFFIXES = {".tif", ".tiff"}
_DICOM_SUFFIXES = {".dcm", ".dicom"}
_NIFTI_SUFFIXES = {".nii"}
_TABLE_SUFFIXES = {".csv", ".tsv"}
_MAX_FILE_BYTES = 100 * 1024 * 1024
_MAX_PIXELS = 64_000_000
# Every image of a dataset is held in memory at once, as 8 bytes a pixel, so the whole set is
# bounded as well as each image: 256 million pixels is about 2 GiB.
_MAX_TOTAL_PIXELS = 256_000_000
# Below this an image is a thumbnail, not something to measure objects in.
MIN_SIDE = 32
# Intensities within this of the top of the range are counted as clipped.
SATURATION_MARGIN = 1e-6
_SATURATED_SHARE = 0.01
# PNG and TIFF tags are often wrong, so the metadata comes first. DICOM's PixelSpacing is reliable
# (decision 47).
PIXEL_SIZE_COLUMN = "pixel_size_um"
_MAX_PIXEL_SIZE_UM = 10_000.0
# Exposure and gain change the pixels but not the sample (decision 160).
EXPOSURE_COLUMN = "exposure_ms"
GAIN_COLUMN = "gain"
_MAX_EXPOSURE_MS = 600_000.0
_MAX_GAIN = 1_000.0
# How far a stated pixel size may sit from the one in the file before the two are worth
# reporting as a disagreement.
_SCALE_DISAGREEMENT = 0.01


class ImageSummary(BaseModel):
    kind: Literal["images"] = "images"
    image_count: int
    width: int
    height: int
    distinct_shapes: int
    metadata_columns: list[str]
    pixel_sizes_um: list[float] = []
    projection: str = Projection.SINGLE_PLANE.value
    planes_are: str = StackAxis.UNSTATED.value
    stacked_images: int = 0


@dataclass(frozen=True)
class SampleImage:
    name: str
    pixels: NDArray[np.float64]
    bit_depth: int
    channels: int
    metadata: dict[str, str]
    scale_source: str = "none"
    """Where ``pixel_size_um`` came from: 'metadata', the record in the file that stated
    it, or 'none'."""
    modality: str = ""
    """The DICOM modality, where the file states one."""
    planes: int = 1
    """Planes in the file before projection: 1 for a plain two-dimensional image."""
    pixel_size_um: float | None = None
    """Width of one pixel in micrometres, from the metadata, or None when it was not stated."""
    channel_pixels: tuple[NDArray[np.float64], ...] = ()
    """Each channel on its own, for an image that has several. Empty for a greyscale image,
    whose only channel is ``pixels``."""
    exposure_ms: float | None = None
    """How long the detector collected light, where the metadata states it."""
    gain: float | None = None
    """How much the signal was amplified, where the metadata states it."""

    @property
    def shape(self) -> tuple[int, int]:
        height, width = self.pixels.shape
        return int(height), int(width)


ImageCheck = DatasetCheck[list[SampleImage], ImageSummary]


def _flatten_stack(
    array: NDArray[Any], name: str, imaging: Imaging, check: ImageCheck
) -> NDArray[Any] | None:
    """Flatten the way the manifest says."""
    if imaging.projection is Projection.SINGLE_PLANE:
        check.error(
            "unsupported_shape",
            f"{name}: {array.shape[0]} stacked planes. Which plane a measurement came from has "
            "to be a recorded choice: set 'imaging.projection' in the manifest to maximum, mean "
            "or plane, or split the stack before registering it.",
        )
        return None
    if imaging.projection is Projection.PLANE:
        index = imaging.plane_index or 0
        if index >= array.shape[0]:
            check.error(
                "missing_plane",
                f"{name}: the manifest asks for plane {index}, and the file holds {array.shape[0]}",
            )
            return None
        return np.asarray(array[index])
    if imaging.projection is Projection.MAXIMUM:
        return np.asarray(array.max(axis=0))
    return np.asarray(array.mean(axis=0))


def _per_channel(
    array: NDArray[Any], name: str, imaging: Imaging, check: ImageCheck
) -> NDArray[Any] | None:
    """Channels by the other axis, as (channel, other, row, column). Twelve planes could be 3x4
    or 4x3, so the manifest has to say.
    """
    inner = imaging.depths_per_channel or imaging.moments_per_channel
    if inner is None:
        return None
    called = "depths" if imaging.depths_per_channel else "moments"
    planes = int(array.shape[0])
    if planes % inner:
        check.error(
            "planes_do_not_divide",
            f"{name}: {planes} planes cannot be {inner} {called} of a whole number of channels. "
            f"Either the file holds something else or '{called[:-1]}s_per_channel' is wrong.",
        )
        return None
    channels = planes // inner
    first = imaging.plane_order is PlaneOrder.CHANNEL_MAJOR
    shape = (channels, inner) if first else (inner, channels)
    ordered = array.reshape(*shape, *array.shape[1:])
    if imaging.plane_order is not PlaneOrder.CHANNEL_MAJOR:
        ordered = np.swapaxes(ordered, 0, 1)
    return np.asarray(ordered)


def _split_axes(
    array: NDArray[Any], name: str, imaging: Imaging, check: ImageCheck
) -> NDArray[Any] | None:
    """Split a file that holds channels and depths, or channels and moments."""
    ordered = _per_channel(array, name, imaging, check)
    if ordered is None:
        return None if imaging.depths_per_channel or imaging.moments_per_channel else array
    if imaging.moments_per_channel is not None:
        moment = imaging.time_index or 0
        if moment >= ordered.shape[1]:
            check.error(
                "moment_not_in_file",
                f"{name}: 'time_index' asks for moment {moment} of {ordered.shape[1]}.",
            )
            return None
        # The moments are not flattened: one of them is measured, and tracking reads them all.
        return np.asarray(ordered[:, moment])
    flattened = [_flatten_stack(np.asarray(plane), name, imaging, check) for plane in ordered]
    if any(plane is None for plane in flattened):
        return None
    return np.stack([np.asarray(plane) for plane in flattened])


def _to_plane(
    array: NDArray[Any], name: str, imaging: Imaging, check: ImageCheck
) -> tuple[NDArray[np.float64], tuple[NDArray[np.float64], ...]] | None:
    """The greyscale plane, plus each channel when there are several."""
    depth = array.dtype
    if (
        imaging.planes_are is StackAxis.CHANNEL
        and (imaging.depths_per_channel is not None or imaging.moments_per_channel is not None)
        and array.ndim == 3
        and array.shape[0] > 1
    ):
        split = _split_axes(array, name, imaging, check)
        if split is None:
            return None
        array = split
    if imaging.planes_are is StackAxis.CHANNEL and array.ndim == 3 and array.shape[0] > 1:
        # A stack whose planes are channels: the planes are not flattened into one, they are
        # the channels. The plane measured on is their mean, as it is for an RGB image.
        if array.shape[0] > _MAX_CHANNELS:
            check.error(
                "too_many_channels",
                f"{name}: {array.shape[0]} planes are stated to be channels. More than "
                f"{_MAX_CHANNELS} is a depth or a time series read as channels by mistake.",
            )
            return None
        if imaging.channel_names and len(imaging.channel_names) != array.shape[0]:
            check.error(
                "channel_names_disagree",
                f"{name}: {len(imaging.channel_names)} channel names for "
                f"{array.shape[0]} planes. Name every channel or none of them.",
            )
            return None
        stack = np.asarray(array, dtype=float)
        scale = float(np.iinfo(depth).max) if np.issubdtype(depth, np.integer) else 1.0
        if scale == 1.0 and stack.size and (stack.min() < 0.0 or stack.max() > 1.0):
            check.error(
                "out_of_range",
                f"{name}: floating point intensities outside 0 to 1 "
                f"({stack.min():.3g} to {stack.max():.3g})",
            )
            return None
        separate = tuple(stack[index] / scale for index in range(stack.shape[0]))
        return np.asarray(stack.mean(axis=0) / scale, dtype=float), separate
    if array.ndim == 4 and array.shape[3] in (3, 4):
        # A stack of colour planes: flatten the stack first, then the channels.
        flattened = _flatten_stack(array, name, imaging, check)
        if flattened is None:
            return None
        array = np.asarray(flattened)
    elif array.ndim == 3 and array.shape[2] not in (3, 4):
        flattened = _flatten_stack(array, name, imaging, check)
        if flattened is None:
            return None
        array = np.asarray(flattened)
    channels: tuple[NDArray[np.float64], ...] = ()
    if array.ndim == 3 and array.shape[2] in (3, 4):
        # Colour. The alpha channel says nothing about intensity, so it is dropped.
        plane = array[:, :, :3].mean(axis=2)
        channels = tuple(np.asarray(array[:, :, index], dtype=float) for index in range(3))
    elif array.ndim == 2:
        plane = array
    else:
        check.error(
            "unsupported_shape",
            f"{name}: an array of shape {tuple(array.shape)}. A single two-dimensional plane, an "
            "RGB image or a stack of either is expected.",
        )
        return None
    values = np.asarray(plane, dtype=float)
    # The scale comes from the dtype the file was written in: a mean projection of 16-bit
    # planes is floating point, and dividing it by its own maximum would stretch it.
    if np.issubdtype(depth, np.integer):
        full = float(np.iinfo(depth).max)
        values = values / full
        channels = tuple(channel / full for channel in channels)
    elif values.size and (values.min() < 0.0 or values.max() > 1.0):
        check.error(
            "out_of_range",
            f"{name}: floating point intensities outside 0 to 1 "
            f"({values.min():.3g} to {values.max():.3g})",
        )
        return None
    return values, channels


def read_planes(
    path: Path, *, imaging: Imaging | None = None, channel: int = 0
) -> NDArray[np.float64]:
    """Every frame, unflattened, for tracking. Scaled the same way as the loader.

    Where the file interleaves channels and moments, only the moments of one channel are frames;
    the rest are the same moments in another stain, and following objects through all of them
    would be following each object several times over.
    """
    array = np.asarray(iio.imread(path.read_bytes(), index=...))  # type: ignore[arg-type]
    if array.ndim >= 3 and array.shape[0] == 1:
        array = array[0]
    depth = array.dtype
    if array.ndim == 2:
        array = array[None, :, :]
    elif array.ndim == 3 and array.shape[2] in (3, 4):
        array = array[None, :, :, :]
    if imaging is not None and imaging.moments_per_channel is not None and array.ndim >= 3:
        moments = imaging.moments_per_channel
        channels = int(array.shape[0]) // moments
        if channels and not int(array.shape[0]) % moments:
            first = imaging.plane_order is PlaneOrder.CHANNEL_MAJOR
            shape = (channels, moments) if first else (moments, channels)
            ordered = array.reshape(*shape, *array.shape[1:])
            if imaging.plane_order is not PlaneOrder.CHANNEL_MAJOR:
                ordered = np.swapaxes(ordered, 0, 1)
            array = np.asarray(ordered[min(channel, channels - 1)])
    if array.ndim == 4:
        # Colour frames: the shapes are measured on the mean of the channels, as elsewhere.
        array = array[:, :, :, :3].mean(axis=3)
    planes = np.asarray(array, dtype=float)
    if np.issubdtype(depth, np.integer):
        planes = planes / float(np.iinfo(depth).max)
    return planes


def _depth(array: NDArray[Any]) -> int:
    return int(np.iinfo(array.dtype).bits) if np.issubdtype(array.dtype, np.integer) else 32


@dataclass(frozen=True)
class _Read:
    plane: NDArray[np.float64]
    bit_depth: int
    channels: int
    planes: int
    channel_planes: tuple[NDArray[np.float64], ...] = ()
    pixel_size_um: float | None = None
    scale_source: str = ""
    modality: str = ""


def _read_dicom_file(name: str, path: Path, imaging: Imaging, check: ImageCheck) -> _Read | None:
    read = read_dicom(path.read_bytes(), name)
    for code, message in read.warnings:
        check.warn(code, message)
    for code, message in read.errors:
        check.error(code, message)
    if read.image is None:
        return None
    image = read.image
    values = image.pixels
    if values.ndim == 3:
        flattened = _flatten_stack(values, name, imaging, check)
        if flattened is None:
            return None
        values = np.asarray(flattened, dtype=float)
    if values.ndim != 2:
        check.error(
            "unsupported_shape",
            f"{name}: an array of shape {tuple(values.shape)}; one plane or a stack is expected.",
        )
        return None
    return _Read(
        plane=values,
        bit_depth=image.bit_depth,
        channels=1,
        planes=image.planes,
        pixel_size_um=image.pixel_size_um,
        scale_source="DICOM pixel spacing",
        modality=image.modality,
    )


def _dicom_series(
    manifest: DatasetManifest, paths: Mapping[str, Path], imaging: Imaging, check: ImageCheck
) -> tuple[dict[str, _Read], set[str]]:
    """Group DICOM files into volumes, named after the first slice so metadata still joins."""
    read = DicomRead()
    by_series: dict[str, list[tuple[str, Any]]] = {}
    for file in manifest.files:
        if file.role is not FileRole.IMAGE:
            continue
        if _image_suffix(file.name) not in _DICOM_SUFFIXES:
            continue
        one = read_dicom(paths[file.name].read_bytes(), file.name)
        for code, message in one.warnings:
            check.warn(code, message)
        for code, message in one.errors:
            check.error(code, message)
        if one.image is not None:
            by_series.setdefault(one.image.series_uid, []).append((file.name, one.image))
    volumes: dict[str, _Read] = {}
    absorbed: set[str] = set()
    for files in by_series.values():
        series = stack_series(files, read)
        if series is None:
            continue
        values: NDArray[np.float64] = series.planes
        if len(values) > 1:
            flattened = _flatten_stack(values, series.names[0], imaging, check)
            if flattened is None:
                continue
            plane = np.asarray(flattened, dtype=float)
        else:
            plane = np.asarray(values[0], dtype=float)
        spacing = (
            f"{series.slice_spacing_um / 1000:g} mm" if series.slice_spacing_um else "unstated"
        )
        check.warn(
            "dicom_series_read",
            f"{series.names[0]}: {len(series.planes)} slices read as one volume, ordered by "
            f"{series.ordered_by}, {spacing} apart. The spacing is not used by any in-plane "
            "measurement; it is stated so a measurement along the stack is not assumed.",
        )
        volumes[series.names[0]] = _Read(
            plane=plane,
            bit_depth=series.bit_depth,
            channels=1,
            planes=len(series.planes),
            pixel_size_um=series.pixel_size_um,
            scale_source="DICOM pixel spacing",
            modality=series.modality,
        )
        absorbed.update(series.names[1:])
    for code, message in read.warnings:
        check.warn(code, message)
    for code, message in read.errors:
        check.error(code, message)
    return volumes, absorbed


def _read_nifti_file(name: str, path: Path, imaging: Imaging, check: ImageCheck) -> _Read | None:
    read = read_nifti(path, name, imaging.time_index)
    for code, message in read.warnings:
        check.warn(code, message)
    for code, message in read.errors:
        check.error(code, message)
    if read.volume is None:
        return None
    volume = read.volume
    values: NDArray[np.float64] = volume.planes
    if len(values) > 1:
        flattened = _flatten_stack(values, name, imaging, check)
        if flattened is None:
            return None
        values = np.asarray(flattened, dtype=float)
    else:
        values = np.asarray(values[0], dtype=float)
    if volume.moments > 1:
        apart = (
            f", {volume.seconds_per_moment:g} s apart"
            if volume.seconds_per_moment is not None
            else ", the header stating no time unit"
        )
        check.warn(
            "one_moment_measured",
            f"{name}: the file holds {volume.moments} moments{apart}, and moment "
            f"{volume.moment} was measured. The others were not: a measurement averaged over "
            "moments is a measurement of no moment, and nothing here follows one through time.",
        )
    return _Read(
        plane=values,
        bit_depth=volume.bit_depth,
        channels=1,
        planes=len(volume.planes),
        pixel_size_um=volume.pixel_size_um,
        scale_source="NIfTI voxel size" if volume.pixel_size_um is not None else "none",
    )


def _image_suffix(name: str) -> str:
    """File type, ignoring .gz."""
    stem = Path(name)
    if stem.suffix.lower() == ".gz":
        stem = Path(stem.stem)
    return stem.suffix.lower()


def _read_image(name: str, path: Path, imaging: Imaging, check: ImageCheck) -> _Read | None:
    suffix = _image_suffix(name)
    if suffix not in _SUFFIXES | _DICOM_SUFFIXES | _NIFTI_SUFFIXES:
        check.error("unsupported_format", f"{name}: use .png, .tif, .tiff, .dcm or .nii")
        return None
    if path.stat().st_size > _MAX_FILE_BYTES:
        check.error("too_large", f"{name}: larger than {_MAX_FILE_BYTES // 1024 // 1024} MiB")
        return None
    if suffix in _DICOM_SUFFIXES:
        return _read_dicom_file(name, path, imaging, check)
    if suffix in _NIFTI_SUFFIXES:
        return _read_nifti_file(name, path, imaging, check)
    try:
        # Read the bytes ourselves, since imageio can leak the file handle.
        # index=... reads every page; the default silently returns only the first. imageio's types
        # don't know about it.
        array = np.asarray(iio.imread(path.read_bytes(), index=...))  # type: ignore[arg-type]
        if array.ndim >= 3 and array.shape[0] == 1:
            array = array[0]
    except Exception as error:  # noqa: BLE001 - imageio raises whatever the plugin raises
        check.error("unreadable_image", f"{name}: {type(error).__name__}: {error}")
        return None
    if array.size == 0:
        check.error("unreadable_image", f"{name}: the file holds no pixels")
        return None
    if array.size > _MAX_PIXELS:
        check.error("too_many_pixels", f"{name}: more than {_MAX_PIXELS} pixels")
        return None
    colour = (array.ndim == 3 and array.shape[2] in (3, 4)) or (
        array.ndim == 4 and array.shape[3] in (3, 4)
    )
    as_channels = imaging.planes_are is StackAxis.CHANNEL and array.ndim == 3 and array.shape[0] > 1
    # A file holding both axes states how many depths, or moments, each channel is, so its
    # planes are that many of them times however many channels divide into them.
    per_channel = (
        (imaging.depths_per_channel or imaging.moments_per_channel) if as_channels else None
    )
    channels = (
        int(array.shape[0]) // per_channel
        if per_channel
        else int(array.shape[0])
        if as_channels
        else int(array.shape[-1])
        if colour
        else 1
    )
    # Planes a stack holds, which is 1 once they are read as the channels of one image, and
    # the depth, or the number of moments, of each channel where the planes are both.
    planes = (
        per_channel
        if per_channel
        else 1
        if as_channels
        else int(array.shape[0])
        if array.ndim == 4 or (array.ndim == 3 and not colour)
        else 1
    )
    read = _to_plane(array, name, imaging, check)
    if read is None:
        return None
    plane, channel_planes = read
    height, width = plane.shape
    if min(height, width) < MIN_SIDE:
        check.error("too_small", f"{name}: {width} by {height} pixels, smaller than {MIN_SIDE}")
        return None
    scale = file_pixel_size(path) if suffix in _TIFF_SUFFIXES else ScaleRead()
    for code, message in scale.warnings:
        check.warn(code, f"{name}: {message}")
    if scale.pixel_size_um is not None and (
        scale.pixel_size_um <= 0.0 or scale.pixel_size_um > _MAX_PIXEL_SIZE_UM
    ):
        check.warn(
            "unreadable_scale",
            f"{name}: the file states {scale.pixel_size_um:g} micrometres per pixel, which is "
            f"not a width between 0 and {_MAX_PIXEL_SIZE_UM:g}, so it was not used.",
        )
        scale = ScaleRead()
    return _Read(
        plane=plane,
        bit_depth=_depth(array),
        channels=channels,
        planes=planes,
        pixel_size_um=scale.pixel_size_um,
        scale_source=scale.source,
        channel_planes=channel_planes,
    )


def _read_metadata(
    name: str, path: Path, column: str, check: ImageCheck
) -> dict[str, dict[str, str]] | None:
    separator = "\t" if Path(name).suffix.lower() == ".tsv" else ","
    if Path(name).suffix.lower() not in _TABLE_SUFFIXES:
        check.error("unsupported_format", f"{name}: use .csv or .tsv")
        return None
    try:
        table = pd.read_csv(path, sep=separator, dtype=str, keep_default_na=False)
    except UnicodeDecodeError:
        check.error("not_utf8", f"{name}: the file is not UTF-8 text")
        return None
    except (pd.errors.ParserError, pd.errors.EmptyDataError) as error:
        check.error("unreadable_table", f"{name}: {error}")
        return None
    if column not in table.columns:
        check.error("missing_column", f"{name}: no column {column!r} naming the image files")
        return None
    rows = {
        str(row[column]).strip(): {str(k): str(v) for k, v in row.items()}
        for row in table.to_dict("records")
    }
    if len(rows) != len(table):
        check.error("duplicate_rows", f"{name}: the column {column!r} repeats a value")
        return None
    return rows


def _pixel_size(name: str, row: Mapping[str, str], check: ImageCheck) -> float | None:
    """In micrometres."""
    stated = str(row.get(PIXEL_SIZE_COLUMN, "")).strip()
    if not stated:
        return None
    try:
        value = float(stated)
    except ValueError:
        check.error(
            "invalid_pixel_size",
            f"{name}: {PIXEL_SIZE_COLUMN} is {stated!r}, which is not a number of micrometres",
        )
        return None
    if not np.isfinite(value) or value <= 0.0 or value > _MAX_PIXEL_SIZE_UM:
        check.error(
            "invalid_pixel_size",
            f"{name}: {PIXEL_SIZE_COLUMN} is {stated}, which is not a width between 0 and "
            f"{_MAX_PIXEL_SIZE_UM:g} micrometres",
        )
        return None
    return value


@dataclass
class _Tally:
    """Running totals, because images are dropped as we go."""

    names: list[str] = field(default_factory=list)
    shapes: set[tuple[int, int]] = field(default_factory=set)
    depths: set[int] = field(default_factory=set)
    scales: list[float] = field(default_factory=list)
    described: set[str] = field(default_factory=set)
    clipped: list[str] = field(default_factory=list)
    stacked: int = 0
    first_shape: tuple[int, int] | None = None

    def add(self, image: SampleImage) -> None:
        self.names.append(image.name)
        self.shapes.add(image.shape)
        self.depths.add(image.bit_depth)
        if image.pixel_size_um is not None:
            self.scales.append(image.pixel_size_um)
        if image.metadata:
            self.described.add(image.name)
        if image.planes > 1:
            self.stacked += 1
        if self.first_shape is None:
            self.first_shape = image.shape
        top = float(image.pixels.max())
        share = float((image.pixels >= top - SATURATION_MARGIN).mean())
        if top >= 1.0 - SATURATION_MARGIN and share > _SATURATED_SHARE:
            self.clipped.append(f"{image.name} ({share:.0%})")


def _positive_number(
    name: str, row: Mapping[str, str], column: str, limit: float, units: str, check: ImageCheck
) -> float | None:
    stated = str(row.get(column, "")).strip()
    if not stated:
        return None
    try:
        value = float(stated)
    except ValueError:
        check.error("invalid_" + column, f"{name}: {column} is {stated!r}, which is not a number")
        return None
    if not np.isfinite(value) or value <= 0.0 or value > limit:
        check.error(
            "invalid_" + column,
            f"{name}: {column} is {stated}, which is not {units} between 0 and {limit:g}",
        )
        return None
    return value


def _check_tally(tally: _Tally, check: ImageCheck) -> None:
    """Checks that need more than one image."""
    if len(tally.shapes) > 1:
        check.warn(
            "mixed_shapes",
            f"The images have {len(tally.shapes)} different sizes, so measurements in pixels are "
            "not comparable between them unless the scale is the same.",
        )
    if tally.clipped:
        check.warn(
            "saturated",
            f"More than {_SATURATED_SHARE:.0%} of the pixels are at the top of the range, so "
            f"intensity there is clipped: {examples(tally.clipped)}",
        )
    if len(tally.depths) > 1:
        check.warn("mixed_bit_depths", f"Bit depths differ between images: {sorted(tally.depths)}")
    if tally.scales and len(tally.scales) < len(tally.names):
        check.warn(
            "partial_pixel_size",
            f"{len(tally.scales)} of {len(tally.names)} images state a pixel size in "
            f"{PIXEL_SIZE_COLUMN}, so measurements cannot all be given in micrometres.",
        )
    if len(set(tally.scales)) > 1:
        check.warn(
            "mixed_pixel_sizes",
            "The images were taken at more than one pixel size, so measurements in pixels are "
            "not comparable between them. Physical units are.",
        )


def _walk_images(
    manifest: DatasetManifest,
    paths: Mapping[str, Path],
    check: ImageCheck,
    *,
    bounded: bool = True,
) -> Iterator[SampleImage]:
    """Yield each image as it's checked.

    `bounded` caps the total pixels, for callers that keep them all (decision 157).
    """
    imaging = manifest.imaging or Imaging()
    metadata: dict[str, dict[str, str]] = {}
    columns: list[str] = []
    table_files = [file for file in manifest.files if file.role is FileRole.SAMPLE_METADATA]
    if table_files and manifest.metadata_columns is not None:
        name = table_files[0].name
        rows = _read_metadata(name, paths[name], manifest.metadata_columns.sample_id, check)
        if rows is None:
            return
        metadata = rows
        columns = sorted({key for row in rows.values() for key in row})

    # A microscope's own file, kept beside images that were exported to TIFF and lost their
    # scale on the way out. It is read for its scale and nothing else; its pixels are not read.
    sidecar = _sidecar_scale(manifest, paths, check)
    tally = _Tally()
    pixels = 0
    volumes: dict[str, _Read] = {}
    absorbed: set[str] = set()
    if imaging.dicom_series:
        volumes, absorbed = _dicom_series(manifest, paths, imaging, check)
        if absorbed:
            check.warn(
                "dicom_series_grouped",
                f"{len(absorbed) + len(volumes)} DICOM files were read as {len(volumes)} "
                "series. Each series is one image, named after its first slice in the order "
                "they were stacked.",
            )
    for file in manifest.files:
        if file.role is not FileRole.IMAGE:
            continue
        if file.name in absorbed:
            continue
        read = volumes.get(file.name) or _read_image(file.name, paths[file.name], imaging, check)
        if read is None:
            continue
        pixels += int(read.plane.size)
        if bounded and pixels > _MAX_TOTAL_PIXELS:
            check.error(
                "too_many_pixels_total",
                f"The images hold more than {_MAX_TOTAL_PIXELS} pixels between them, which does "
                "not fit in memory as one dataset. Register fewer or smaller images.",
            )
            return
        written_on = look_for_text(read.plane)
        if written_on.found:
            where = written_on.describe(*read.plane.shape[:2])
            if _image_suffix(file.name) in _DICOM_SUFFIXES:
                # A clinical image with writing on it is refused whatever its header says.
                # The header is written by whatever exported the file; the pixels are not.
                check.error(
                    "burned_in_text",
                    f"{file.name}: the pixels hold what looks like writing - {where}. On a "
                    "clinical image that is usually a name, a date of birth or an operator's "
                    "note, and the file's own BurnedInAnnotation element says nothing about "
                    "it either way. Remove the overlay before registering it; nothing here "
                    "de-identifies anything.",
                )
            else:
                check.warn(
                    "text_in_pixels",
                    f"{file.name}: the pixels hold what looks like writing - {where}. On a "
                    "microscope image that is usually a scale bar's label, which identifies "
                    "nobody, but it is measured as part of the image: an overlay at an "
                    "extreme of the range is bright objects to a segmentation.",
                )
        stated = _pixel_size(file.name, metadata.get(file.name, {}), check)
        if stated is not None and read.pixel_size_um is not None:
            drift = abs(stated - read.pixel_size_um) / read.pixel_size_um
            if drift > _SCALE_DISAGREEMENT:
                check.warn(
                    "scale_disagreement",
                    f"{file.name}: the metadata states {stated:g} micrometres per pixel and the "
                    f"{read.scale_source} in the file states {read.pixel_size_um:g}. The metadata "
                    "is used, because a person wrote it for this dataset.",
                )
        row = metadata.get(file.name, {})
        exposure = _positive_number(
            file.name, row, EXPOSURE_COLUMN, _MAX_EXPOSURE_MS, "a time in milliseconds", check
        )
        amplification = _positive_number(
            file.name, row, GAIN_COLUMN, _MAX_GAIN, "an amplification", check
        )
        scale = stated if stated is not None else read.pixel_size_um
        source = "metadata" if stated is not None else (read.scale_source or "none")
        if scale is None and sidecar is not None and sidecar.pixel_size_um is not None:
            scale, source = sidecar.pixel_size_um, sidecar.source
        elif (
            sidecar is not None
            and sidecar.pixel_size_um is not None
            and read.pixel_size_um is not None
            and abs(sidecar.pixel_size_um - read.pixel_size_um) / read.pixel_size_um
            > _SCALE_DISAGREEMENT
        ):
            check.warn(
                "scale_disagreement",
                f"{file.name}: the {read.scale_source} in the file states "
                f"{read.pixel_size_um:g} micrometres per pixel and the {sidecar.source} beside "
                f"it states {sidecar.pixel_size_um:g}. The image's own is used.",
            )
        image = SampleImage(
            name=file.name,
            pixels=read.plane,
            bit_depth=read.bit_depth,
            channels=read.channels,
            planes=read.planes,
            modality=read.modality,
            metadata=metadata.get(file.name, {}),
            channel_pixels=read.channel_planes,
            pixel_size_um=scale,
            scale_source=source,
            exposure_ms=exposure,
            gain=amplification,
        )
        if float(image.pixels.std()) == 0.0:
            # Reported here rather than with the rest of the whole-set checks, so that a
            # streaming reader hears about an unusable image while it still has it.
            check.error("blank_images", f"Every pixel has the same value in: {file.name}")
        tally.add(image)
        yield image
    if not tally.names:
        if not check.errors:
            check.error("empty_dataset", "The dataset contains no images")
        return
    if metadata:
        missing = sorted(set(tally.names) - tally.described)
        if missing:
            check.error(
                "metadata_missing_rows",
                f"The metadata has no row for: {examples(missing)}. Rows are matched to images by "
                "file name.",
            )
        unused = sorted(set(metadata) - set(tally.names))
        if unused:
            check.warn("metadata_extra_rows", f"Metadata rows with no image: {examples(unused)}")
    _check_tally(tally, check)
    declared = manifest.study.sample_count
    if declared is not None and declared != len(tally.names):
        check.error(
            "sample_count", f"Manifest declares {declared} images, found {len(tally.names)}"
        )
    height, width = tally.first_shape or (0, 0)
    check.summary = ImageSummary(
        image_count=len(tally.names),
        width=width,
        height=height,
        distinct_shapes=len(tally.shapes),
        metadata_columns=columns,
        pixel_sizes_um=sorted(set(tally.scales)),
        projection=imaging.projection.value,
        planes_are=imaging.planes_are.value,
        stacked_images=tally.stacked,
    )
    if tally.stacked and imaging.planes_are is StackAxis.UNSTATED:
        check.warn(
            "stack_axis_unstated",
            f"{tally.stacked} of {len(tally.names)} files hold several planes, flattened by the "
            f"{imaging.projection.value} projection, and the manifest does not say whether the "
            "planes are depths or moments. A maximum over depths is a standard measurement; "
            "over moments it measures no moment. Set 'imaging.planes_are'.",
        )


def check_images(manifest: DatasetManifest, paths: Mapping[str, Path]) -> ImageCheck:
    """Keeps every image in memory."""
    check = ImageCheck()
    images = list(_walk_images(manifest, paths, check))
    if not check.errors:
        check.data = images
    return check


def validate_images(manifest: DatasetManifest, paths: Mapping[str, Path]) -> ImageCheck:
    """Checks without keeping anything, for registration."""
    check = ImageCheck()
    for _image in _walk_images(manifest, paths, check, bounded=False):
        pass
    return check


def _refuse(check: ImageCheck) -> InvalidInputError:
    return InvalidInputError(
        "The dataset failed validation", [issue.model_dump() for issue in check.errors]
    )


def stream_images(
    manifest: DatasetManifest, paths: Mapping[str, Path], notices: list[str] | None = None
) -> Iterator[SampleImage]:
    """One image at a time. Don't keep them.

    Whole-dataset errors and `notices` only arrive after the last image.
    """
    check = ImageCheck()
    for image in _walk_images(manifest, paths, check, bounded=False):
        if check.errors:
            raise _refuse(check)
        yield image
    if check.errors:
        raise _refuse(check)
    if notices is not None:
        notices.extend(issue.message for issue in check.issues if issue.severity == "warning")


def load_images(
    manifest: DatasetManifest, paths: Mapping[str, Path], notices: list[str] | None = None
) -> list[SampleImage]:
    """Everything in memory at once. Use stream_images if you don't need that. Warnings go into
    `notices`.
    """
    check = check_images(manifest, paths)
    if check.data is None:
        raise _refuse(check)
    if notices is not None:
        notices.extend(issue.message for issue in check.issues if issue.severity == "warning")
    return check.data


@dataclass(frozen=True)
class ReferenceField:
    """Flat field (the lamp) or dark field (detector with the light off). Never measured as a
    sample.
    """

    name: str
    role: str
    planes: tuple[NDArray[np.float64], ...]
    """One plane per channel, in channel order; a greyscale field has exactly one."""

    @property
    def shape(self) -> tuple[int, int]:
        height, width = self.planes[0].shape
        return int(height), int(width)


def _sidecar_scale(
    manifest: DatasetManifest, paths: Mapping[str, Path], check: ImageCheck
) -> ScaleRead | None:
    """The pixel size stated by a vendor file registered beside the gallery."""
    files = [file for file in manifest.files if file.role is FileRole.SCALE_SOURCE]
    if not files:
        return None
    name = files[0].name
    read = file_pixel_size(paths[name])
    for code, message in read.warnings:
        check.warn(code, f"{name}: {message}")
    if read.pixel_size_um is None:
        check.warn(
            "unreadable_scale",
            f"{name}: this file states no pixel size, so the images keep whatever scale they "
            "state themselves.",
        )
        return None
    return read


def _reference_field(
    manifest: DatasetManifest, paths: Mapping[str, Path], role: FileRole, check: ImageCheck
) -> ReferenceField | None:
    """Goes through the same reader as the samples."""
    files = [file for file in manifest.files if file.role is role]
    if not files:
        return None
    name = files[0].name
    read = _read_image(name, paths[name], manifest.imaging or Imaging(), check)
    if read is None:
        return None
    planes = read.channel_planes or (read.plane,)
    if any(not np.isfinite(plane).all() for plane in planes):
        check.error(
            "field_not_finite",
            f"{name}: the {role} holds values that are not numbers, so it cannot be divided by.",
        )
        return None
    return ReferenceField(name=name, role=str(role), planes=tuple(planes))


def load_reference_fields(
    manifest: DatasetManifest, paths: Mapping[str, Path], notices: list[str] | None = None
) -> tuple[ReferenceField | None, ReferenceField | None]:
    """Both stay in memory for the whole run."""
    check = ImageCheck()
    flat = _reference_field(manifest, paths, FileRole.FLAT_FIELD, check)
    dark = _reference_field(manifest, paths, FileRole.DARK_FIELD, check)
    if check.errors:
        raise _refuse(check)
    if notices is not None:
        notices.extend(issue.message for issue in check.issues if issue.severity == "warning")
    return flat, dark
