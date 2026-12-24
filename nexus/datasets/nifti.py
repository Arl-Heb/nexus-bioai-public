"""Read NIfTI volumes.

The scale is only used if the header gives a unit. Integers are scaled by their type's range, not
the volume's own, so volumes stay comparable. 4D files need the manifest to name a moment. The
description field can hold a subject id, so it's never read.
"""

from dataclasses import dataclass, field
from pathlib import Path

import nibabel as nib
import numpy as np
from numpy.typing import NDArray

# NIfTI's spatial unit codes, as the standard defines them, in micrometres each.
_UNITS_IN_UM = {"meter": 1e6, "mm": 1000.0, "micron": 1.0}
# Voxels this far apart in the two measured directions are treated as square, within a part.
_SQUARE_TOLERANCE = 0.01
_MAX_VOXELS = 256_000_000
# NIfTI's time unit codes, in seconds each.
_SECONDS = {"sec": 1.0, "msec": 1e-3, "usec": 1e-6}


@dataclass(frozen=True)
class Volume:
    planes: NDArray[np.float64]
    """Plane by row by column, scaled to 0 to 1 where the file holds integers."""
    bit_depth: int
    pixel_size_um: float | None
    slice_spacing_um: float | None
    unit: str
    moments: int = 1
    """How many moments the file holds. More than one means the rest were not measured."""
    moment: int = 0
    """Which of them these planes came from."""
    seconds_per_moment: float | None = None


@dataclass
class VolumeRead:
    volume: Volume | None = None
    errors: list[tuple[str, str]] = field(default_factory=list)
    warnings: list[tuple[str, str]] = field(default_factory=list)

    def error(self, code: str, message: str) -> None:
        self.errors.append((code, message))

    def warn(self, code: str, message: str) -> None:
        self.warnings.append((code, message))


def read_nifti(path: Path, name: str, moment: int | None = None) -> VolumeRead:
    """`moment` picks one volume out of a 4D file."""
    read = VolumeRead()
    try:
        image = nib.load(path)
    except Exception as error:  # noqa: BLE001 - nibabel raises whatever its parser raises
        read.error("unreadable_image", f"{name}: {type(error).__name__}: {error}")
        return read
    if not isinstance(image, nib.Nifti1Image | nib.Nifti2Image):
        read.error(
            "unsupported_format",
            f"{name}: the file is a {type(image).__name__}, not a NIfTI volume",
        )
        return read
    shape = tuple(int(size) for size in image.shape)
    moments = shape[3] if len(shape) == 4 else 1
    if len(shape) == 4 and shape[3] == 1:
        shape = shape[:3]
    if len(shape) == 4 and moment is None:
        read.error(
            "unsupported_shape",
            f"{name}: a volume of shape {tuple(int(size) for size in image.shape)}, so its "
            f"{moments} moments and {shape[2]} depths are two axes at once, and a manifest says "
            "what the planes of a stack are only once. Name the moment to measure with the "
            "dataset's 'imaging.time_index', or split the file into one per volume.",
        )
        return read
    if len(shape) == 4 and moment is not None and not 0 <= moment < moments:
        read.error(
            "unsupported_shape",
            f"{name}: moment {moment} was asked for and the file holds {moments}, numbered 0 "
            f"to {moments - 1}.",
        )
        return read
    if len(shape) == 4:
        shape = shape[:3]
    if len(shape) not in (2, 3):
        read.error(
            "unsupported_shape",
            f"{name}: a volume of shape {tuple(int(size) for size in image.shape)}, which is "
            "neither a plane, a stack of planes nor a series of stacks.",
        )
        return read
    if int(np.prod(shape)) > _MAX_VOXELS:
        read.error("too_many_pixels", f"{name}: more than {_MAX_VOXELS} voxels")
        return read

    header = image.header
    stored = header.get_data_dtype()
    # The array is read as it is stored, so that an integer file keeps the range of its type.
    # nibabel's get_fdata would apply the scaling slope and return floats whatever the file is.
    values = np.asanyarray(
        image.dataobj, dtype=stored if np.issubdtype(stored, np.integer) else float
    )
    if values.ndim == 4:
        values = values[:, :, :, moment or 0]
    if values.ndim == 2:
        values = values[:, :, None]
    # NIfTI's first two axes are the in-plane ones, and the third indexes the planes.
    planes = np.moveaxis(np.asarray(values), 2, 0)
    scaled = np.asarray(planes, dtype=float)
    if np.issubdtype(stored, np.integer):
        info = np.iinfo(stored)
        if info.min < 0:
            # A signed file is shifted onto its own type's range rather than onto the data's,
            # which keeps two files of the same type comparable.
            scaled = (scaled - info.min) / (float(info.max) - float(info.min))
        else:
            scaled = scaled / float(info.max)

    all_zooms = [float(value) for value in header.get_zooms()]
    zooms = all_zooms[:3]
    unit = str(header.get_xyzt_units()[0])
    # How far apart the moments are, where the header states a unit for its fourth axis.
    per_second = _SECONDS.get(str(header.get_xyzt_units()[1]))
    seconds = (
        all_zooms[3] * per_second
        if len(all_zooms) >= 4 and all_zooms[3] > 0 and per_second is not None
        else None
    )
    pixel_size_um: float | None = None
    spacing_um: float | None = None
    factor = _UNITS_IN_UM.get(unit)
    if factor is None:
        read.warn(
            "scale_not_stated",
            f"{name}: the header states no spatial unit, so the voxel sizes {zooms} are numbers "
            "without a scale and are not used. Millimetres are the usual intention; state them "
            "in the file or give the pixel size in the dataset's metadata.",
        )
    elif len(zooms) >= 2 and min(zooms[0], zooms[1]) > 0:
        width, height = zooms[0], zooms[1]
        if abs(width - height) / max(width, height) > _SQUARE_TOLERANCE:
            read.warn(
                "non_square_pixels",
                f"{name}: voxels are {width:g} by {height:g} {unit} in the measured plane, so "
                "their mean is used as the pixel size and a length measured along one axis is "
                "not the length it reports.",
            )
        pixel_size_um = (width + height) / 2 * factor
        if len(zooms) >= 3 and zooms[2] > 0:
            spacing_um = zooms[2] * factor
    read.volume = Volume(
        planes=scaled,
        bit_depth=int(np.iinfo(stored).bits) if np.issubdtype(stored, np.integer) else 32,
        pixel_size_um=pixel_size_um,
        slice_spacing_um=spacing_um,
        unit=unit,
        moments=moments,
        moment=moment or 0,
        seconds_per_moment=seconds,
    )
    return read
