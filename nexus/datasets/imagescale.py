"""Pixel size from a TIFF: OME-XML first, then ImageJ, then the resolution tags.

PNG's pHYs is ignored. It's a print resolution, and the usual 72 dpi would give a silly pixel size.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import tifffile
from defusedxml import ElementTree

_MICROMETRES_PER_INCH = 25_400.0
_MICROMETRES_PER_CENTIMETRE = 10_000.0
# ResolutionUnit, from the TIFF specification. 1 means the resolution is a ratio between
# the two axes and says nothing about any physical length.
_UNIT_NONE, _UNIT_INCH, _UNIT_CENTIMETRE = 1, 2, 3
# Resolutions that writers put in a file that has no scale at all.
_PRINTING_DEFAULTS = (72.0, 96.0, 150.0, 300.0)
# Units OME uses for a physical size, in micrometres. OME also allows inches and more,
# which no microscope writes; an unknown unit is treated as unstated.
_OME_UNITS = {
    "nm": 0.001,
    "nanometer": 0.001,
    "µm": 1.0,
    "um": 1.0,
    "micron": 1.0,
    "micrometer": 1.0,
    "mm": 1000.0,
    "millimeter": 1000.0,
    "m": 1_000_000.0,
    "meter": 1_000_000.0,
}
# The unit ImageJ writes beside its own resolution.
_IMAGEJ_UNITS = {
    "nm": 0.001,
    "micron": 1.0,
    "um": 1.0,
    "µm": 1.0,
    "mm": 1000.0,
    "cm": 10_000.0,
    "m": 1_000_000.0,
    "inch": _MICROMETRES_PER_INCH,
}


@dataclass
class ScaleRead:
    pixel_size_um: float | None = None
    source: str = ""
    """Which record it came from: 'OME-XML', 'ImageJ' or 'TIFF resolution tag'."""
    warnings: list[tuple[str, str]] = field(default_factory=list)


def _ratio(value: object) -> float | None:
    """tifffile gives a pair or a float."""
    if isinstance(value, tuple) and len(value) == 2:
        numerator, denominator = float(value[0]), float(value[1])
        return numerator / denominator if denominator else None
    if isinstance(value, (int, float)):
        return float(value)
    return None


def _from_ome(xml: str, warn: Callable[[str, str], None]) -> float | None:
    """PhysicalSizeX and its unit."""
    try:
        root = ElementTree.fromstring(xml)
    except ElementTree.ParseError:
        warn("unreadable_scale", "the OME-XML could not be parsed, so its scale was not read")
        return None
    for element in root.iter():
        if not element.tag.endswith("Pixels"):
            continue
        width = element.get("PhysicalSizeX")
        if width is None:
            return None
        unit = element.get("PhysicalSizeXUnit", "µm")
        factor = _OME_UNITS.get(unit.strip())
        if factor is None:
            warn("unreadable_scale", f"the OME-XML states its scale in {unit!r}, which is not read")
            return None
        try:
            size = float(width) * factor
        except ValueError:
            warn("unreadable_scale", f"the OME-XML states a scale of {width!r}, which is no number")
            return None
        height = element.get("PhysicalSizeY")
        if height is not None and float(height) != float(width):
            warn(
                "non_square_pixels",
                f"the OME-XML states {width} by {height} {unit} per pixel. The width is used, so "
                "a length measured along the other axis is wrong by that ratio.",
            )
        return size
    return None


def _from_tags(page: tifffile.TiffPage, warn: Callable[[str, str], None]) -> ScaleRead | None:
    """Only meaningful when the unit says so."""
    tags = page.tags
    resolution = _ratio(tags.valueof("XResolution"))
    unit = tags.valueof("ResolutionUnit")
    if resolution is None or not resolution:
        return None
    if unit is None or int(unit) == _UNIT_NONE:
        warn(
            "unreadable_scale",
            "the resolution tag states no unit, so it is a ratio between the two axes rather "
            "than a length, and no scale was read from it.",
        )
        return None
    per_unit = _MICROMETRES_PER_INCH if int(unit) == _UNIT_INCH else _MICROMETRES_PER_CENTIMETRE
    if int(unit) == _UNIT_INCH and resolution in _PRINTING_DEFAULTS:
        warn(
            "unreadable_scale",
            f"the resolution tag states {resolution:g} per inch, which is what a writer puts in "
            "a file that has no scale, so it was not read as one.",
        )
        return None
    vertical = _ratio(tags.valueof("YResolution"))
    if vertical is not None and vertical and vertical != resolution:
        warn(
            "non_square_pixels",
            f"the resolution tags state {resolution:g} by {vertical:g} per unit. The width is "
            "used, so a length measured along the other axis is wrong by that ratio.",
        )
    return ScaleRead(per_unit / resolution, "TIFF resolution tag")


def file_pixel_size(path: Path) -> ScaleRead:
    read = ScaleRead()

    def warn(code: str, message: str) -> None:
        read.warnings.append((code, message))

    try:
        with tifffile.TiffFile(path) as handle:
            page = handle.pages[0]
            if not isinstance(page, tifffile.TiffPage):
                # A frame of a stack carries no tags of its own; the first page always does.
                return read
            if handle.is_ome and handle.ome_metadata:
                # An OME file has stated its scale, or has chosen not to. Its resolution
                # tags are whatever the writer put there, so they are not a fallback.
                size = _from_ome(handle.ome_metadata, warn)
                if size is not None:
                    read.pixel_size_um, read.source = size, "OME-XML"
                return read
            if handle.is_imagej and handle.imagej_metadata:
                unit = str(handle.imagej_metadata.get("unit", "")).strip()
                resolution = _ratio(page.tags.valueof("XResolution"))
                factor = _IMAGEJ_UNITS.get(unit)
                if factor is not None and resolution:
                    read.pixel_size_um = factor / resolution
                    read.source = "ImageJ"
                    return read
                if unit and factor is None:
                    warn(
                        "unreadable_scale", f"ImageJ states its unit as {unit!r}, which is not read"
                    )
            tagged = _from_tags(page, warn)
            if tagged is not None:
                read.pixel_size_um, read.source = tagged.pixel_size_um, tagged.source
                read.warnings.extend(tagged.warnings)
    except (tifffile.TiffFileError, ValueError, OSError, IndexError) as error:
        warn("unreadable_scale", f"the file's own scale could not be read: {type(error).__name__}")
    return read
