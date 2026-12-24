"""Read DICOM, and refuse anything that still identifies a patient.

Any identifying element with a value counts, since we can't tell a placeholder from a name. Passing
doesn't mean a file is safe to publish. Intensities use a fixed window, not the image's own range,
so images stay comparable.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from io import BytesIO

import numpy as np
import pydicom
from numpy.typing import NDArray
from pydicom.dataset import Dataset
from pydicom.pixels.processing import apply_modality_lut

# Elements that name a person, a place or a visit. A file carrying any of them is refused.
IDENTIFYING = (
    "PatientName",
    "PatientID",
    "IssuerOfPatientID",
    "OtherPatientIDs",
    "OtherPatientNames",
    "PatientBirthDate",
    "PatientBirthName",
    "PatientMotherBirthName",
    "PatientAddress",
    "PatientTelephoneNumbers",
    "ReferringPhysicianName",
    "PerformingPhysicianName",
    "NameOfPhysiciansReadingStudy",
    "OperatorsName",
    "InstitutionName",
    "InstitutionAddress",
    "InstitutionalDepartmentName",
    "AccessionNumber",
    "StudyID",
    "DeviceSerialNumber",
)
# Elements that narrow a person down without naming them. They are reported, not refused.
QUASI_IDENTIFYING = (
    "PatientAge",
    "PatientSex",
    "PatientWeight",
    "StudyDate",
    "SeriesDate",
    "AcquisitionDate",
    "ContentDate",
    "StudyTime",
    "AcquisitionTime",
)


@dataclass(frozen=True)
class DicomImage:
    pixels: NDArray[np.float64]
    planes: int
    bit_depth: int
    modality: str
    pixel_size_um: float | None
    window: tuple[float, float]
    """The intensity range mapped onto 0 to 1, after the modality rescaling."""
    series_uid: str = ""
    """Which series the file belongs to. A machine identifier, not a person's."""
    instance_number: int | None = None
    position: tuple[float, float, float] | None = None
    """Where the slice sits in the scanner's frame, in millimetres."""
    orientation: tuple[float, ...] | None = None
    """The two direction cosines of the slice plane, which give its normal."""
    slice_thickness: float | None = None


@dataclass
class DicomRead:
    image: DicomImage | None = None
    errors: list[tuple[str, str]] = field(default_factory=list)
    warnings: list[tuple[str, str]] = field(default_factory=list)

    def error(self, code: str, message: str) -> None:
        self.errors.append((code, message))

    def warn(self, code: str, message: str) -> None:
        self.warnings.append((code, message))


def _present(dataset: Dataset, keyword: str) -> bool:
    """There, and not empty."""
    if keyword not in dataset:
        return False
    value = dataset[keyword].value
    if value is None:
        return False
    if isinstance(value, bytes):
        return bool(value.strip())
    if isinstance(value, list | tuple):
        return any(str(item).strip() for item in value)
    # Everything else is compared as text, which covers the standard's own value types: an
    # emptied PersonName prints as nothing, while a number prints as itself.
    return bool(str(value).strip())


def _check_identifiers(dataset: Dataset, read: DicomRead) -> None:
    carried = [keyword for keyword in IDENTIFYING if _present(dataset, keyword)]
    if carried:
        read.error(
            "not_de_identified",
            "The file still carries " + ", ".join(carried) + ". Remove the identifying elements "
            "before registering it; NEXUS does not de-identify data itself.",
        )
    narrowing = [keyword for keyword in QUASI_IDENTIFYING if _present(dataset, keyword)]
    if narrowing:
        read.warn(
            "narrowing_elements",
            "The file carries " + ", ".join(narrowing) + ", which narrow a person down without "
            "naming them. They are kept as they are.",
        )
    annotation = str(dataset.get("BurnedInAnnotation", "")).strip().upper()
    if annotation == "YES":
        read.error(
            "burned_in_annotation",
            "BurnedInAnnotation says the pixels themselves carry text, which can hold a name or a "
            "date. Remove the annotation or crop it out first.",
        )
    elif not annotation:
        read.warn(
            "annotation_not_stated",
            "BurnedInAnnotation is absent, so whether text is drawn into the pixels is unknown. "
            "Nothing here reads the pixels for text.",
        )


def _window(
    dataset: Dataset, slope: float, intercept: float, read: DicomRead
) -> tuple[float, float]:
    """The stated window, or the stored range."""
    centre, width = dataset.get("WindowCenter", None), dataset.get("WindowWidth", None)
    if centre is not None and width is not None:
        first = float(centre[0] if isinstance(centre, list | tuple) else centre)
        span = float(width[0] if isinstance(width, list | tuple) else width)
        if span > 0:
            return first - span / 2, first + span / 2
    stored = int(dataset.get("BitsStored", dataset.get("BitsAllocated", 16)))
    signed = int(dataset.get("PixelRepresentation", 0)) == 1
    low, high = (-(2 ** (stored - 1)), 2 ** (stored - 1) - 1) if signed else (0, 2**stored - 1)
    read.warn(
        "no_window",
        "The file states no window, so intensities are mapped over the whole stored range. "
        "Contrast in the report will look flat where the image uses a small part of it.",
    )
    # A negative slope turns the stored range back to front, so the two are ordered here; the
    # mapping stays monotone in the value, which is what the measurement needs.
    mapped = (low * slope + intercept, high * slope + intercept)
    return min(mapped), max(mapped)


def read_dicom(content: bytes, name: str) -> DicomRead:
    """Refuses files that identify a patient or can't be measured."""
    read = DicomRead()
    try:
        dataset = pydicom.dcmread(BytesIO(content), force=False)
    except Exception as error:  # noqa: BLE001 - pydicom raises whatever its parser raises
        read.error("unreadable_image", f"{name}: {type(error).__name__}: {error}")
        return read
    _check_identifiers(dataset, read)
    if int(dataset.get("SamplesPerPixel", 1)) != 1:
        read.error(
            "unsupported_shape",
            f"{name}: {dataset.get('SamplesPerPixel')} samples per pixel. Colour DICOM images are "
            "not read; register the greyscale reconstruction.",
        )
    try:
        stored = np.asarray(dataset.pixel_array)
    except Exception as error:  # noqa: BLE001 - decoding depends on the transfer syntax
        read.error(
            "unreadable_image",
            f"{name}: the pixel data could not be decoded ({type(error).__name__}). Its transfer "
            "syntax may need a codec that is not installed.",
        )
        return read
    if read.errors:
        return read
    values = np.asarray(apply_modality_lut(stored, dataset), dtype=float)
    stated_slope = dataset.get("RescaleSlope", None)
    slope = float(stated_slope) if stated_slope not in (None, "") else 1.0
    if slope == 0.0:
        # An absent slope is 1; a slope of 0 is a statement, and it maps every value to the
        # intercept. Reading it as 1 instead would be a guess about what the writer meant.
        read.error("unreadable_image", f"{name}: the file states a rescale slope of 0")
        return read
    intercept = float(dataset.get("RescaleIntercept", 0) or 0)
    low, high = _window(dataset, slope, intercept, read)
    if high <= low:
        read.error("unreadable_image", f"{name}: the intensity window has no width")
        return read
    scaled = np.clip((values - low) / (high - low), 0.0, 1.0)
    if str(dataset.get("PhotometricInterpretation", "")).strip().upper() == "MONOCHROME1":
        # MONOCHROME1 stores low values as white, which would invert every measurement.
        scaled = 1.0 - scaled
    spacing = dataset.get("PixelSpacing", None)
    pixel_size = None
    if spacing is not None and len(spacing) == 2:
        rows, columns = float(spacing[0]), float(spacing[1])
        if rows > 0 and columns > 0:
            if abs(rows - columns) > 1e-9:
                read.warn(
                    "non_square_pixels",
                    f"{name}: pixels are {rows} by {columns} mm, so an area in square "
                    "micrometres uses their mean and a length along one axis is not exact.",
                )
            pixel_size = (rows + columns) / 2 * 1000.0
    frames = int(dataset.get("NumberOfFrames", 1) or 1)
    position = dataset.get("ImagePositionPatient", None)
    orientation = dataset.get("ImageOrientationPatient", None)
    thickness = dataset.get("SliceThickness", None)
    read.image = DicomImage(
        pixels=scaled,
        planes=frames,
        bit_depth=int(dataset.get("BitsStored", dataset.get("BitsAllocated", 16))),
        modality=str(dataset.get("Modality", "")).strip(),
        pixel_size_um=pixel_size,
        window=(low, high),
        series_uid=str(dataset.get("SeriesInstanceUID", "") or ""),
        instance_number=int(dataset.InstanceNumber)
        if _present(dataset, "InstanceNumber")
        else None,
        position=(float(position[0]), float(position[1]), float(position[2]))
        if position is not None and len(position) == 3
        else None,
        orientation=tuple(float(value) for value in orientation)
        if orientation is not None and len(orientation) == 6
        else None,
        slice_thickness=float(thickness) if thickness else None,
    )
    return read


@dataclass(frozen=True)
class DicomSeries:
    names: tuple[str, ...]
    """The files in the order they are stacked, which is along the slice normal."""
    planes: NDArray[np.float64]
    bit_depth: int
    modality: str
    pixel_size_um: float | None
    slice_spacing_um: float | None
    ordered_by: str
    """'position', 'instance number' or 'file name', whichever the files supported."""


def stack_series(files: Sequence[tuple[str, DicomImage]], read: DicomRead) -> DicomSeries | None:
    """Order a series into a volume, by slice position if known.

    Falls back to instance numbers, then file names (which put 10 before 9). `ordered_by` says which
    was used.
    """
    if not files:
        return None
    first = files[0][1]
    shapes = {image.pixels.shape for _, image in files}
    if len(shapes) > 1:
        read.error(
            "unsupported_shape",
            f"The slices of one series differ in size: {sorted(str(shape) for shape in shapes)}. "
            "A volume needs them alike.",
        )
        return None
    if any(image.pixels.ndim != 2 for _, image in files):
        read.error(
            "unsupported_shape",
            "A multi-frame file cannot also be a slice of a series; register it on its own.",
        )
        return None
    if len({image.window for _, image in files}) > 1:
        read.warn(
            "mixed_windows",
            "The slices state different intensity windows, so their brightness is not "
            "directly comparable within the volume.",
        )

    along: list[float] | None = None
    ordered_by = "file name"
    if all(image.position is not None and image.orientation is not None for _, image in files):
        axes = np.asarray(first.orientation, dtype=float).reshape(2, 3)
        normal = np.cross(axes[0], axes[1])
        if float(np.linalg.norm(normal)) > 0:
            normal = normal / float(np.linalg.norm(normal))
            along = [
                float(np.dot(np.asarray(image.position, dtype=float), normal)) for _, image in files
            ]
            ordered_by = "position"
    if along is None and all(image.instance_number is not None for _, image in files):
        along = [float(image.instance_number or 0) for _, image in files]
        ordered_by = "instance number"
    if along is None:
        order = sorted(range(len(files)), key=lambda index: files[index][0])
        read.warn(
            "series_order_by_name",
            "The slices state neither a position nor an instance number, so they were stacked "
            "in the order of their file names, which may not be the order of the body.",
        )
    else:
        order = sorted(range(len(files)), key=lambda index: along[index])
        if len(set(along)) != len(along):
            read.warn(
                "repeated_slice_positions",
                "Two slices of this series sit at the same place. The series may hold more than "
                "one acquisition, which this stacks as though it were one volume.",
            )

    spacing: float | None = None
    if ordered_by == "position" and along is not None and len(order) > 1:
        gaps = np.diff([along[index] for index in order])
        if len(gaps) and float(np.min(np.abs(gaps))) > 0:
            spread = float(np.max(np.abs(gaps)) - np.min(np.abs(gaps)))
            if spread > 0.01 * float(np.mean(np.abs(gaps))):
                read.warn(
                    "uneven_slice_spacing",
                    f"The slices are between {np.min(np.abs(gaps)):g} and "
                    f"{np.max(np.abs(gaps)):g} mm apart. The mean is reported as the spacing, "
                    "which a measurement along the stack should not lean on.",
                )
            spacing = float(np.mean(np.abs(gaps))) * 1000.0
    if spacing is None and first.slice_thickness:
        spacing = float(first.slice_thickness) * 1000.0
    return DicomSeries(
        names=tuple(files[index][0] for index in order),
        planes=np.stack([files[index][1].pixels for index in order]),
        bit_depth=first.bit_depth,
        modality=first.modality,
        pixel_size_um=first.pixel_size_um,
        slice_spacing_um=spacing,
        ordered_by=ordered_by,
    )
