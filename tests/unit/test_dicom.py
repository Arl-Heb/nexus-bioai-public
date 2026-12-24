"""Reading DICOM files: the identifier check, the intensity window and the pixel spacing."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray
from pydicom import dcmread
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid

from nexus.datasets.dicom import read_dicom
from nexus.datasets.images import check_images
from nexus.datasets.manifest import DatasetManifest, FileRole
from nexus.datasets.synthetic_images import SyntheticImageConfig, generate_images

SIZE = 64


def discs(size: int = SIZE, value: int = 2000) -> NDArray[np.uint16]:
    rows, columns = np.mgrid[0:size, 0:size]
    plane = np.full((size, size), 200, dtype=np.uint16)
    for index in range(3):
        centre = (index + 1) * size // 4
        plane[(rows - centre) ** 2 + (columns - centre) ** 2 <= 25] = value
    return plane


def written(path: Path, *, pixels: NDArray[Any] | None = None, **elements: Any) -> bytes:
    """A minimal, de-identified CT file, with any element overridden or added."""
    array = discs() if pixels is None else pixels
    dataset = Dataset()
    dataset.file_meta = FileMetaDataset()
    dataset.file_meta.MediaStorageSOPClassUID = CTImageStorage
    dataset.file_meta.MediaStorageSOPInstanceUID = generate_uid()
    dataset.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    dataset.SOPClassUID = CTImageStorage
    dataset.SOPInstanceUID = dataset.file_meta.MediaStorageSOPInstanceUID
    dataset.Modality = "CT"
    dataset.Rows, dataset.Columns = array.shape[-2], array.shape[-1]
    if array.ndim == 3:
        dataset.NumberOfFrames = array.shape[0]
    dataset.SamplesPerPixel = 1
    dataset.PhotometricInterpretation = "MONOCHROME2"
    dataset.BitsAllocated = 16
    dataset.BitsStored = 16
    dataset.HighBit = 15
    dataset.PixelRepresentation = 0
    dataset.PixelSpacing = [0.5, 0.5]
    dataset.RescaleSlope = 1
    dataset.RescaleIntercept = 0
    dataset.WindowCenter = 1100
    dataset.WindowWidth = 2000
    dataset.BurnedInAnnotation = "NO"
    for keyword, value in elements.items():
        setattr(dataset, keyword, value)
    dataset.PixelData = np.ascontiguousarray(array).tobytes()
    target = path / "image.dcm"
    dataset.save_as(target, enforce_file_format=True)
    return target.read_bytes()


def test_a_de_identified_file_is_read_with_its_scale(tmp_path: Path) -> None:
    read = read_dicom(written(tmp_path), "image.dcm")
    assert [issue[0] for issue in read.errors] == []
    assert read.image is not None
    # PixelSpacing is in millimetres; 0.5 mm is 500 micrometres.
    assert read.image.pixel_size_um == pytest.approx(500.0)
    assert read.image.modality == "CT"
    assert read.image.planes == 1
    assert read.image.pixels.shape == (SIZE, SIZE)
    assert 0.0 <= read.image.pixels.min() <= read.image.pixels.max() <= 1.0
    # The window is 1100 +/- 1000, so a background of 200 is below it and a disc of 2000 inside.
    assert read.image.window == (100.0, 2100.0)
    assert read.image.pixels.min() == pytest.approx(0.05)
    assert read.image.pixels.max() == pytest.approx(0.95)


@pytest.mark.parametrize(
    ("keyword", "value"),
    [
        ("PatientName", "Doe^Jane"),
        ("PatientID", "1234567"),
        ("PatientBirthDate", "19700101"),
        ("InstitutionName", "A hospital"),
        ("AccessionNumber", "A-99"),
        ("OperatorsName", "Smith^Pat"),
    ],
)
def test_a_file_that_still_identifies_a_patient_is_refused(
    tmp_path: Path, keyword: str, value: str
) -> None:
    elements: dict[str, Any] = {keyword: value}
    read = read_dicom(written(tmp_path, **elements), "image.dcm")
    assert [issue[0] for issue in read.errors] == ["not_de_identified"]
    assert keyword in read.errors[0][1]
    assert read.image is None


def test_an_empty_identifying_element_is_not_a_refusal(tmp_path: Path) -> None:
    read = read_dicom(written(tmp_path, PatientName="", PatientID=""), "image.dcm")
    assert read.errors == []
    assert read.image is not None


def test_burned_in_text_is_refused_and_an_absent_statement_is_a_warning(tmp_path: Path) -> None:
    refused = read_dicom(written(tmp_path, BurnedInAnnotation="YES"), "image.dcm")
    assert [issue[0] for issue in refused.errors] == ["burned_in_annotation"]
    unstated = read_dicom(written(tmp_path, BurnedInAnnotation=""), "image.dcm")
    assert "annotation_not_stated" in {issue[0] for issue in unstated.warnings}
    assert unstated.image is not None


def test_dates_and_age_are_reported_but_not_refused(tmp_path: Path) -> None:
    read = read_dicom(written(tmp_path, StudyDate="20240102", PatientAge="041Y"), "image.dcm")
    assert read.errors == []
    narrowing = next(issue for issue in read.warnings if issue[0] == "narrowing_elements")
    assert "StudyDate" in narrowing[1]
    assert "PatientAge" in narrowing[1]


def test_monochrome1_is_inverted_so_bright_means_more(tmp_path: Path) -> None:
    normal = read_dicom(written(tmp_path), "image.dcm")
    inverted = read_dicom(written(tmp_path, PhotometricInterpretation="MONOCHROME1"), "image.dcm")
    assert normal.image is not None
    assert inverted.image is not None
    np.testing.assert_allclose(inverted.image.pixels, 1.0 - normal.image.pixels, atol=1e-9)


def test_the_rescale_slope_and_intercept_are_applied(tmp_path: Path) -> None:
    read = read_dicom(
        written(tmp_path, RescaleIntercept=-1024, WindowCenter=0, WindowWidth=2048),
        "image.dcm",
    )
    assert read.image is not None
    assert read.image.window == (-1024.0, 1024.0)
    # A stored 200 becomes -824 Hounsfield units, which sits a tenth up that window.
    assert read.image.pixels.min() == pytest.approx((200 - 1024 + 1024) / 2048)


def test_without_a_window_the_whole_stored_range_is_used(tmp_path: Path) -> None:
    dataset_bytes = written(tmp_path, WindowCenter=None, WindowWidth=None)
    read = read_dicom(dataset_bytes, "image.dcm")
    assert read.image is not None
    assert read.image.window == (0.0, 65535.0)
    assert "no_window" in {issue[0] for issue in read.warnings}


def test_non_square_pixels_are_averaged_and_said_to_be(tmp_path: Path) -> None:
    read = read_dicom(written(tmp_path, PixelSpacing=[0.4, 0.6]), "image.dcm")
    assert read.image is not None
    assert read.image.pixel_size_um == pytest.approx(500.0)
    assert "non_square_pixels" in {issue[0] for issue in read.warnings}


def test_a_colour_file_is_refused(tmp_path: Path) -> None:
    read = read_dicom(written(tmp_path, SamplesPerPixel=3), "image.dcm")
    assert "unsupported_shape" in {issue[0] for issue in read.errors}


def test_a_file_that_is_not_dicom_is_refused() -> None:
    read = read_dicom(b"not a dicom file at all", "image.dcm")
    assert [issue[0] for issue in read.errors] == ["unreadable_image"]
    assert read.image is None


def dataset_of(
    path: Path, names: list[str], **elements: Any
) -> tuple[DatasetManifest, dict[str, Path]]:
    """A registered imaging dataset made of DICOM files, with no metadata table."""
    paths = {}
    for name in names:
        content = written(path, **elements)
        target = path / name
        target.write_bytes(content)
        paths[name] = target
    document = generate_images(
        SyntheticImageConfig(images=2, size=64, objects=2, extra_objects=0, radius=5)
    ).manifest.model_dump(mode="json")
    document["files"] = [{"name": name, "role": FileRole.IMAGE.value} for name in names]
    document["metadata_columns"] = None
    document["study"]["sample_count"] = None
    if "imaging" in elements:
        document["imaging"] = elements["imaging"]
    return DatasetManifest.model_validate(document), paths


def test_a_dicom_dataset_takes_its_scale_from_the_files(tmp_path: Path) -> None:
    manifest, paths = dataset_of(tmp_path, ["a.dcm", "b.dcm"])
    result = check_images(manifest, paths)
    assert result.data is not None
    assert [image.scale_source for image in result.data] == [
        "DICOM pixel spacing",
        "DICOM pixel spacing",
    ]
    assert [image.pixel_size_um for image in result.data] == [500.0, 500.0]
    assert [image.modality for image in result.data] == ["CT", "CT"]
    assert result.summary is not None
    assert result.summary.pixel_sizes_um == [500.0]


def test_a_dicom_dataset_that_identifies_a_patient_is_refused(tmp_path: Path) -> None:
    manifest, paths = dataset_of(tmp_path, ["a.dcm", "b.dcm"], PatientName="Doe^Jane")
    result = check_images(manifest, paths)
    assert {issue.code for issue in result.errors} == {"not_de_identified"}
    assert result.data is None


def test_a_multi_frame_dicom_needs_a_projection_like_any_stack(tmp_path: Path) -> None:
    frames = np.stack([discs(value=2000), discs(value=1000)])
    names = ["a.dcm", "b.dcm"]
    paths = {}
    for name in names:
        target = tmp_path / name
        target.write_bytes(written(tmp_path, pixels=frames))
        paths[name] = target
    document = generate_images(
        SyntheticImageConfig(images=2, size=64, objects=2, extra_objects=0, radius=5)
    ).manifest.model_dump(mode="json")
    document["files"] = [{"name": name, "role": FileRole.IMAGE.value} for name in names]
    document["metadata_columns"] = None
    document["study"]["sample_count"] = None
    refused = check_images(DatasetManifest.model_validate(document), paths)
    assert {issue.code for issue in refused.errors} == {"unsupported_shape"}

    document["imaging"] = {"projection": "maximum"}
    projected = check_images(DatasetManifest.model_validate(document), paths)
    assert projected.data is not None
    assert [image.planes for image in projected.data] == [2, 2]
    # The brighter frame wins, so the discs are at the top of the window.
    assert projected.data[0].pixels.max() == pytest.approx(0.95)


def series_of(
    path: Path,
    positions: list[float],
    *,
    names: list[str] | None = None,
    uid: str | None = None,
    imaging: dict[str, Any] | None = None,
    **elements: Any,
) -> tuple[DatasetManifest, dict[str, Path]]:
    """A dataset of one series: one file per slice, with real slice geometry."""
    series = uid or generate_uid()
    chosen = names or [f"slice{index:02d}.dcm" for index in range(len(positions))]
    paths = {}
    for index, (name, offset) in enumerate(zip(chosen, positions, strict=True)):
        content = written(
            path,
            pixels=discs(value=1000 + 100 * index),
            SeriesInstanceUID=series,
            InstanceNumber=index + 1,
            ImagePositionPatient=[0.0, 0.0, offset],
            ImageOrientationPatient=[1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            SliceThickness=1.5,
            **elements,
        )
        target = path / name
        target.write_bytes(content)
        paths[name] = target
    document = generate_images(
        SyntheticImageConfig(images=2, size=64, objects=2, extra_objects=0, radius=5)
    ).manifest.model_dump(mode="json")
    document["files"] = [{"name": name, "role": FileRole.IMAGE.value} for name in chosen]
    document["metadata_columns"] = None
    document["study"]["sample_count"] = None
    document["imaging"] = {"dicom_series": True, **(imaging or {})}
    return DatasetManifest.model_validate(document), paths


def test_a_dicom_series_is_read_as_one_volume(tmp_path: Path) -> None:
    manifest, paths = series_of(
        tmp_path, [0.0, 1.5, 3.0, 4.5], imaging={"projection": "maximum", "planes_are": "depth"}
    )
    result = check_images(manifest, paths)
    assert [issue.code for issue in result.errors] == []
    assert result.data is not None
    # Four files, one image.
    assert len(result.data) == 1
    assert result.data[0].planes == 4
    assert result.data[0].name == "slice00.dcm"
    assert "dicom_series_grouped" in {issue.code for issue in result.issues}


def test_series_slices_are_ordered_by_where_they_sit_not_by_file_name(tmp_path: Path) -> None:
    # The brightest slice is written last but sits first, so a maximum tells us nothing;
    # take the first plane and see which slice it is.
    manifest, paths = series_of(
        tmp_path,
        [4.5, 3.0, 1.5, 0.0],
        names=["a.dcm", "b.dcm", "c.dcm", "d.dcm"],
        imaging={"projection": "plane", "plane_index": 0, "planes_are": "depth"},
    )
    result = check_images(manifest, paths)
    assert result.data is not None
    assert len(result.data) == 1
    # d.dcm sits at 0.0 and was written with value 1000 + 300.
    assert result.data[0].name == "d.dcm"
    assert result.data[0].pixels.max() == pytest.approx(0.6)  # (1300 - 100) / 2000


def test_two_series_in_one_directory_stay_two_images(tmp_path: Path) -> None:
    first, paths = series_of(
        tmp_path,
        [0.0, 1.5],
        names=["a1.dcm", "a2.dcm"],
        imaging={"projection": "maximum", "planes_are": "depth"},
    )
    second, more = series_of(
        tmp_path,
        [0.0, 1.5],
        names=["b1.dcm", "b2.dcm"],
        imaging={"projection": "maximum", "planes_are": "depth"},
    )
    document = first.model_dump(mode="json")
    document["files"] = document["files"] + second.model_dump(mode="json")["files"]
    result = check_images(DatasetManifest.model_validate(document), {**paths, **more})
    assert result.data is not None
    assert sorted(image.name for image in result.data) == ["a1.dcm", "b1.dcm"]
    assert [image.planes for image in result.data] == [2, 2]


def test_an_uneven_series_says_so(tmp_path: Path) -> None:
    manifest, paths = series_of(
        tmp_path, [0.0, 1.5, 3.0, 9.0], imaging={"projection": "mean", "planes_are": "depth"}
    )
    result = check_images(manifest, paths)
    assert "uneven_slice_spacing" in {issue.code for issue in result.issues}
    assert result.data is not None


def test_series_slices_of_different_sizes_are_refused(tmp_path: Path) -> None:
    manifest, paths = series_of(
        tmp_path, [0.0, 1.5], imaging={"projection": "maximum", "planes_are": "depth"}
    )
    target = tmp_path / "slice01.dcm"
    # Rewrite the second slice of the same series with a different shape.
    first = read_dicom(paths["slice00.dcm"].read_bytes(), "slice00.dcm")
    assert first.image is not None
    odd = written(
        tmp_path,
        pixels=discs(size=32),
        SeriesInstanceUID=first.image.series_uid,
        InstanceNumber=2,
        ImagePositionPatient=[0.0, 0.0, 1.5],
        ImageOrientationPatient=[1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
    )
    target.write_bytes(odd)
    result = check_images(manifest, paths)
    assert "unsupported_shape" in {issue.code for issue in result.errors}


def test_without_the_flag_each_slice_is_still_its_own_image(tmp_path: Path) -> None:
    manifest, paths = series_of(tmp_path, [0.0, 1.5, 3.0], imaging={})
    document = manifest.model_dump(mode="json")
    document["imaging"] = {}
    result = check_images(DatasetManifest.model_validate(document), paths)
    assert result.data is not None
    assert len(result.data) == 3
    assert [image.planes for image in result.data] == [1, 1, 1]


def test_a_series_without_positions_falls_back_to_instance_numbers(tmp_path: Path) -> None:
    manifest, paths = series_of(
        tmp_path,
        [0.0, 1.5, 3.0],
        names=["z.dcm", "y.dcm", "x.dcm"],
        imaging={"projection": "plane", "plane_index": 0, "planes_are": "depth"},
    )
    # Strip the positions, keeping the instance numbers, which run z, y, x.
    for target in paths.values():
        dataset = dcmread(target)
        del dataset.ImagePositionPatient
        dataset.save_as(target, enforce_file_format=True)
    result = check_images(manifest, paths)
    assert result.data is not None
    assert len(result.data) == 1
    assert result.data[0].name == "z.dcm"
    notice = next(issue for issue in result.issues if issue.code == "dicom_series_read")
    assert "ordered by instance number" in notice.message
    # With no positions the spacing can only come from the stated thickness.
    assert "1.5 mm apart" in notice.message


def test_a_series_with_neither_is_ordered_by_name_and_says_so(tmp_path: Path) -> None:
    manifest, paths = series_of(
        tmp_path,
        [0.0, 1.5, 3.0],
        names=["z.dcm", "y.dcm", "x.dcm"],
        imaging={"projection": "plane", "plane_index": 0, "planes_are": "depth"},
    )
    for target in paths.values():
        dataset = dcmread(target)
        del dataset.ImagePositionPatient
        del dataset.InstanceNumber
        dataset.save_as(target, enforce_file_format=True)
    result = check_images(manifest, paths)
    assert result.data is not None
    assert result.data[0].name == "x.dcm"
    assert "series_order_by_name" in {issue.code for issue in result.issues}


def test_a_dicom_with_writing_in_its_pixels_is_refused_whatever_its_header_says(
    tmp_path: Path,
) -> None:
    """BurnedInAnnotation is written by the exporter. The pixels are not."""
    from PIL import Image, ImageDraw, ImageFont

    for path in (
        "/usr/share/fonts/truetype/crosextra/Carlito-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if Path(path).exists():
            font = ImageFont.truetype(path, 20)
            break
    else:
        pytest.skip("no TrueType font on this machine to draw an overlay with")

    plane = np.full((SIZE * 4, SIZE * 4), 200, dtype=np.uint16)
    plane[40:200, 40:200] = 2000
    picture = Image.fromarray((plane // 256).astype(np.uint8))
    ImageDraw.Draw(picture).text((8, 8), "DOE^JANE 1954-03-02", fill=255, font=font)
    drawn = np.asarray(picture).astype(np.uint16) * 256

    manifest, paths = dataset_of(tmp_path, ["a.dcm"], pixels=drawn, BurnedInAnnotation="NO")
    result = check_images(manifest, paths)
    assert "burned_in_text" in {issue.code for issue in result.errors}
    assert result.data is None
    message = next(issue.message for issue in result.errors if issue.code == "burned_in_text")
    assert message.count("top") == 1  # the line is found where it was drawn

    # The same image without the overlay passes.
    clean, paths = dataset_of(tmp_path, ["b.dcm"], pixels=plane, BurnedInAnnotation="NO")
    assert check_images(clean, paths).data is not None


def test_an_identifier_is_found_whatever_type_it_is_stored_as(tmp_path: Path) -> None:
    """A name can arrive as bytes or as several values, and either would slip past a check that
    only looked at text."""
    as_bytes = read_dicom(written(tmp_path, PatientID=b"1234567"), "image.dcm")
    assert [issue[0] for issue in as_bytes.errors] == ["not_de_identified"]
    several = read_dicom(written(tmp_path, OperatorsName=["Smith^Pat", "Jones^Sam"]), "image.dcm")
    assert [issue[0] for issue in several.errors] == ["not_de_identified"]
    # Emptied, it is not a refusal: an element can be present and carry nothing.
    emptied = read_dicom(written(tmp_path, PatientID=b"   "), "image.dcm")
    assert emptied.errors == []


def test_a_negative_rescale_slope_is_read_rather_than_refused(tmp_path: Path) -> None:
    """It turns the stored range back to front. The file is unusual but not wrong."""
    read = read_dicom(
        written(tmp_path, RescaleSlope=-1, WindowCenter=None, WindowWidth=None), "image.dcm"
    )
    assert [issue[0] for issue in read.errors] == []
    assert read.image is not None
    assert read.image.window == (-65535.0, 0.0)
    # Still monotone in the stored value: the discs are brighter than the background.
    assert read.image.pixels.max() > read.image.pixels.min()


def test_a_rescale_slope_of_zero_is_refused_rather_than_read_as_one(tmp_path: Path) -> None:
    """It maps every value to the intercept. Reading it as 1 would be a guess."""
    read = read_dicom(written(tmp_path, RescaleSlope=0), "image.dcm")
    assert [issue[0] for issue in read.errors] == ["unreadable_image"]
    assert "rescale slope of 0" in read.errors[0][1]
    assert read.image is None
