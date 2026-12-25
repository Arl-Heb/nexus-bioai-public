"""Image dataset validation: what is accepted, refused and only warned about."""

from pathlib import Path
from typing import Any

import imageio.v3 as iio
import numpy as np
import pytest
import tifffile
from numpy.typing import NDArray
from pydantic import ValidationError

from nexus.core.errors import InvalidInputError
from nexus.datasets.images import (
    ImageCheck,
    check_images,
    load_images,
    load_reference_fields,
    stream_images,
    validate_images,
)
from nexus.datasets.manifest import DatasetManifest, FileRole, ManifestFile
from nexus.datasets.synthetic_images import (
    METADATA_NAME,
    SyntheticImageConfig,
    generate_images,
)

SIZE = 64


Picture = NDArray[Any]


def write(path: Path, array: Picture) -> Path:
    iio.imwrite(path, array)
    return path


def manifest_document(
    names: list[str],
    *,
    metadata: bool,
    sample_count: int | None = None,
    imaging: dict[str, Any] | None = None,
) -> dict[str, Any]:
    document = generate_images(
        SyntheticImageConfig(images=2, size=64, objects=2, extra_objects=0, radius=5)
    ).manifest.model_dump(mode="json")
    document["study"]["sample_count"] = sample_count
    if imaging is not None:
        document["imaging"] = imaging
    document["files"] = [{"name": name, "role": FileRole.IMAGE.value} for name in names]
    if metadata:
        document["files"].append({"name": METADATA_NAME, "role": FileRole.SAMPLE_METADATA.value})
    else:
        document["metadata_columns"] = None
    return document


def check(
    tmp_path: Path,
    images: dict[str, Picture],
    table: str | None = None,
    sample_count: int | None = None,
    imaging: dict[str, Any] | None = None,
) -> ImageCheck:
    paths = {name: write(tmp_path / name, array) for name, array in images.items()}
    if table is not None:
        paths[METADATA_NAME] = tmp_path / METADATA_NAME
        paths[METADATA_NAME].write_text(table, encoding="utf-8")
    document = manifest_document(
        list(images), metadata=table is not None, sample_count=sample_count, imaging=imaging
    )
    return check_images(DatasetManifest.model_validate(document), paths)


def discs(count: int = 3, size: int = SIZE) -> Picture:
    rows, columns = np.mgrid[0:size, 0:size]
    plane = np.full((size, size), 0.1)
    for index in range(count):
        centre = (index + 1) * size // (count + 1)
        plane[(rows - centre) ** 2 + (columns - centre) ** 2 <= 25] = 0.8
    return np.asarray(plane * 65535, dtype=np.uint16)


def test_images_are_read_as_intensities_between_zero_and_one(tmp_path: Path) -> None:
    result = check(tmp_path, {"a.png": discs(), "b.png": discs(2)})
    assert result.data is not None
    first = result.data[0]
    assert first.shape == (SIZE, SIZE)
    assert first.bit_depth == 16
    assert first.pixels.min() >= 0.0
    assert first.pixels.max() <= 1.0
    assert result.summary is not None
    assert (result.summary.image_count, result.summary.distinct_shapes) == (2, 1)


def test_colour_channels_are_averaged(tmp_path: Path) -> None:
    colour = np.zeros((SIZE, SIZE, 3), dtype=np.uint8)
    colour[:, :, 0] = 255
    colour[:32, :, 1] = 255
    result = check(tmp_path, {"a.png": colour})
    assert result.data is not None
    plane = result.data[0].pixels
    # Red alone is a third of the maximum; red and green together are two thirds.
    assert plane[40, 0] == pytest.approx(1 / 3, abs=0.01)
    assert plane[0, 0] == pytest.approx(2 / 3, abs=0.01)
    assert result.data[0].channels == 3


def test_metadata_is_matched_to_images_by_file_name(tmp_path: Path) -> None:
    table = "image,condition\na.png,case\nb.png,control\n"
    result = check(tmp_path, {"a.png": discs(), "b.png": discs()}, table)
    assert result.data is not None
    assert [image.metadata["condition"] for image in result.data] == ["case", "control"]
    assert result.summary is not None
    assert result.summary.metadata_columns == ["condition", "image"]


def test_a_missing_metadata_row_is_an_error(tmp_path: Path) -> None:
    result = check(tmp_path, {"a.png": discs(), "b.png": discs()}, "image,condition\na.png,case\n")
    assert [issue.code for issue in result.errors] == ["metadata_missing_rows"]


def test_a_metadata_row_with_no_image_is_a_warning(tmp_path: Path) -> None:
    table = "image,condition\na.png,case\nb.png,control\nc.png,case\n"
    result = check(tmp_path, {"a.png": discs(), "b.png": discs()}, table)
    assert "metadata_extra_rows" in {issue.code for issue in result.issues}
    assert result.data is not None


@pytest.mark.parametrize(
    ("images", "code"),
    [
        ({"a.png": np.zeros((SIZE, SIZE), dtype=np.uint16)}, "blank_images"),
        ({"a.png": discs(size=16)}, "too_small"),
        ({"a.png": np.zeros((SIZE, SIZE, 5), dtype=np.uint8)}, "unsupported_shape"),
    ],
)
def test_defects_are_errors(tmp_path: Path, images: dict[str, Picture], code: str) -> None:
    result = check(tmp_path, images)
    assert code in {issue.code for issue in result.errors}
    assert result.data is None


def test_an_unreadable_file_is_an_error(tmp_path: Path) -> None:
    path = tmp_path / "a.png"
    path.write_bytes(b"not a png")
    document = manifest_document(["a.png"], metadata=False)
    result = check_images(DatasetManifest.model_validate(document), {"a.png": path})
    assert [issue.code for issue in result.errors] == ["unreadable_image"]


def test_an_unsupported_extension_is_an_error(tmp_path: Path) -> None:
    path = tmp_path / "a.bmp"
    iio.imwrite(path, (discs() // 257).astype(np.uint8))
    document = manifest_document(["a.bmp"], metadata=False)
    result = check_images(DatasetManifest.model_validate(document), {"a.bmp": path})
    assert [issue.code for issue in result.errors] == ["unsupported_format"]


def test_saturation_and_mixed_sizes_are_warnings(tmp_path: Path) -> None:
    bright = discs()
    bright[:20, :] = 65535
    result = check(tmp_path, {"a.png": bright, "b.png": discs(size=128)})
    codes = {issue.code for issue in result.issues}
    assert {"saturated", "mixed_shapes"} <= codes
    assert result.data is not None


def test_the_whole_set_is_bounded_as_well_as_each_image(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every image is held in memory at once, so the total must be capped too."""
    monkeypatch.setattr("nexus.datasets.images._MAX_TOTAL_PIXELS", SIZE * SIZE)
    result = check(tmp_path, {"a.png": discs(), "b.png": discs()})
    assert [issue.code for issue in result.errors] == ["too_many_pixels_total"]
    assert result.data is None


def test_a_declared_count_must_match(tmp_path: Path) -> None:
    result = check(tmp_path, {"a.png": discs()}, sample_count=2)
    assert [issue.code for issue in result.errors] == ["sample_count"]


def test_the_manifest_rejects_a_dataset_that_is_not_a_gallery() -> None:
    document = manifest_document(["a.png"], metadata=False)
    document["files"].append({"name": "x.fasta", "role": FileRole.PROTEIN_SEQUENCES.value})
    with pytest.raises(ValidationError, match="at least one image"):
        DatasetManifest.model_validate(document)

    two_tables = manifest_document(["a.png"], metadata=True)
    two_tables["files"].append(
        ManifestFile(name="other.csv", role=FileRole.SAMPLE_METADATA).model_dump(mode="json")
    )
    with pytest.raises(ValidationError, match="at most one sample_metadata"):
        DatasetManifest.model_validate(two_tables)

    no_columns = manifest_document(["a.png"], metadata=True)
    no_columns["metadata_columns"] = None
    with pytest.raises(ValidationError, match="needs 'metadata_columns'"):
        DatasetManifest.model_validate(no_columns)


def test_a_stated_pixel_size_is_read_from_the_metadata(tmp_path: Path) -> None:
    table = "image,pixel_size_um\na.png,0.325\nb.png,0.325\n"
    result = check(tmp_path, {"a.png": discs(), "b.png": discs()}, table)
    assert result.data is not None
    assert [image.pixel_size_um for image in result.data] == [0.325, 0.325]
    assert result.summary is not None
    assert result.summary.pixel_sizes_um == [0.325]


@pytest.mark.parametrize("stated", ["wide", "0", "-1", "20000", "nan"])
def test_a_pixel_size_that_is_not_a_positive_width_is_an_error(tmp_path: Path, stated: str) -> None:
    table = f"image,pixel_size_um\na.png,{stated}\nb.png,0.5\n"
    result = check(tmp_path, {"a.png": discs(), "b.png": discs()}, table)
    assert [issue.code for issue in result.errors] == ["invalid_pixel_size"]


def test_a_scale_for_some_images_only_is_a_warning(tmp_path: Path) -> None:
    table = "image,pixel_size_um\na.png,0.5\nb.png,\n"
    result = check(tmp_path, {"a.png": discs(), "b.png": discs()}, table)
    assert "partial_pixel_size" in {issue.code for issue in result.issues}
    assert result.data is not None
    assert [image.pixel_size_um for image in result.data] == [0.5, None]


def test_two_pixel_sizes_in_one_set_are_a_warning(tmp_path: Path) -> None:
    table = "image,pixel_size_um\na.png,0.5\nb.png,0.25\n"
    result = check(tmp_path, {"a.png": discs(), "b.png": discs()}, table)
    assert "mixed_pixel_sizes" in {issue.code for issue in result.issues}
    assert result.summary is not None
    assert result.summary.pixel_sizes_um == [0.25, 0.5]


def stack(planes: list[Picture]) -> Picture:
    return np.stack(planes)


def test_a_stack_is_refused_until_the_manifest_says_how_to_flatten_it(tmp_path: Path) -> None:
    images = {"a.tif": stack([discs(1), discs(3)]), "b.tif": stack([discs(2), discs(2)])}
    result = check(tmp_path, images)
    assert [issue.code for issue in result.errors] == ["unsupported_shape"] * 2
    assert "recorded choice" in result.errors[0].message


def test_a_maximum_projection_keeps_the_brightest_plane(tmp_path: Path) -> None:
    bright, dim = discs(2), (discs(2) // 2).astype(np.uint16)
    images = {"a.tif": stack([bright, dim]), "b.tif": stack([dim, bright])}
    result = check(tmp_path, images, imaging={"projection": "maximum"})
    assert result.data is not None
    for image in result.data:
        np.testing.assert_allclose(image.pixels, bright / 65535.0, atol=1e-6)
        assert image.planes == 2
    assert result.summary is not None
    assert result.summary.projection == "maximum"
    assert result.summary.stacked_images == 2


def test_a_mean_projection_averages_the_planes(tmp_path: Path) -> None:
    bright, dim = discs(2), (discs(2) // 2).astype(np.uint16)
    result = check(
        tmp_path,
        {"a.tif": stack([bright, dim]), "b.tif": stack([bright, dim])},
        imaging={"projection": "mean"},
    )
    assert result.data is not None
    expected = (bright.astype(float) + dim.astype(float)) / 2 / 65535.0
    np.testing.assert_allclose(result.data[0].pixels, expected, atol=1e-6)


def test_a_named_plane_is_read_and_a_missing_one_is_an_error(tmp_path: Path) -> None:
    bright, dim = discs(2), (discs(2) // 2).astype(np.uint16)
    images = {"a.tif": stack([bright, dim]), "b.tif": stack([bright, dim])}
    result = check(tmp_path, images, imaging={"projection": "plane", "plane_index": 1})
    assert result.data is not None
    np.testing.assert_allclose(result.data[0].pixels, dim / 65535.0, atol=1e-6)
    beyond = check(tmp_path, images, imaging={"projection": "plane", "plane_index": 4})
    assert [issue.code for issue in beyond.errors] == ["missing_plane"] * 2


def test_a_plain_image_still_reports_one_plane(tmp_path: Path) -> None:
    result = check(tmp_path, {"a.png": discs(), "b.png": discs()})
    assert result.data is not None
    assert [image.planes for image in result.data] == [1, 1]
    assert result.summary is not None
    assert result.summary.stacked_images == 0


def tiff(path: Path, array: Picture, **tags: Any) -> Path:
    tifffile.imwrite(path, array, **tags)
    return path


def check_files(tmp_path: Path, paths: dict[str, Path], table: str | None = None) -> ImageCheck:
    """Validate a dataset whose files are already written, tags and all."""
    if table is not None:
        paths[METADATA_NAME] = tmp_path / METADATA_NAME
        paths[METADATA_NAME].write_text(table, encoding="utf-8")
    names = [name for name in paths if name != METADATA_NAME]
    document = manifest_document(names, metadata=table is not None)
    return check_images(DatasetManifest.model_validate(document), paths)


def test_the_scale_a_tiff_states_is_used_when_the_metadata_states_none(tmp_path: Path) -> None:
    paths = {
        name: tiff(
            tmp_path / name, discs(), resolution=(20000.0, 20000.0), resolutionunit="CENTIMETER"
        )
        for name in ("a.tif", "b.tif")
    }
    result = check_files(tmp_path, paths)
    assert result.data is not None
    assert [image.pixel_size_um for image in result.data] == [0.5, 0.5]
    assert [image.scale_source for image in result.data] == ["TIFF resolution tag"] * 2
    assert "partial_pixel_size" not in {issue.code for issue in result.issues}


def test_the_metadata_wins_over_the_file_and_the_difference_is_reported(tmp_path: Path) -> None:
    paths = {
        "a.tif": tiff(
            tmp_path / "a.tif", discs(), resolution=(20000.0, 20000.0), resolutionunit="CENTIMETER"
        )
    }
    result = check_files(tmp_path, paths, table="image,pixel_size_um\na.tif,0.325\n")
    assert result.data is not None
    assert result.data[0].pixel_size_um == 0.325
    assert result.data[0].scale_source == "metadata"
    assert "scale_disagreement" in {issue.code for issue in result.issues}


def test_a_metadata_scale_that_agrees_with_the_file_is_not_reported(tmp_path: Path) -> None:
    paths = {
        "a.tif": tiff(
            tmp_path / "a.tif", discs(), resolution=(20000.0, 20000.0), resolutionunit="CENTIMETER"
        )
    }
    result = check_files(tmp_path, paths, table="image,pixel_size_um\na.tif,0.5\n")
    assert "scale_disagreement" not in {issue.code for issue in result.issues}


def test_a_pngs_printing_resolution_is_not_read_as_a_scale(tmp_path: Path) -> None:
    """A pHYs chunk is about paper. Believing it would put every measurement out by a factor."""
    path = tmp_path / "a.png"
    iio.imwrite(path, discs(), dpi=(2540.0, 2540.0))
    result = check_files(tmp_path, {"a.png": path})
    assert result.data is not None
    assert result.data[0].pixel_size_um is None
    assert result.data[0].scale_source == "none"


def test_an_absurd_scale_in_a_file_is_not_used(tmp_path: Path) -> None:
    path = tiff(
        tmp_path / "a.tif", discs(), resolution=(0.0001, 0.0001), resolutionunit="CENTIMETER"
    )
    result = check_files(tmp_path, {"a.tif": path})
    assert result.data is not None
    assert result.data[0].pixel_size_um is None
    assert any(
        "not a width between" in issue.message
        for issue in result.issues
        if issue.code == "unreadable_scale"
    )


def streamed(
    tmp_path: Path, images: dict[str, Picture], table: str | None = None
) -> tuple[list[str], list[str]]:
    """Read a written gallery one image at a time, returning the names and the warnings."""
    paths = {name: write(tmp_path / name, array) for name, array in images.items()}
    if table is not None:
        paths[METADATA_NAME] = tmp_path / METADATA_NAME
        paths[METADATA_NAME].write_text(table, encoding="utf-8")
    document = manifest_document(list(images), metadata=table is not None)
    notices: list[str] = []
    manifest = DatasetManifest.model_validate(document)
    names = [image.name for image in stream_images(manifest, paths, notices)]
    return names, notices


def test_a_stream_hands_over_one_image_at_a_time(tmp_path: Path) -> None:
    paths = {
        name: write(tmp_path / name, array)
        for name, array in {"a.png": discs(), "b.png": discs(2)}.items()
    }
    document = manifest_document(["a.png", "b.png"], metadata=False)
    manifest = DatasetManifest.model_validate(document)
    stream = stream_images(manifest, paths)
    first = next(stream)
    assert first.name == "a.png"
    assert first.pixels.shape == (SIZE, SIZE)
    second = next(stream)
    assert second.name == "b.png"
    with pytest.raises(StopIteration):
        next(stream)


def test_a_stream_reports_the_same_warnings_as_a_whole_read(tmp_path: Path) -> None:
    table = "image,condition\na.png,case\nb.png,control\nc.png,case\n"
    images = {"a.png": discs(), "b.png": discs()}
    names, notices = streamed(tmp_path, images, table)
    whole: list[str] = []
    assert load_images(
        DatasetManifest.model_validate(manifest_document(list(images), metadata=True)),
        {
            "a.png": tmp_path / "a.png",
            "b.png": tmp_path / "b.png",
            METADATA_NAME: tmp_path / METADATA_NAME,
        },
        whole,
    )
    assert names == ["a.png", "b.png"]
    assert notices == whole
    assert any("Metadata rows with no image" in notice for notice in notices)


def test_a_stream_refuses_an_unusable_image_as_soon_as_it_is_read(tmp_path: Path) -> None:
    images = {"a.png": np.zeros((SIZE, SIZE), dtype=np.uint16), "b.png": discs()}
    paths = {name: write(tmp_path / name, array) for name, array in images.items()}
    manifest = DatasetManifest.model_validate(manifest_document(list(images), metadata=False))
    stream = stream_images(manifest, paths)
    with pytest.raises(InvalidInputError, match="failed validation"):
        next(stream)


def test_a_stream_refuses_what_only_the_whole_set_shows(tmp_path: Path) -> None:
    images = {"a.png": discs(), "b.png": discs()}
    with pytest.raises(InvalidInputError, match="failed validation"):
        streamed(tmp_path, images, "image,condition\na.png,case\n")


def test_registration_checks_without_keeping_the_images(tmp_path: Path) -> None:
    paths = {
        name: write(tmp_path / name, array)
        for name, array in {"a.png": discs(), "b.png": discs(2)}.items()
    }
    manifest = DatasetManifest.model_validate(manifest_document(["a.png", "b.png"], metadata=False))
    result = validate_images(manifest, paths)
    assert result.errors == []
    assert result.data is None
    assert result.summary is not None
    assert result.summary.image_count == 2


def test_only_a_read_that_keeps_every_image_is_bounded_by_their_sum(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The cap on the pixels of a whole dataset belongs to the readers that hold it all."""
    monkeypatch.setattr("nexus.datasets.images._MAX_TOTAL_PIXELS", SIZE * SIZE + 1)
    paths = {
        name: write(tmp_path / name, array)
        for name, array in {"a.png": discs(), "b.png": discs(2)}.items()
    }
    manifest = DatasetManifest.model_validate(manifest_document(["a.png", "b.png"], metadata=False))
    refused = check_images(manifest, paths)
    assert [issue.code for issue in refused.errors] == ["too_many_pixels_total"]
    assert validate_images(manifest, paths).errors == []
    assert [image.name for image in stream_images(manifest, paths)] == ["a.png", "b.png"]


def test_a_reference_field_is_read_but_never_measured_as_a_sample(tmp_path: Path) -> None:
    """A flat field is an image of the instrument, so it is no part of the gallery."""
    paths = {
        name: write(tmp_path / name, array)
        for name, array in {
            "a.png": discs(),
            "b.png": discs(2),
            "flat.png": discs(0),
        }.items()
    }
    document = manifest_document(["a.png", "b.png"], metadata=False)
    document["files"].append({"name": "flat.png", "role": FileRole.FLAT_FIELD.value})
    manifest = DatasetManifest.model_validate(document)

    registered = validate_images(manifest, paths)
    assert registered.errors == []
    assert registered.summary is not None
    assert registered.summary.image_count == 2

    flat, dark = load_reference_fields(manifest, paths)
    assert dark is None
    assert flat is not None
    assert flat.name == "flat.png"
    assert flat.shape == (64, 64)


def test_float_intensities_outside_zero_to_one_are_refused(tmp_path: Path) -> None:
    """A float TIFF carries no scale of its own, so values outside 0 to 1 cannot be placed."""
    path = tmp_path / "bright.tiff"
    tifffile.imwrite(path, (discs() * 4000.0).astype(np.float32))
    result = check_files(tmp_path, {"bright.tiff": path})
    assert [error.code for error in result.errors] == ["out_of_range"]
    assert "floating point intensities outside 0 to 1" in result.errors[0].message


def test_a_float_stack_outside_zero_to_one_is_refused_too(tmp_path: Path) -> None:
    path = tmp_path / "stack.tiff"
    tifffile.imwrite(path, (np.stack([discs(), discs(2)]) * 9.0).astype(np.float32))
    document = manifest_document(["stack.tiff"], metadata=False, imaging={"projection": "mean"})
    result = check_images(DatasetManifest.model_validate(document), {"stack.tiff": path})
    assert [error.code for error in result.errors] == ["out_of_range"]


def test_a_metadata_table_that_is_not_a_table_is_refused(tmp_path: Path) -> None:
    images = {"a.png": discs()}
    for name, content, code in (
        ("metadata.csv", b"image,condition\n\xff\xfe\x00bad,case\n", "not_utf8"),
        ("metadata.csv", "sample,x\n", "missing_column"),
        ("metadata.csv", "image,condition\na.png,case\na.png,control\n", "duplicate_rows"),
    ):
        paths = {"a.png": write(tmp_path / "a.png", images["a.png"])}
        target = tmp_path / name
        if isinstance(content, bytes):
            target.write_bytes(content)
        else:
            target.write_text(content, encoding="utf-8")
        paths[METADATA_NAME] = target
        document = manifest_document(["a.png"], metadata=True)
        result = check_images(DatasetManifest.model_validate(document), paths)
        assert code in [error.code for error in result.errors], code


def test_a_vendor_file_beside_the_gallery_gives_back_the_scale_the_export_lost(
    tmp_path: Path,
) -> None:
    from tests.unit.test_imagescale import _czi

    names = ["a.tif", "b.tif"]
    pixels = (np.random.default_rng(3).random((SIZE, SIZE)) * 1000).astype(np.uint16)
    for name in names:
        tifffile.imwrite(tmp_path / name, pixels)
    _czi(tmp_path, metres=8.0e-8)
    document = manifest_document(names, metadata=False)
    document["files"].append({"name": "stack.czi", "role": FileRole.SCALE_SOURCE.value})
    manifest = DatasetManifest.model_validate(document)
    paths = {file.name: tmp_path / file.name for file in manifest.files}

    images = load_images(manifest, paths)
    assert [image.pixel_size_um for image in images] == [pytest.approx(0.08)] * 2
    assert {image.scale_source for image in images} == {"CZI metadata"}


def test_an_image_that_states_its_own_scale_keeps_it_and_the_disagreement_is_said(
    tmp_path: Path,
) -> None:
    from tests.unit.test_imagescale import _czi

    tifffile.imwrite(
        tmp_path / "a.tif",
        (np.random.default_rng(4).random((SIZE, SIZE)) * 1000).astype(np.uint16),
        resolution=(10_000.0, 10_000.0),
        resolutionunit="CENTIMETER",
    )
    _czi(tmp_path, metres=8.0e-8)
    document = manifest_document(["a.tif"], metadata=False)
    document["files"].append({"name": "stack.czi", "role": FileRole.SCALE_SOURCE.value})
    manifest = DatasetManifest.model_validate(document)
    paths = {file.name: tmp_path / file.name for file in manifest.files}

    notices: list[str] = []
    images = list(stream_images(manifest, paths, notices))
    assert images[0].pixel_size_um == pytest.approx(1.0)
    assert images[0].scale_source == "TIFF resolution tag"
    assert any("0.08" in notice and "image's own is used" in notice for notice in notices)


def test_only_one_vendor_file_may_sit_beside_a_gallery(tmp_path: Path) -> None:
    document = manifest_document(["a.tif"], metadata=False)
    document["files"] += [
        {"name": "one.czi", "role": FileRole.SCALE_SOURCE.value},
        {"name": "two.czi", "role": FileRole.SCALE_SOURCE.value},
    ]
    with pytest.raises(ValidationError, match="scale_source"):
        DatasetManifest.model_validate(document)
