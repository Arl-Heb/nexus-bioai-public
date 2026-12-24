"""What a TIFF says about its own scale, and what is deliberately not believed."""

from pathlib import Path

import numpy as np
import pytest
import tifffile

from nexus.datasets.imagescale import file_pixel_size

PIXELS = (np.random.default_rng(0).random((64, 64)) * 255).astype(np.uint8)


def _ome(tmp_path: Path, **metadata: object) -> Path:
    path = tmp_path / "image.ome.tif"
    tifffile.imwrite(path, PIXELS, metadata={"axes": "YX", **metadata})
    return path


def test_an_ome_file_states_its_scale_outright(tmp_path: Path) -> None:
    path = _ome(tmp_path, PhysicalSizeX=0.65, PhysicalSizeXUnit="µm")
    read = file_pixel_size(path)
    assert read.pixel_size_um == pytest.approx(0.65)
    assert read.source == "OME-XML"
    assert read.warnings == []


def test_a_scale_in_nanometres_is_converted(tmp_path: Path) -> None:
    read = file_pixel_size(_ome(tmp_path, PhysicalSizeX=325.0, PhysicalSizeXUnit="nm"))
    assert read.pixel_size_um == pytest.approx(0.325)


def test_a_unit_that_is_not_read_is_reported_rather_than_guessed(tmp_path: Path) -> None:
    read = file_pixel_size(_ome(tmp_path, PhysicalSizeX=0.65, PhysicalSizeXUnit="pixel"))
    assert read.pixel_size_um is None
    assert [code for code, _ in read.warnings] == ["unreadable_scale"]


def test_pixels_that_are_not_square_are_flagged(tmp_path: Path) -> None:
    read = file_pixel_size(
        _ome(
            tmp_path,
            PhysicalSizeX=0.5,
            PhysicalSizeXUnit="µm",
            PhysicalSizeY=1.0,
            PhysicalSizeYUnit="µm",
        )
    )
    assert read.pixel_size_um == pytest.approx(0.5), "the width is the one used"
    assert [code for code, _ in read.warnings] == ["non_square_pixels"]


def test_an_imagej_file_states_its_unit_beside_the_resolution(tmp_path: Path) -> None:
    path = tmp_path / "imagej.tif"
    tifffile.imwrite(path, PIXELS, imagej=True, resolution=(4.0, 4.0), metadata={"unit": "micron"})
    read = file_pixel_size(path)
    assert read.pixel_size_um == pytest.approx(0.25), "four pixels to the micrometre"
    assert read.source == "ImageJ"


def test_a_plain_resolution_tag_in_centimetres_is_read(tmp_path: Path) -> None:
    path = tmp_path / "plain.tif"
    # 40,000 pixels per centimetre is 0.25 micrometres per pixel.
    tifffile.imwrite(path, PIXELS, resolution=(40000.0, 40000.0), resolutionunit="CENTIMETER")
    read = file_pixel_size(path)
    assert read.pixel_size_um == pytest.approx(0.25)
    assert read.source == "TIFF resolution tag"


def test_a_printing_default_is_not_read_as_a_scale(tmp_path: Path) -> None:
    """72 dots to the inch is what a writer puts in a file with no scale at all."""
    path = tmp_path / "printed.tif"
    tifffile.imwrite(path, PIXELS, resolution=(72.0, 72.0), resolutionunit="INCH")
    read = file_pixel_size(path)
    assert read.pixel_size_um is None
    assert any("no scale" in message for _, message in read.warnings)


def test_a_resolution_without_a_unit_is_a_ratio_and_not_a_length(tmp_path: Path) -> None:
    path = tmp_path / "ratio.tif"
    tifffile.imwrite(path, PIXELS, resolution=(2.0, 1.0), resolutionunit="NONE")
    read = file_pixel_size(path)
    assert read.pixel_size_um is None
    assert any("states no unit" in message for _, message in read.warnings)


def test_a_file_that_states_nothing_yields_nothing(tmp_path: Path) -> None:
    path = tmp_path / "bare.tif"
    tifffile.imwrite(path, PIXELS)
    read = file_pixel_size(path)
    assert read.pixel_size_um is None
    assert read.source == ""


def test_a_file_that_is_not_a_tiff_is_reported_rather_than_raised(tmp_path: Path) -> None:
    path = tmp_path / "nonsense.tif"
    path.write_bytes(b"this is not a TIFF")
    read = file_pixel_size(path)
    assert read.pixel_size_um is None
    assert [code for code, _ in read.warnings] == ["unreadable_scale"]
