"""Reading NIfTI volumes: what is read, what is refused, and what is only warned about."""

from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
from numpy.typing import NDArray

from nexus.datasets.nifti import read_nifti

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")


def _volume(
    path: Path,
    shape: tuple[int, ...],
    zooms: tuple[float, ...] | None = None,
    unit: str | None = "mm",
    dtype: type[np.integer] = np.uint16,
    values: NDArray[np.integer] | None = None,
) -> None:
    data = np.zeros(shape, dtype=dtype) if values is None else values.astype(dtype)
    image = nib.Nifti1Image(data, np.eye(4))
    if zooms is not None:
        image.header.set_zooms(zooms)
    if unit is not None:
        image.header.set_xyzt_units(unit)
    nib.save(image, path)


def test_a_volume_is_read_as_planes_with_the_voxel_size_it_states(tmp_path: Path) -> None:
    data = np.zeros((32, 32, 5), dtype=np.uint16)
    data[10:20, 10:20, 2] = 50_000
    _volume(tmp_path / "a.nii", (32, 32, 5), (0.5, 0.5, 2.0), values=data)
    read = read_nifti(tmp_path / "a.nii", "a.nii")

    assert not read.errors
    assert not read.warnings
    assert read.volume is not None
    # Planes first, then rows and columns, which is the shape every other stack arrives in.
    assert read.volume.planes.shape == (5, 32, 32)
    assert read.volume.pixel_size_um == pytest.approx(500.0)
    assert read.volume.slice_spacing_um == pytest.approx(2000.0)
    assert read.volume.bit_depth == 16
    # Scaled by the range of its own integer type, not by the values it happens to hold.
    assert float(read.volume.planes.max()) == pytest.approx(50_000 / 65_535)
    assert float(read.volume.planes.min()) == 0.0


def test_a_volume_that_states_no_unit_is_read_without_a_scale(tmp_path: Path) -> None:
    """Millimetres are the usual intention, and the usual intention is not a measurement."""
    _volume(tmp_path / "b.nii", (16, 16, 3), (0.5, 0.5, 1.0), unit=None)
    read = read_nifti(tmp_path / "b.nii", "b.nii")

    assert read.volume is not None
    assert read.volume.pixel_size_um is None
    assert [code for code, _ in read.warnings] == ["scale_not_stated"]


def test_voxels_that_are_not_square_are_averaged_and_said_to_be(tmp_path: Path) -> None:
    _volume(tmp_path / "c.nii", (16, 16, 3), (0.5, 0.9, 1.0))
    read = read_nifti(tmp_path / "c.nii", "c.nii")

    assert read.volume is not None
    assert read.volume.pixel_size_um == pytest.approx(700.0)
    assert [code for code, _ in read.warnings] == ["non_square_pixels"]


def test_a_file_with_a_fourth_dimension_is_refused(tmp_path: Path) -> None:
    """Depths and moments at once, and a manifest says what planes are only once."""
    _volume(tmp_path / "d.nii", (8, 8, 3, 4))
    read = read_nifti(tmp_path / "d.nii", "d.nii")

    assert read.volume is None
    assert [code for code, _ in read.errors] == ["unsupported_shape"]
    # A fourth dimension of length one is a volume written clumsily, not a series.
    _volume(tmp_path / "e.nii", (8, 8, 3, 1))
    single = read_nifti(tmp_path / "e.nii", "e.nii")
    assert single.volume is not None
    assert single.volume.planes.shape == (3, 8, 8)


def test_a_compressed_volume_reads_the_same_as_the_file_it_holds(tmp_path: Path) -> None:
    data = np.arange(32 * 32 * 3, dtype=np.uint16).reshape(32, 32, 3)
    _volume(tmp_path / "f.nii", (32, 32, 3), (0.5, 0.5, 1.0), values=data)
    _volume(tmp_path / "f.nii.gz", (32, 32, 3), (0.5, 0.5, 1.0), values=data)
    plain = read_nifti(tmp_path / "f.nii", "f.nii")
    packed = read_nifti(tmp_path / "f.nii.gz", "f.nii.gz")

    assert plain.volume is not None
    assert packed.volume is not None
    np.testing.assert_allclose(plain.volume.planes, packed.volume.planes)


def test_something_that_is_not_a_volume_is_refused(tmp_path: Path) -> None:
    (tmp_path / "g.nii").write_bytes(b"not a volume at all")
    read = read_nifti(tmp_path / "g.nii", "g.nii")

    assert read.volume is None
    assert [code for code, _ in read.errors] == ["unreadable_image"]


def test_a_named_moment_of_a_series_is_the_one_read(tmp_path: Path) -> None:
    # Each moment carries its own value, so which one was read is visible in the pixels.
    data = np.zeros((8, 8, 3, 4), dtype=np.uint16)
    for moment in range(4):
        data[:, :, :, moment] = 10_000 * (moment + 1)
    _volume(tmp_path / "s.nii", (8, 8, 3, 4), (0.5, 0.5, 2.0, 2.5), values=data)

    read = read_nifti(tmp_path / "s.nii", "s.nii", 2)
    assert read.volume is not None
    assert read.volume.planes.shape == (3, 8, 8)
    assert read.volume.planes.max() == pytest.approx(30_000 / 65_535)
    assert read.volume.moments == 4
    assert read.volume.moment == 2
    # set_xyzt_units was given a spatial unit only, so the time unit is unknown.
    assert read.volume.seconds_per_moment is None


def test_the_time_between_moments_is_read_when_the_header_states_its_unit(tmp_path: Path) -> None:
    data = np.zeros((8, 8, 3, 4), dtype=np.uint16)
    image = nib.Nifti1Image(data, np.eye(4))
    image.header.set_zooms((0.5, 0.5, 2.0, 2500.0))
    image.header.set_xyzt_units("mm", "msec")
    nib.save(image, tmp_path / "t.nii")

    read = read_nifti(tmp_path / "t.nii", "t.nii", 0)
    assert read.volume is not None
    assert read.volume.seconds_per_moment == pytest.approx(2.5)


def test_a_moment_the_file_does_not_hold_is_refused(tmp_path: Path) -> None:
    _volume(tmp_path / "u.nii", (8, 8, 3, 4))
    read = read_nifti(tmp_path / "u.nii", "u.nii", 9)

    assert read.volume is None
    assert [code for code, _ in read.errors] == ["unsupported_shape"]
    assert "numbered 0 to 3" in read.errors[0][1]


def test_a_signed_volume_is_scaled_over_its_own_type_rather_than_its_data(tmp_path: Path) -> None:
    """Which is how CT arrives. Scaling over the data's own range would make two scans of the same
    machine incomparable."""
    data = np.zeros((8, 8, 2), dtype=np.int16)
    data[0, 0, 0] = np.iinfo(np.int16).min
    data[1, 1, 0] = 0
    data[2, 2, 0] = np.iinfo(np.int16).max
    _volume(tmp_path / "s.nii", (8, 8, 2), dtype=np.int16, values=data)
    read = read_nifti(tmp_path / "s.nii", "s.nii")

    assert not read.errors
    assert read.volume is not None
    pixels = read.volume.planes[0]
    assert pixels[0, 0] == pytest.approx(0.0)
    assert pixels[1, 1] == pytest.approx(0.5, abs=1e-4)
    assert pixels[2, 2] == pytest.approx(1.0)
    # The empty voxels are zero in the file, so they sit in the middle, not at the bottom.
    assert pixels[5, 5] == pytest.approx(0.5, abs=1e-4)


def test_a_volume_of_five_dimensions_is_refused(tmp_path: Path) -> None:
    _volume(tmp_path / "five.nii", (4, 4, 2, 2, 2))
    read = read_nifti(tmp_path / "five.nii", "five.nii")
    assert [code for code, _ in read.errors] == ["unsupported_shape"]
    assert "neither a plane, a stack of planes nor a series of stacks" in read.errors[0][1]
