"""Measuring an image in tiles must answer what reading the whole image answers."""

from pathlib import Path

import numpy as np
import pytest
import tifffile
from numpy.typing import NDArray
from skimage.draw import disk as disk_shape

from nexus.engines.imaging.analysis import (
    Object,
    describe_objects,
    measure_quality,
    segment,
)
from nexus.engines.imaging.tiling import (
    ReadTile,
    measure_in_tiles,
    memory_mapped_reader,
    page_reader,
    tile_windows,
)


def _planted(
    height: int, width: int, count: int, radius: int, seed: int
) -> tuple[NDArray[np.float64], int]:
    """A field of separated discs on a noisy background."""
    generator = np.random.default_rng(seed)
    image = np.full((height, width), 0.08)
    centres: list[tuple[int, int]] = []
    for _ in range(count * 200):
        if len(centres) == count:
            break
        row = int(generator.integers(radius + 2, height - radius - 2))
        column = int(generator.integers(radius + 2, width - radius - 2))
        if any((row - r) ** 2 + (column - c) ** 2 < (2.5 * radius) ** 2 for r, c in centres):
            continue
        centres.append((row, column))
        rows, columns = disk_shape((row, column), radius, shape=image.shape)
        image[rows, columns] = 0.72
    image += generator.normal(0, 0.012, image.shape)
    return np.clip(image, 0.0, 1.0), len(centres)


def _reader(image: NDArray[np.float64]) -> ReadTile:
    def read(rows: slice, columns: slice) -> NDArray[np.float64]:
        return image[rows, columns]

    return read


def test_the_tiles_cover_the_image_once() -> None:
    counted = np.zeros((70, 45), dtype=int)
    for rows, columns in tile_windows((70, 45), 32):
        counted[rows, columns] += 1
    assert (counted == 1).all()


def test_tiling_measures_what_reading_the_whole_image_measures() -> None:
    image, planted = _planted(900, 1300, 90, 11, 0)
    labels, threshold = segment(
        image, smoothing=1.0, minimum_pixels=50, exclude_border=False, split_touching=True
    )
    whole = describe_objects(labels, image, limit=10_000)
    quality = measure_quality(image, labels > 0)

    tiled = measure_in_tiles(
        _reader(image), image.shape, tile=256, margin=48, smoothing=1.0, minimum_pixels=50,
        limit=10_000,
    )  # fmt: skip

    assert len(whole) == planted
    assert tiled.objects_found == planted
    assert tiled.objects_wider_than_the_margin == 0
    # The tiled threshold comes from a histogram, so it's a little off. The objects should still
    # match.
    assert tiled.threshold == pytest.approx(threshold, abs=3e-3)
    assert sorted(item.area for item in tiled.objects) == pytest.approx(
        sorted(item.area for item in whole), abs=2.0
    )
    # Every tiled centre sits on a whole-image centre, in the whole image's coordinates.
    wanted = np.array([(item.centroid_row, item.centroid_column) for item in whole])
    for item in tiled.objects:
        distance = np.hypot(*(wanted - (item.centroid_row, item.centroid_column)).T)
        assert distance.min() < 0.5
    assert tiled.quality.mean_intensity == pytest.approx(quality.mean_intensity, rel=1e-9)
    assert tiled.quality.intensity_spread == pytest.approx(quality.intensity_spread, rel=1e-6)
    assert tiled.quality.focus == pytest.approx(quality.focus, rel=1e-6)
    assert tiled.quality.signal_to_noise == pytest.approx(quality.signal_to_noise, rel=1e-3)


def test_one_threshold_keeps_a_tile_of_background_empty() -> None:
    """A threshold chosen inside a tile would find objects in noise; the image's does not."""
    image, planted = _planted(800, 800, 40, 12, 3)
    image[:, 400:] = np.clip(np.random.default_rng(4).normal(0.08, 0.012, (800, 400)), 0.0, 1.0)
    empty = image[300:556, 400:656]

    on_its_own, _ = segment(
        empty, smoothing=1.0, minimum_pixels=50, exclude_border=False, split_touching=True
    )
    tiled = measure_in_tiles(
        _reader(image), image.shape, tile=256, margin=48, smoothing=1.0, minimum_pixels=50,
        limit=10_000,
    )  # fmt: skip

    # Otsu inside that tile splits the noise in two and calls the brighter half objects.
    assert int(on_its_own.max()) > 10
    # Measured against the whole image's threshold, the same pixels hold nothing.
    in_the_blank_half = [item for item in tiled.objects if item.centroid_column >= 400]
    assert in_the_blank_half == []
    assert tiled.objects_found <= planted


def test_an_object_wider_than_the_margin_is_counted_not_measured() -> None:
    image = np.full((600, 600), 0.08)
    rows, columns = disk_shape((300, 300), 110, shape=image.shape)
    image[rows, columns] = 0.75
    image += np.random.default_rng(0).normal(0, 0.01, image.shape)
    image = np.clip(image, 0.0, 1.0)

    narrow = measure_in_tiles(
        _reader(image), image.shape, tile=128, margin=8, smoothing=1.0, minimum_pixels=50,
        split_touching=False, second_look=False,
    )  # fmt: skip
    wide = measure_in_tiles(
        _reader(image), image.shape, tile=128, margin=140, smoothing=1.0, minimum_pixels=50,
        split_touching=False,
    )  # fmt: skip

    assert narrow.objects == []
    assert narrow.objects_wider_than_the_margin > 0
    assert wide.objects_wider_than_the_margin == 0
    assert len(wide.objects) == 1
    assert wide.objects[0].area == pytest.approx(np.pi * 110**2, rel=0.01)


def test_a_second_look_measures_what_the_margin_was_too_narrow_to_hold() -> None:
    """The same object, the same threshold, read again in a window grown until it fits."""
    image = np.full((600, 600), 0.08)
    rows, columns = disk_shape((300, 300), 60, shape=image.shape)
    image[rows, columns] = 0.75
    image += np.random.default_rng(3).normal(0, 0.01, image.shape)
    image = np.clip(image, 0.0, 1.0)

    looked = measure_in_tiles(
        _reader(image), image.shape, tile=128, margin=8, smoothing=1.0, minimum_pixels=50,
        split_touching=False,
    )  # fmt: skip

    assert looked.objects_wider_than_the_margin == 0
    assert looked.objects_measured_after_growing == 1
    assert len(looked.objects) == 1
    assert looked.objects[0].area == pytest.approx(np.pi * 60**2, rel=0.01)


def test_a_part_of_an_object_the_window_cut_is_not_reported_as_a_whole_one() -> None:
    """Splitting objects that touch can cut off a sliver along the window's edge, which leaves
    the rest of the object not touching anything. It is still only part of an object.
    """
    image = np.full((512, 512), 0.08)
    for centre in ((250, 250), (250, 300), (300, 250)):
        rows, columns = disk_shape(centre, 40, shape=image.shape)
        image[rows, columns] = 0.75
    image += np.random.default_rng(4).normal(0, 0.01, image.shape)
    image = np.clip(image, 0.0, 1.0)

    counted = measure_in_tiles(
        _reader(image), image.shape, tile=128, margin=8, smoothing=1.0, minimum_pixels=50,
        split_touching=True, second_look=False,
    )  # fmt: skip

    # Every disc crosses a tile boundary, so with a margin of 8 nothing can be measured whole.
    assert counted.objects == []
    assert counted.objects_wider_than_the_margin > 0


def test_the_second_look_recovers_a_crowd_the_tiles_cut_through() -> None:
    """Discs close enough to touch, with a margin far too narrow for them."""
    image = np.full((1024, 1024), 0.15)
    generator = np.random.default_rng(2)
    centres: list[tuple[int, int]] = []
    for _ in range(20_000):
        if len(centres) == 60:
            break
        row = int(generator.integers(24, 1000))
        column = int(generator.integers(24, 1000))
        if any((row - r) ** 2 + (column - c) ** 2 < 33**2 for r, c in centres):
            continue
        centres.append((row, column))
        rows, columns = disk_shape((row, column), 22, shape=image.shape)
        image[rows, columns] = 0.85
    image = np.clip(image + generator.normal(0, 0.01, image.shape), 0.0, 1.0)

    plain = measure_in_tiles(
        _reader(image), image.shape, tile=256, margin=16, smoothing=1.0, minimum_pixels=50,
        split_touching=True, second_look=False,
    )  # fmt: skip
    looked = measure_in_tiles(
        _reader(image), image.shape, tile=256, margin=16, smoothing=1.0, minimum_pixels=50,
        split_touching=True, second_look=True,
    )  # fmt: skip

    def on_a_disc(found: list[Object]) -> int:
        return sum(
            1
            for item in found
            if min(
                abs(item.centroid_row - row) + abs(item.centroid_column - column)
                for row, column in centres
            )
            < 3
        )

    assert plain.objects_wider_than_the_margin >= 6
    assert on_a_disc(plain.objects) < len(centres)
    # The discs the tiles cut through come back with the area the whole image gives them. One
    # in sixty is still reported instead: a crowd can be divided somewhere else in the wider
    # window, and a part that is not the part that was cut off is not measured in its place.
    assert on_a_disc(looked.objects) > on_a_disc(plain.objects)
    assert on_a_disc(looked.objects) >= len(centres) - 1
    assert looked.objects_wider_than_the_margin < plain.objects_wider_than_the_margin
    assert looked.objects_measured_after_growing >= 4
    recovered = [item.area for item in looked.objects if on_a_disc([item])]
    assert float(np.median(recovered)) == pytest.approx(np.pi * 22**2, rel=0.05)


def test_an_object_at_the_edge_of_the_image_is_not_called_cut_off() -> None:
    """The image's own edge is not a tile's doing, so an object there is measured as it is."""
    image = np.full((400, 400), 0.08)
    rows, columns = disk_shape((0, 200), 30, shape=image.shape)
    image[rows, columns] = 0.75
    image += np.random.default_rng(1).normal(0, 0.01, image.shape)

    kept = measure_in_tiles(
        _reader(np.clip(image, 0.0, 1.0)), image.shape, tile=128, margin=40, smoothing=1.0,
        minimum_pixels=50, split_touching=False,
    )  # fmt: skip
    dropped = measure_in_tiles(
        _reader(np.clip(image, 0.0, 1.0)), image.shape, tile=128, margin=40, smoothing=1.0,
        minimum_pixels=50, split_touching=False, exclude_border=True,
    )  # fmt: skip

    assert kept.objects_wider_than_the_margin == 0
    assert len(kept.objects) == 1
    assert dropped.objects == []


def test_a_margin_narrower_than_the_background_radius_is_refused() -> None:
    image, _ = _planted(300, 300, 5, 8, 0)
    with pytest.raises(ValueError, match="narrower than the background radius"):
        measure_in_tiles(
            _reader(image), image.shape, tile=128, margin=10, flatten_radius=20, smoothing=1.0
        )


def test_a_tiled_compressed_file_is_read_through_its_own_tiles(tmp_path: Path) -> None:
    """What a memory map cannot do: decode only the tiles each rectangle covers."""
    image, planted = _planted(1000, 1100, 20, 25, 4)
    labels, _ = segment(
        image, smoothing=1.0, minimum_pixels=50, exclude_border=False, split_touching=True
    )
    whole = describe_objects(labels, image, limit=10_000)
    raw = (image * 65535).astype(np.uint16)
    path = tmp_path / "scan.tif"
    tifffile.imwrite(path, raw, tile=(256, 256), compression="zlib", photometric="minisblack")

    with pytest.raises(ValueError, match="cannot be read in tiles"):
        memory_mapped_reader(path, scale=65535.0)
    with page_reader(path, scale=65535.0) as (read, shape, rest):
        measured = measure_in_tiles(
            read, shape, tile=256, margin=48, smoothing=1.0, minimum_pixels=50
        )

    assert shape == (1000, 1100)
    assert rest is None
    assert measured.objects_found == planted
    # A pixel apart here and there is the accumulated histogram's threshold, not the reader.
    for tiled_area, whole_area in zip(
        sorted(item.area for item in measured.objects),
        sorted(item.area for item in whole),
        strict=True,
    ):
        assert tiled_area == pytest.approx(whole_area, rel=0.002)


def test_a_file_stored_in_strips_is_read_the_same_way(tmp_path: Path) -> None:
    """A strip is a chunk the width of the image, and the last one is short."""
    image, planted = _planted(700, 650, 12, 20, 6)
    path = tmp_path / "strips.tif"
    tifffile.imwrite(
        path,
        (image * 65535).astype(np.uint16),
        compression="zlib",
        rowsperstrip=64,
        photometric="minisblack",
    )

    with page_reader(path, scale=65535.0) as (read, shape, _):
        measured = measure_in_tiles(
            read, shape, tile=256, margin=48, smoothing=1.0, minimum_pixels=50
        )

    assert shape == (700, 650)
    assert measured.objects_found == planted


def test_the_full_resolution_level_of_a_pyramid_is_the_one_measured(tmp_path: Path) -> None:
    image, planted = _planted(900, 900, 16, 22, 7)
    raw = (image * 65535).astype(np.uint16)
    path = tmp_path / "pyramid.tif"
    with tifffile.TiffWriter(path) as writer:
        writer.write(raw, tile=(256, 256), compression="zlib", subifds=1, photometric="minisblack")
        writer.write(
            raw[::2, ::2],
            tile=(256, 256),
            compression="zlib",
            subfiletype=1,
            photometric="minisblack",
        )

    with page_reader(path, scale=65535.0) as (read, shape, _):
        measured = measure_in_tiles(
            read, shape, tile=256, margin=48, smoothing=1.0, minimum_pixels=50
        )

    assert shape == (900, 900)
    assert measured.objects_found == planted
    assert float(np.median([item.area for item in measured.objects])) == pytest.approx(
        np.pi * 22**2, rel=0.05
    )


def test_a_compressed_file_is_refused_rather_than_read_whole(tmp_path: Path) -> None:
    path = tmp_path / "squeezed.tif"
    tifffile.imwrite(path, np.zeros((64, 64), dtype=np.uint16), compression="zlib")
    with pytest.raises(ValueError, match="cannot be read in tiles"):
        memory_mapped_reader(path, scale=65535.0)


def test_a_file_on_disk_is_read_in_tiles(tmp_path: Path) -> None:
    image, planted = _planted(700, 700, 40, 12, 5)
    path = tmp_path / "plate.tif"
    tifffile.imwrite(
        path, (image * 65535).astype(np.uint16), photometric="minisblack", compression=None
    )

    read, shape, _ = memory_mapped_reader(path, scale=65535.0)
    measured = measure_in_tiles(read, shape, tile=256, margin=48, smoothing=1.0, minimum_pixels=50)

    assert shape == (700, 700)
    assert measured.objects_found == planted
    assert measured.tiles == 9


def test_a_stack_with_the_channels_last_reads_as_one_with_them_first(tmp_path: Path) -> None:
    """A TIFF names its axes, so the samples of a pixel are found wherever they are stored."""
    image, planted = _planted(500, 500, 12, 14, 8)
    stain = np.clip(image * 0.5 + 0.1, 0.0, 1.0)
    stack = (np.stack([image, stain]) * 65535).astype(np.uint16)
    first = tmp_path / "first.tif"
    last = tmp_path / "last.tif"
    tifffile.imwrite(first, stack, photometric="minisblack", compression=None)
    tifffile.imwrite(
        last,
        np.moveaxis(stack, 0, -1),
        photometric="minisblack",
        planarconfig="contig",
        compression=None,
    )

    measured = []
    for path in (first, last):
        read, shape, rest = memory_mapped_reader(path, scale=65535.0, segment_on=0)
        assert shape == (500, 500)
        measured.append(
            measure_in_tiles(
                read,
                shape,
                tile=256,
                margin=40,
                smoothing=1.0,
                minimum_pixels=50,
                read_channels=rest,
            )
        )

    assert measured[0].objects_found == planted
    assert [item.area for item in measured[1].objects] == [
        item.area for item in measured[0].objects
    ]
    assert [item.channel_means for item in measured[1].objects] == [
        item.channel_means for item in measured[0].objects
    ]


def test_a_stain_in_another_channel_is_measured_inside_the_same_objects() -> None:
    """Segment where the shapes are, measure where the stain was recorded, tile by tile."""
    image, planted = _planted(400, 400, 14, 12, 3)
    # A second channel that is bright only in the lower half of the field, so the objects
    # there and the objects above them have to come back with different means.
    stain = np.full_like(image, 0.10)
    stain[200:, :] = 0.60
    stain = np.clip(stain + np.random.default_rng(1).normal(0, 0.005, stain.shape), 0.0, 1.0)

    def read_channels(rows: slice, columns: slice) -> NDArray[np.float64]:
        return np.stack([stain[rows, columns]])

    measured = measure_in_tiles(
        _reader(image),
        image.shape,
        tile=128,
        margin=40,
        smoothing=1.0,
        minimum_pixels=50,
        read_channels=read_channels,
    )

    assert measured.objects_found == planted
    assert all(len(item.channel_means) == 1 for item in measured.objects)
    high = [item for item in measured.objects if item.centroid_row > 212]
    low = [item for item in measured.objects if item.centroid_row < 188]
    assert high
    assert low
    assert all(item.channel_means[0] == pytest.approx(0.60, abs=0.01) for item in high)
    assert all(item.channel_means[0] == pytest.approx(0.10, abs=0.01) for item in low)


def test_the_tiled_channel_means_match_the_whole_image(tmp_path: Path) -> None:
    """The same stack measured whole and in tiles gives each object the same stain reading."""
    image, _ = _planted(360, 360, 10, 14, 4)
    generator = np.random.default_rng(2)
    stain = np.clip(image * 0.4 + generator.normal(0.2, 0.01, image.shape), 0.0, 1.0)
    path = tmp_path / "stack.tif"
    tifffile.imwrite(
        path,
        (np.stack([image, stain]) * 65535).astype(np.uint16),
        photometric="minisblack",
        compression=None,
    )

    read, shape, read_channels = memory_mapped_reader(path, scale=65535.0)
    assert read_channels is not None
    tiled = measure_in_tiles(
        read, shape, tile=128, margin=48, smoothing=1.0, read_channels=read_channels
    )

    labels, _ = segment(
        image, smoothing=1.0, minimum_pixels=50, exclude_border=False, split_touching=True
    )
    whole = describe_objects(labels, image, limit=1000, channels=[stain])

    assert len(tiled.objects) == len(whole)
    by_place = {
        (round(item.centroid_row), round(item.centroid_column)): item.channel_means[0]
        for item in whole
    }
    for item in tiled.objects:
        place = (round(item.centroid_row), round(item.centroid_column))
        assert place in by_place
        # Not exact: 16-bit pixels against floats, and a slightly different threshold.
        assert item.channel_means[0] == pytest.approx(by_place[place], abs=2e-3)


def test_a_stack_stored_with_the_channels_last_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "rowsfirst.tif"
    tifffile.imwrite(
        path,
        np.zeros((64, 64, 3), dtype=np.uint16),
        photometric="minisblack",
        compression=None,
    )
    with pytest.raises(ValueError, match="channels first"):
        memory_mapped_reader(path, scale=65535.0)
