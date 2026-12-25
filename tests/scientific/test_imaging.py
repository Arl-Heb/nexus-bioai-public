"""Image measures against their definitions and against images with known objects."""

import gc
import tracemalloc
from collections import Counter
from dataclasses import replace
from datetime import date
from itertools import pairwise
from pathlib import Path

import imageio.v3 as iio
import numpy as np
import pandas as pd
import pytest
import tifffile
from numpy.typing import NDArray
from pydantic import ValidationError
from scipy import ndimage
from skimage.filters import threshold_otsu

from nexus.core.errors import InvalidInputError
from nexus.datasets import images as images_module
from nexus.datasets.images import SampleImage, load_images
from nexus.datasets.manifest import (
    DatasetManifest,
    FileRole,
    Imaging,
    ManifestFile,
    PlaneOrder,
    Projection,
    StackAxis,
)
from nexus.datasets.synthetic_images import (
    METADATA_NAME,
    SyntheticImageConfig,
    SyntheticImages,
    generate_images,
)
from nexus.engines.base import EngineInputs
from nexus.engines.imaging import illumination as illumination_module
from nexus.engines.imaging.analysis import (
    describe_objects,
    dice,
    flatten_background,
    focus_score,
    segment,
    signal_to_noise,
)
from nexus.engines.imaging.calibration import measure_bleed
from nexus.engines.imaging.engine import REFERENCE_EXPOSURE_MS, ImagingEngine
from nexus.engines.imaging.illumination import CROWDED, estimate_field, field_blocks
from nexus.engines.imaging.schemas import ImagingConfig, ImagingResult
from nexus.engines.imaging.tracking import Track, growth_over_frames

pytestmark = pytest.mark.scientific


def labelled(plane: NDArray[np.float64], *, split: bool = True) -> NDArray[np.int32]:
    """Segment with the settings these tests use throughout."""
    labels, _ = segment(
        plane, smoothing=1.0, minimum_pixels=30, exclude_border=False, split_touching=split
    )
    return labels


def written(tmp_path: Path, data: SyntheticImages) -> dict[str, Path]:
    data.write(tmp_path)
    return {name: tmp_path / name for name in [*data.planes, METADATA_NAME]}


def circle(size: int, row: float, column: float, radius: float) -> NDArray[np.bool_]:
    rows, columns = np.mgrid[0:size, 0:size]
    return np.asarray((rows - row) ** 2 + (columns - column) ** 2 <= radius**2, dtype=bool)


def test_focus_falls_as_an_image_is_blurred() -> None:
    """The variance of the Laplacian is a blur measure, so blurring must lower it."""
    sharp = np.asarray(circle(128, 64, 64, 20), dtype=float)
    scores = [focus_score(ndimage.gaussian_filter(sharp, sigma)) for sigma in (0, 1, 2, 4)]
    assert scores == sorted(scores, reverse=True)
    assert scores[0] > scores[-1] * 10


def test_signal_to_noise_matches_its_definition() -> None:
    generator = np.random.default_rng(0)
    plane = generator.normal(0.2, 0.05, (200, 200))
    foreground = circle(200, 100, 100, 40)
    plane[foreground] += 0.5
    computed = signal_to_noise(plane, foreground)
    expected = (plane[foreground].mean() - plane[~foreground].mean()) / plane[~foreground].std()
    assert computed == pytest.approx(expected)
    # Half a standard deviation of noise over a 0.5 signal is about ten.
    assert computed == pytest.approx(10, abs=1)


def test_otsu_separates_two_intensities() -> None:
    """On an image with two intensities, the threshold must fall between them."""
    plane = np.full((64, 64), 0.2)
    plane[circle(64, 32, 32, 15)] = 0.8
    assert 0.2 < threshold_otsu(plane) < 0.8


def test_touching_objects_are_split_by_the_watershed() -> None:
    """Two overlapping discs are one connected region, and the watershed makes them two."""
    plane = np.zeros((128, 128))
    plane[circle(128, 64, 54, 18) | circle(128, 64, 78, 18)] = 1.0
    assert labelled(plane, split=False).max() == 1
    assert labelled(plane).max() == 2


def test_dice_is_one_for_identical_masks_and_zero_for_disjoint_ones() -> None:
    first = circle(64, 20, 20, 10)
    assert dice(first, first) == 1.0
    assert dice(first, circle(64, 50, 50, 10)) == 0.0
    # Half of one mask inside the other gives two thirds, by the definition.
    half = first.copy()
    half[:20, :] = False
    assert dice(first, half) == pytest.approx(2 * half.sum() / (first.sum() + half.sum()))


def test_the_top_hat_removes_a_gradient_and_keeps_the_objects() -> None:
    size = 128
    rows, _ = np.mgrid[0:size, 0:size]
    gradient = 0.5 * rows / size
    objects = circle(size, 30, 30, 8) | circle(size, 100, 100, 8)
    flattened = flatten_background(gradient + 0.4 * objects, radius=20)
    # The background varies far less afterwards, and both discs survive.
    assert float(flattened[~objects].std()) < float(gradient[~objects].std()) / 5
    assert float(flattened[objects].mean()) > 0.3
    assert labelled(flattened).max() == 2


def test_objects_and_areas_are_recovered_from_images_with_known_discs(tmp_path: Path) -> None:
    """The count must be exact, the mask must overlap, and areas must be close."""
    data = generate_images(SyntheticImageConfig(images=4, seed=3))
    images = load_images(data.manifest, written(tmp_path, data))
    for image in images:
        labels = labelled(image.pixels)
        objects = describe_objects(labels, image.pixels, 1000)
        planted = data.objects[image.name]
        assert len(objects) == len(planted), image.name
        assert dice(labels > 0, data.masks[image.name]) > 0.95
        measured = float(np.mean([item.area for item in objects]))
        expected = float(np.mean([np.pi * radius**2 for _, _, radius in planted]))
        # Blurring spreads each disc a little, so the measured area is slightly larger.
        assert expected <= measured <= expected * 1.15


def test_round_objects_have_low_eccentricity_and_high_solidity(tmp_path: Path) -> None:
    data = generate_images(SyntheticImageConfig(images=2, seed=5))
    image = load_images(data.manifest, written(tmp_path, data))[0]
    labels = labelled(image.pixels)
    objects = describe_objects(labels, image.pixels, 1000)
    assert max(item.eccentricity for item in objects) < 0.6
    assert min(item.solidity for item in objects) > 0.9
    # A disc's equivalent diameter is twice its radius.
    diameters = [item.equivalent_diameter for item in objects]
    assert np.mean(diameters) == pytest.approx(2 * 7.0, abs=1.5)


def test_the_planted_group_difference_is_found(tmp_path: Path) -> None:
    data = generate_images(SyntheticImageConfig(images=20, seed=7, extra_objects=12))
    result = ImagingEngine().run(
        ImagingConfig(group_column="condition", first_group="case", second_group="control"),
        EngineInputs(manifest=data.manifest, files=written(tmp_path, data)),
    )
    parsed = ImagingResult.model_validate(result.result.model_dump())
    counts = next(item for item in parsed.comparisons if item.measure == "object_count")
    assert counts.q_value is not None
    assert counts.q_value < 0.05
    assert counts.difference > 0
    # Shape measures were not changed, so they must not come out significant.
    shapes = [
        item
        for item in parsed.comparisons
        if item.measure in ("mean_eccentricity", "mean_solidity")
    ]
    assert all(item.q_value is not None and item.q_value > 0.05 for item in shapes)


def test_the_comparison_is_calibrated_when_nothing_was_planted(tmp_path: Path) -> None:
    """With the two groups generated identically, findings must be rare, not absent."""
    seeds = range(8)
    with_findings, counts = 0, []
    for seed in seeds:
        data = generate_images(SyntheticImageConfig(images=12, seed=seed, extra_objects=0))
        result = ImagingEngine().run(
            ImagingConfig(group_column="condition", first_group="case", second_group="control"),
            EngineInputs(manifest=data.manifest, files=written(tmp_path / str(seed), data)),
        )
        parsed = ImagingResult.model_validate(result.result.model_dump())
        with_findings += any(
            item.q_value is not None and item.q_value < 0.05 for item in parsed.comparisons
        )
        found = next(item for item in parsed.comparisons if item.measure == "object_count")
        assert found.p_value is not None
        counts.append(found.p_value)
    assert with_findings <= len(seeds) // 4
    assert min(counts) > 0.05


def test_a_comparison_needs_a_group_column_that_exists(tmp_path: Path) -> None:
    data = generate_images(SyntheticImageConfig(images=4))
    files = written(tmp_path, data)
    with pytest.raises(InvalidInputError, match="no column"):
        ImagingEngine().run(
            ImagingConfig(group_column="nothing", first_group="a", second_group="b"),
            EngineInputs(manifest=data.manifest, files=files),
        )
    with pytest.raises(InvalidInputError, match="at least 3"):
        ImagingEngine().run(
            ImagingConfig(group_column="condition", first_group="case", second_group="nobody"),
            EngineInputs(manifest=data.manifest, files=files),
        )


def test_a_misspelt_group_column_is_refused_after_the_first_image(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The run reads the images one at a time, so it must not read six to find a typo."""
    data = generate_images(SyntheticImageConfig(images=6))
    files = written(tmp_path, data)
    read = images_module._read_image
    counted = []

    def counting(*arguments: object, **keywords: object) -> object:
        counted.append(arguments[0])
        return read(*arguments, **keywords)  # type: ignore[arg-type]

    monkeypatch.setattr(images_module, "_read_image", counting)
    with pytest.raises(InvalidInputError, match="no column"):
        ImagingEngine().run(
            ImagingConfig(group_column="nothing", first_group="a", second_group="b"),
            EngineInputs(manifest=data.manifest, files=files),
        )
    assert len(counted) == 1


def test_the_images_are_measured_one_at_a_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Nothing the run keeps may hold a picture: a gallery must not be bounded by memory."""
    data = generate_images(SyntheticImageConfig(images=5))
    files = written(tmp_path, data)
    alive: list[int] = []
    read = images_module._read_image

    def counting(*arguments: object, **keywords: object) -> object:
        alive.append(sum(1 for item in gc.get_objects() if isinstance(item, SampleImage)))
        return read(*arguments, **keywords)  # type: ignore[arg-type]

    monkeypatch.setattr(images_module, "_read_image", counting)
    parsed = ImagingResult.model_validate(
        ImagingEngine().run(ImagingConfig(), EngineInputs(data.manifest, files)).result.model_dump()
    )
    assert parsed.image_count == 5
    # One image is being measured while the next is read; none of the earlier ones is kept.
    assert max(alive) <= 1


def test_a_bigger_gallery_does_not_cost_more_memory(tmp_path: Path) -> None:
    """The object count above can stay at one while an array is kept somewhere else, so measure
    the bytes too: four images and sixteen of the same size must peak at the same figure.
    """
    peaks: dict[int, float] = {}
    for count in (4, 16):
        data = generate_images(
            SyntheticImageConfig(images=count, size=512, objects=3, extra_objects=0, radius=6)
        )
        files = written(tmp_path / str(count), data)
        manifest = data.manifest
        del data
        tracemalloc.start()
        try:
            ImagingEngine().run(ImagingConfig(), EngineInputs(manifest, files))
            peaks[count] = tracemalloc.get_traced_memory()[1] / 1e6
        finally:
            tracemalloc.stop()
    kept = 16 * 512 * 512 * 8 / 1e6
    assert peaks[16] < peaks[4] + 4.0
    assert peaks[16] < kept / 2


def run(tmp_path: Path, data: SyntheticImages, **changes: object) -> ImagingResult:
    result = ImagingEngine().run(
        ImagingConfig(**changes),
        EngineInputs(manifest=data.manifest, files=written(tmp_path, data)),
    )
    return ImagingResult.model_validate(result.result.model_dump())


def test_the_objects_a_result_carries_come_from_every_image(tmp_path: Path) -> None:
    """They used to be the first 2,000, which are the first images in stream order.

    In a grouped study that can be one group's images alone, and every object-level figure is
    drawn from this list. 30 images of 120 objects give 3,707 objects; thinned evenly, all 30
    images keep 50 to 76 places each.
    """
    data = generate_images(SyntheticImageConfig(images=30, objects=120, size=640, seed=4))
    result = run(tmp_path, data)
    assert result.object_count > 2000
    assert result.reported_objects < result.object_count
    seen = Counter(item.image for item in result.objects)
    assert len(seen) == result.image_count
    # No image is left with a token handful while another keeps hundreds.
    assert max(seen.values()) < 3 * min(seen.values())


def _edge_against_middle(parsed: ImagingResult, size: int) -> float:
    """How bright an object near the edge of the frame reads against one near the middle."""
    middle, edge = [], []
    for item in parsed.objects:
        away = float(np.hypot(item.centroid_row - size / 2, item.centroid_column - size / 2))
        if away < size * 0.2:
            middle.append(item.mean_intensity)
        elif away > size * 0.42:
            edge.append(item.mean_intensity)
    return float(np.mean(edge) / np.mean(middle))


def test_a_field_estimated_from_the_images_puts_the_corners_back(tmp_path: Path) -> None:
    """With the corners lit at 60 per cent of the middle, an object at the edge reads 12 per cent
    dim. The field read off the images themselves puts it back, within the 4 per cent the
    generator's own background slope costs.
    """
    data = generate_images(
        SyntheticImageConfig(images=20, seed=5, size=256, objects=25, illumination_falloff=0.4)
    )
    plain = run(tmp_path, data)
    corrected = run(tmp_path, data, estimate_flat_field=True)

    assert not plain.estimated_field
    assert corrected.estimated_field
    assert corrected.field_crowding == 0.0
    dim = _edge_against_middle(plain, 256)
    put_back = _edge_against_middle(corrected, 256)
    assert dim < 0.90
    assert abs(put_back - 1.0) < 0.06
    assert any("estimated from the images, not photographed" in note for note in corrected.warnings)


def test_the_estimate_cannot_tell_the_lighting_from_an_uneven_background(tmp_path: Path) -> None:
    """The honest cost, and the reason a photographed field is still better: with the lighting
    already even, the estimate divides out the background's own slope and over-corrects.
    """
    data = generate_images(
        SyntheticImageConfig(images=20, seed=5, size=256, objects=25, illumination_falloff=0.0)
    )
    plain = run(tmp_path, data)
    corrected = run(tmp_path, data, estimate_flat_field=True)

    assert abs(_edge_against_middle(plain, 256) - 1.0) < 0.03
    assert _edge_against_middle(corrected, 256) > 1.02
    assert any("whatever else held still" in note for note in corrected.warnings)


def test_a_field_is_not_estimated_from_too_few_images(tmp_path: Path) -> None:
    data = generate_images(
        SyntheticImageConfig(images=8, seed=5, size=256, objects=25, illumination_falloff=0.4)
    )
    parsed = run(tmp_path, data, estimate_flat_field=True)
    assert not parsed.estimated_field
    assert any("Only 8 images were read" in note for note in parsed.warnings)


def _gallery(
    count: int, size: int, objects: int, radius: float, *, fixed: bool, seed: int = 11
) -> list[NDArray[np.float64]]:
    """Discs on an evenly lit background, placed afresh each image or left where they were.

    The generator refuses to pack discs this tightly, which is itself the point: an image set
    crowded enough to break the estimate is not one it can make.
    """
    generator = np.random.default_rng(seed)
    rows, columns = np.mgrid[0:size, 0:size].astype(float)
    planes: list[NDArray[np.float64]] = []
    places: list[tuple[float, float]] = []
    for _ in range(count):
        if not fixed or not places:
            places = [
                (generator.uniform(0, size), generator.uniform(0, size)) for _ in range(objects)
            ]
        mask = np.zeros((size, size), dtype=bool)
        for row, column in places:
            mask |= (rows - row) ** 2 + (columns - column) ** 2 <= radius**2
        plane = ndimage.gaussian_filter(0.12 + 0.45 * mask, 1.5)
        planes.append(np.clip(plane + generator.normal(0, 0.01, plane.shape), 0.0, 1.0))
    return planes


def test_the_estimate_knows_when_the_objects_are_what_it_measured() -> None:
    """Measured: every gallery the estimate recovered the field from scored 0.000 crowding, and
    every one it failed on scored 0.034 or more. Discs that cover the frame, or never move, are
    the two ways to fail it.
    """
    sparse = estimate_field(
        [field_blocks([plane]) for plane in _gallery(40, 256, 25, 7.0, fixed=False)], (256, 256)
    )
    crowded = estimate_field(
        [field_blocks([plane]) for plane in _gallery(40, 256, 60, 16.0, fixed=False)], (256, 256)
    )
    still = estimate_field(
        [field_blocks([plane]) for plane in _gallery(40, 256, 60, 7.0, fixed=True)], (256, 256)
    )
    assert sparse.crowding == 0.0
    assert sparse.usable
    assert crowded.crowding > CROWDED
    assert not crowded.usable
    assert still.crowding > CROWDED
    assert not still.usable


def test_a_crowded_set_is_refused_rather_than_corrected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A field made of the objects' shadow is worse than no correction, so the run refuses it.

    The threshold is moved to nothing here because the generator cannot pack discs tightly
    enough to cross the real one; what is being checked is the run's answer to a field it was
    told not to trust.
    """
    monkeypatch.setattr(illumination_module, "CROWDED", -1.0)
    data = generate_images(
        SyntheticImageConfig(images=20, seed=5, size=256, objects=25, illumination_falloff=0.4)
    )
    parsed = run(tmp_path, data, estimate_flat_field=True)
    assert not parsed.estimated_field
    assert parsed.field_crowding is not None
    assert any("bright in more than half the images" in note for note in parsed.warnings)


def test_the_estimate_holds_one_image_at_a_time(tmp_path: Path) -> None:
    """The field costs a second read of the files, not a second copy of the gallery in memory."""
    data = generate_images(
        SyntheticImageConfig(images=20, seed=5, size=512, objects=25, illumination_falloff=0.4)
    )
    files = written(tmp_path, data)
    gc.collect()
    tracemalloc.start()
    ImagingEngine().run(
        ImagingConfig(estimate_flat_field=True),
        EngineInputs(manifest=data.manifest, files=files),
    )
    peak = tracemalloc.get_traced_memory()[1] / 1e6
    tracemalloc.stop()
    # 20 planes of 512 squared would be 42 MB on their own.
    assert peak < 30.0


def test_a_stated_pixel_size_converts_areas_and_lengths(tmp_path: Path) -> None:
    """A disc of radius 7 pixels at 0.5 micrometres a pixel is about 38 square micrometres."""
    data = generate_images(SyntheticImageConfig(images=2, seed=11, pixel_size_um=0.5))
    parsed = run(tmp_path, data)
    assert parsed.scaled_images == parsed.image_count == 2
    for report in parsed.images:
        assert report.pixel_size_um == 0.5
        assert report.mean_area_um2 == pytest.approx(report.mean_area * 0.25)
    expected = np.pi * 7.0**2 * 0.25
    measured = float(np.mean([item.area_um2 for item in parsed.objects]))
    assert expected <= measured <= expected * 1.2
    for item in parsed.objects:
        assert item.equivalent_diameter_um == pytest.approx(item.equivalent_diameter * 0.5)
        assert item.perimeter_um == pytest.approx(item.perimeter * 0.5)


def test_objects_per_square_millimetre_follows_the_area_of_the_field(tmp_path: Path) -> None:
    data = generate_images(SyntheticImageConfig(images=2, seed=12, size=256, pixel_size_um=1.0))
    parsed = run(tmp_path, data)
    field_mm2 = 256 * 256 * 1.0 / 1e6
    for report in parsed.images:
        assert report.objects_per_square_mm == pytest.approx(report.object_count / field_mm2)


def test_the_configuration_supplies_a_scale_the_metadata_lacks(tmp_path: Path) -> None:
    data = generate_images(SyntheticImageConfig(images=2, seed=13))
    assert all(
        image.pixel_size_um is None for image in load_images(data.manifest, written(tmp_path, data))
    )
    parsed = run(tmp_path, data, pixel_size_um=0.2)
    assert [report.pixel_size_um for report in parsed.images] == [0.2, 0.2]
    assert parsed.scaled_images == 2


def test_without_a_scale_nothing_is_reported_in_micrometres(tmp_path: Path) -> None:
    data = generate_images(SyntheticImageConfig(images=2, seed=14))
    parsed = run(tmp_path, data)
    assert parsed.scaled_images == 0
    assert all(report.mean_area_um2 is None for report in parsed.images)
    assert all(item.area_um2 is None for item in parsed.objects)
    assert any("every measurement here is in pixels" in warning for warning in parsed.warnings)


def test_groups_are_compared_in_micrometres_when_every_image_has_a_scale(tmp_path: Path) -> None:
    data = generate_images(SyntheticImageConfig(images=8, seed=15, pixel_size_um=0.5))
    parsed = run(
        tmp_path,
        data,
        group_column="condition",
        first_group="case",
        second_group="control",
    )
    measures = {item.measure for item in parsed.comparisons}
    assert "mean_area_um2" in measures
    assert "mean_area" not in measures
    unscaled = generate_images(SyntheticImageConfig(images=8, seed=15))
    plain = run(
        tmp_path / "plain",
        unscaled,
        group_column="condition",
        first_group="case",
        second_group="control",
    )
    assert "mean_area" in {item.measure for item in plain.comparisons}


def stacked(
    tmp_path: Path,
    data: SyntheticImages,
    projection: Projection,
    planes_are: StackAxis = StackAxis.UNSTATED,
    plane_index: int | None = None,
) -> EngineInputs:
    """Write each generated image as a two-plane stack: the image, and a dimmer copy."""
    directory = tmp_path / "stacks"
    directory.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, plane in data.planes.items():
        stem = f"{Path(name).stem}.tif"
        pair = np.stack([plane, plane * 0.5])
        iio.imwrite(directory / stem, (pair * 65535).astype(np.uint16))
        files[stem] = directory / stem
    data.metadata.assign(image=[f"{Path(name).stem}.tif" for name in data.planes]).to_csv(
        directory / METADATA_NAME, index=False, lineterminator="\n"
    )
    files[METADATA_NAME] = directory / METADATA_NAME
    manifest = data.manifest.model_copy(
        update={
            "imaging": Imaging(
                projection=projection, planes_are=planes_are, plane_index=plane_index
            ),
            "files": [
                *(
                    ManifestFile(name=name, role=FileRole.IMAGE)
                    for name in files
                    if name != METADATA_NAME
                ),
                ManifestFile(name=METADATA_NAME, role=FileRole.SAMPLE_METADATA),
            ],
        }
    )
    return EngineInputs(manifest=manifest, files=files)


def test_a_maximum_projection_measures_the_brightest_plane_and_says_so(tmp_path: Path) -> None:
    data = generate_images(SyntheticImageConfig(images=2, seed=17))
    flat = ImagingResult.model_validate(
        ImagingEngine()
        .run(ImagingConfig(), EngineInputs(manifest=data.manifest, files=written(tmp_path, data)))
        .result.model_dump()
    )
    result = ImagingResult.model_validate(
        ImagingEngine()
        .run(ImagingConfig(), stacked(tmp_path, data, Projection.MAXIMUM))
        .result.model_dump()
    )
    assert result.projection == "maximum"
    assert result.stacked_images == 2
    assert any("stacks of 2 planes" in warning for warning in result.warnings)
    # The brighter plane is the original image, so the projection measures the same objects.
    assert [report.object_count for report in result.images] == [
        report.object_count for report in flat.images
    ]


def test_flattening_a_stack_says_whether_the_planes_were_depths_or_moments(
    tmp_path: Path,
) -> None:
    """A maximum over depths is standard; over moments it measures no moment."""
    data = generate_images(SyntheticImageConfig(images=2, seed=17))
    unstated = ImagingResult.model_validate(
        ImagingEngine()
        .run(ImagingConfig(), stacked(tmp_path / "unstated", data, Projection.MAXIMUM))
        .result.model_dump()
    )
    assert unstated.planes_are == "unstated"
    assert any("depths or moments" in warning for warning in unstated.warnings)

    depths = ImagingResult.model_validate(
        ImagingEngine()
        .run(
            ImagingConfig(),
            stacked(tmp_path / "depths", data, Projection.MAXIMUM, StackAxis.DEPTH),
        )
        .result.model_dump()
    )
    assert depths.planes_are == "depth"
    assert not any("depths or moments" in warning for warning in depths.warnings)
    assert any("maximum projection of depth planes" in method for method in depths.methods)
    # Saying what the planes are changes nothing about the measurement itself.
    assert [report.object_count for report in depths.images] == [
        report.object_count for report in unstated.images
    ]

    # A time series may have a frame chosen, and the result says the frame is all it describes.
    frames = ImagingResult.model_validate(
        ImagingEngine()
        .run(
            ImagingConfig(),
            stacked(tmp_path / "frames", data, Projection.PLANE, StackAxis.TIME, plane_index=0),
        )
        .result.model_dump()
    )
    assert frames.planes_are == "time"
    assert any("nothing about how the objects moved" in warning for warning in frames.warnings)


def test_a_time_series_cannot_be_flattened_into_one_plane() -> None:
    """Averaging a moving object is a smear, and a maximum over moments is of no moment."""
    with pytest.raises(ValidationError, match="measurement of no moment"):
        Imaging(projection=Projection.MAXIMUM, planes_are=StackAxis.TIME)
    with pytest.raises(ValidationError, match="measurement of no moment"):
        Imaging(projection=Projection.MEAN, planes_are=StackAxis.TIME)
    # A chosen frame, or a file with one plane, is allowed.
    assert Imaging(projection=Projection.PLANE, plane_index=3, planes_are=StackAxis.TIME)
    assert Imaging(planes_are=StackAxis.TIME).projection is Projection.SINGLE_PLANE


def test_a_stack_without_a_projection_is_refused(tmp_path: Path) -> None:
    data = generate_images(SyntheticImageConfig(images=2, seed=18))
    with pytest.raises(InvalidInputError, match="failed validation") as raised:
        ImagingEngine().run(ImagingConfig(), stacked(tmp_path, data, Projection.SINGLE_PLANE))
    codes = {issue["code"] for issue in raised.value.details}
    assert codes == {"unsupported_shape"}


def test_a_scale_in_the_file_measures_the_same_as_one_in_the_metadata(tmp_path: Path) -> None:
    """The two routes must reach the same micrometres, or one of them is wrong."""
    stated = generate_images(SyntheticImageConfig(images=2, seed=11, pixel_size_um=0.5))
    by_metadata = run(tmp_path / "stated", stated)

    # The same images, written as TIFFs whose tags state 20,000 pixels per centimetre,
    # which is 0.5 micrometres a pixel, and with no pixel size in the metadata.
    silent = generate_images(SyntheticImageConfig(images=2, seed=11))
    directory = tmp_path / "tagged"
    files = written(directory, silent)
    renamed: dict[str, Path] = {}
    for name, path in files.items():
        if not name.endswith(".png"):
            # The metadata table matches rows to images by file name, so it is renamed too.
            path.write_text(path.read_text(encoding="utf-8").replace(".png", ".tif"))
            renamed[name] = path
            continue
        target = path.with_suffix(".tif")
        tifffile.imwrite(
            target,
            iio.imread(path),
            resolution=(20000.0, 20000.0),
            resolutionunit="CENTIMETER",
        )
        renamed[target.name] = target
    manifest = silent.manifest.model_copy(
        update={
            "files": [
                file.model_copy(update={"name": file.name.replace(".png", ".tif")})
                for file in silent.manifest.files
            ]
        }
    )
    result = ImagingEngine().run(ImagingConfig(), EngineInputs(manifest=manifest, files=renamed))
    by_file = ImagingResult.model_validate(result.result.model_dump())

    assert by_file.scaled_images == by_metadata.scaled_images == 2
    assert [report.pixel_size_um for report in by_file.images] == [0.5, 0.5]
    assert [report.mean_area_um2 for report in by_file.images] == pytest.approx(
        [report.mean_area_um2 for report in by_metadata.images]
    )
    assert any("TIFF resolution tag" in line for line in by_file.methods)


def _stained(**changes: object) -> SyntheticImages:
    settings: dict[str, object] = {
        "images": 8,
        "seed": 2,
        "stain": 0.3,
        "stain_contrast": 0.6,
        "pixel_size_um": 0.5,
    }
    return generate_images(SyntheticImageConfig(**(settings | changes)))


def test_a_stain_is_measured_in_its_own_channel(tmp_path: Path) -> None:
    """The planted stain is 60% brighter in the affected group and sits in channel 1 alone."""
    data = _stained()
    parsed = run(tmp_path, data, segmentation_channel=0)
    assert parsed.channel_count == 3
    assert parsed.segmentation_channel == 0
    inside = {channel.channel: channel.mean_object_intensity for channel in parsed.channels}
    outside = {channel.channel: channel.mean_background_intensity for channel in parsed.channels}
    assert inside[1] > outside[1] * 10, "the stain is where the objects are and nowhere else"
    assert inside[2] == pytest.approx(0.0, abs=0.02), "the third channel holds nothing"
    for report in parsed.images:
        assert len(report.channel_means) == 3
    for item in parsed.objects:
        assert len(item.channel_means) == 3
        assert item.channel_means[1] > item.channel_means[2]


def test_the_stain_difference_is_found_and_the_shape_channel_shows_none(tmp_path: Path) -> None:
    data = _stained()
    parsed = run(
        tmp_path,
        data,
        segmentation_channel=0,
        group_column="condition",
        first_group="case",
        second_group="control",
    )
    by_measure = {item.measure: item for item in parsed.comparisons}
    stain = by_measure["mean_object_intensity_channel_1"]
    assert stain.q_value is not None
    assert stain.q_value < 0.01
    assert stain.first_mean / stain.second_mean == pytest.approx(1.6, rel=0.15), (
        "the planted contrast, recovered through the segmentation and the measurement"
    )
    shapes = by_measure["mean_object_intensity_channel_0"]
    assert shapes.q_value is not None
    assert shapes.q_value > 0.05, "nothing was planted in the channel that shows the shapes"
    empty = by_measure["mean_object_intensity_channel_2"]
    assert empty.p_value is None, "an empty channel cannot be compared, and is not pretended to"


def test_a_stain_on_the_objects_does_not_change_which_objects_are_found(tmp_path: Path) -> None:
    """Here the stain sits on the discs, so the mean of the channels segments them just as well."""
    data = _stained()
    on_shapes = run(tmp_path / "shapes", data, segmentation_channel=0)
    on_mean = run(tmp_path / "mean", data)
    assert on_shapes.object_count == on_mean.object_count
    planted = sum(int(row) for row in data.metadata["planted_objects"])
    assert on_shapes.object_count == pytest.approx(planted, rel=0.2)
    assert on_shapes.images[0].mean_object_intensity != pytest.approx(
        on_mean.images[0].mean_object_intensity, rel=0.05
    )


def test_the_channel_segmented_decides_what_counts_as_an_object() -> None:
    """A channel that holds something the others do not is where the setting earns its keep."""
    rows, columns = np.mgrid[0:128, 0:128]
    shapes = np.full((128, 128), 0.05)
    for centre in (32, 96):
        shapes[(rows - centre) ** 2 + (columns - 32) ** 2 <= 100] = 0.8
    stain = np.full((128, 128), 0.05)
    # A bright patch where there is no object at all, as a speck of debris fluorescing is.
    stain[(rows - 64) ** 2 + (columns - 96) ** 2 <= 100] = 0.9

    settings = {
        "smoothing": 1.0,
        "minimum_pixels": 30,
        "exclude_border": True,
        "split_touching": True,
    }
    found_on_shapes, _ = segment(shapes, **settings)  # type: ignore[arg-type]
    found_on_mean, _ = segment(
        np.mean([shapes, stain, np.zeros_like(shapes)], axis=0),
        **settings,  # type: ignore[arg-type]
    )
    assert len(describe_objects(found_on_shapes, shapes, 100)) == 2
    assert len(describe_objects(found_on_mean, shapes, 100)) == 3, "the debris is counted too"

    # Measured on the two real objects, the stain channel is at the background level, which is
    # the answer a stain that is not there should give.
    measured = describe_objects(found_on_shapes, shapes, 100, [shapes, stain])
    assert [round(item.channel_means[1], 2) for item in measured] == [0.05, 0.05]


def test_asking_for_a_channel_an_image_does_not_have_is_refused(tmp_path: Path) -> None:
    data = generate_images(SyntheticImageConfig(images=2, seed=3))
    with pytest.raises(InvalidInputError, match="segment channel 1"):
        run(tmp_path, data, segmentation_channel=1)


PROVENANCE = {
    "run_id": "11111111-1111-4111-8111-111111111111",
    "dataset": {"version": 1, "files": []},
    "code": {"version": "0.1.0", "git_commit": None, "uncommitted_changes": False},
    "environment": {"python": "3.12.0", "platform": "linux", "packages": {}},
    "config": {},
}


def test_the_report_names_the_channels(tmp_path: Path) -> None:
    data = _stained()
    result = run(tmp_path, data, segmentation_channel=0)
    report = ImagingEngine().render_report(
        result.model_dump(),
        data.manifest,
        {
            "run_id": "11111111-1111-4111-8111-111111111111",
            "dataset": {"version": 1, "files": []},
            "code": {"version": "0.1.0", "git_commit": None, "uncommitted_changes": False},
            "environment": {"python": "3.12.0", "platform": "linux", "packages": {}},
            "config": {},
        },
    )
    assert "## Channels" in report
    assert "Enrichment" in report
    assert "objects were found in channel 0" in report
    assert "not an amount of anything" in report


def test_objects_are_followed_through_the_frames_they_were_planted_in(tmp_path: Path) -> None:
    """The planted discs move at known speeds; the tracks should be those speeds."""
    from nexus.datasets.images import read_planes
    from nexus.engines.imaging.analysis import describe_objects, segment
    from nexus.engines.imaging.tracking import MIN_TRACK_FRAMES, link

    config = SyntheticImageConfig(
        images=2, size=256, objects=12, extra_objects=0, frames=8, step=4.0, wander=1.0, seed=7
    )
    data = generate_images(config)
    data.write(tmp_path)
    name = next(iter(data.planes))
    frames = read_planes(tmp_path / name)
    assert frames.shape == (8, 256, 256)
    centroids, areas = [], []
    for plane in frames:
        labels, _ = segment(
            plane, smoothing=1.0, minimum_pixels=30, exclude_border=True, split_touching=True
        )
        found = describe_objects(labels, plane, 5000)
        centroids.append(
            np.array([[item.centroid_row, item.centroid_column] for item in found]).reshape(-1, 2)
        )
        areas.append(np.array([item.area for item in found], dtype=float))
    tracks = [track for track in link(centroids, areas, 12.0) if track.length >= MIN_TRACK_FRAMES]

    planted = data.tracks[name]
    assert len(tracks) == len(planted)
    # Every disc that started inside the frame has a track that starts where it did.
    starts = np.array([path[0] for path in planted])
    for track in tracks:
        if track.first_frame:
            continue
        gaps = np.hypot(starts[:, 0] - track.rows[0], starts[:, 1] - track.columns[0])
        assert gaps.min() < 3.0
    planted_steps = [
        float(np.hypot(*np.subtract(path[index + 1], path[index])))
        for path in planted
        for index in range(len(path) - 1)
    ]
    measured = float(np.mean([track.mean_step for track in tracks]))
    assert measured == pytest.approx(float(np.mean(planted_steps)), abs=0.5)
    # The discs travel in a straight line with a little wander, so the paths should be nearly
    # straight; an object standing still would score near zero here.
    assert float(np.median([track.straightness for track in tracks])) > 0.8


def test_two_objects_are_not_left_fighting_over_one_place() -> None:
    """The pairing is global: the nearer object takes the place and the other keeps its track."""
    from nexus.engines.imaging.tracking import link

    first = np.array([[0.0, 0.0], [0.0, 4.0]])
    # Both objects are nearest to the first of these, which a rule deciding one object at a
    # time would give to whichever it happened to consider first.
    second = np.array([[0.0, 3.0], [0.0, 10.0]])
    third = np.array([[0.0, 6.0], [0.0, 16.0]])
    sizes = [np.array([100.0, 100.0]) for _ in range(3)]
    tracks = link([first, second, third], sizes, maximum_step=8.0)
    assert len(tracks) == 2
    assert [track.length for track in tracks] == [3, 3]
    # The cheapest pairing over the pair as a whole, not the cheapest for either alone.
    assert sorted(round(track.rows[0] + track.columns[0], 1) for track in tracks) == [0.0, 4.0]
    assert sorted(round(track.columns[-1], 1) for track in tracks) == [6.0, 16.0]


def _growing(seed: int, growth: float, frames: int = 14) -> SyntheticImages:
    return generate_images(
        SyntheticImageConfig(
            images=2,
            seed=seed,
            size=384,
            objects=12,
            extra_objects=0,
            radius=9.0,
            frames=frames,
            step=2.0,
            wander=0.5,
            growth_per_frame=growth,
            pixel_size_um=0.5,
        )
    )


def test_the_rate_an_object_grows_at_is_the_rate_it_was_drawn_growing_at(
    tmp_path: Path,
) -> None:
    """A disc whose radius grows 0.3 pixels a frame gains about 21 pixels of area a frame over
    this series. Measured over four series each way, the median rate came out at 19.8 against
    that, and -13.2 against -13.3 for discs shrinking at 0.3.
    """
    parsed = run(
        tmp_path,
        _growing(1, 0.3),
        track_objects=True,
        maximum_step_px=12.0,
        exclude_border_objects=True,
    )
    growth = parsed.growth
    assert growth is not None
    assert growth.tracks >= 10
    assert 15.0 < growth.median_area_per_frame_px < 25.0
    assert growth.p_value < 0.01
    # A pixel is half a micrometre, so an area per frame is a quarter of the pixel figure.
    assert growth.median_area_per_frame_um2 == pytest.approx(growth.median_area_per_frame_px * 0.25)
    assert all(track.area_per_frame_px is not None for track in parsed.tracks if track.frames >= 5)


def test_discs_drawn_shrinking_are_reported_shrinking(tmp_path: Path) -> None:
    parsed = run(
        tmp_path,
        _growing(1, -0.3),
        track_objects=True,
        maximum_step_px=12.0,
        exclude_border_objects=True,
    )
    growth = parsed.growth
    assert growth is not None
    assert -20.0 < growth.median_area_per_frame_px < -8.0
    assert growth.p_value < 0.01


def test_discs_that_keep_their_size_are_not_called_growing(tmp_path: Path) -> None:
    """Over 24 generated galleries with nothing growing, none was called at p<0.05 and the
    largest median rate was 0.19 pixels of area a frame. Two of those galleries are pinned here.
    """
    for seed in (20, 21):
        parsed = run(
            tmp_path,
            _growing(seed, 0.0),
            track_objects=True,
            maximum_step_px=12.0,
            exclude_border_objects=True,
        )
        growth = parsed.growth
        assert growth is not None
        assert abs(growth.median_area_per_frame_px) < 1.0
        assert growth.p_value > 0.05


def test_a_rate_read_with_the_edge_of_the_frame_in_it_is_warned_about(tmp_path: Path) -> None:
    """An object drifting out of view shrinks as it goes, which reads as a rate."""
    parsed = run(
        tmp_path,
        _growing(1, 0.0),
        track_objects=True,
        maximum_step_px=12.0,
        exclude_border_objects=False,
    )
    assert parsed.growth is not None
    assert not parsed.excluded_border_objects
    assert any("edge of a frame were kept" in note for note in parsed.warnings)


def test_a_track_too_short_for_a_line_has_no_rate() -> None:
    track = Track(
        identifier=1,
        first_frame=0,
        frames=(0, 1, 2),
        rows=(0.0, 1.0, 2.0),
        columns=(0.0, 0.0, 0.0),
        areas=(10.0, 20.0, 30.0),
    )
    assert track.area_per_frame is None
    assert growth_over_frames([track]) is None


def test_the_frames_a_track_spent_out_of_sight_cost_it_only_those_moments() -> None:
    """The fit uses the frame numbers, not their order, so a gap is a gap and not a jump."""
    gapped = Track(
        identifier=1,
        first_frame=0,
        frames=(0, 1, 2, 7, 8),
        rows=tuple(float(index) for index in range(5)),
        columns=(0.0,) * 5,
        areas=(100.0, 110.0, 120.0, 170.0, 180.0),
    )
    assert gapped.area_per_frame == pytest.approx(10.0)


def test_a_track_ends_where_the_object_moves_further_than_a_link_is_allowed() -> None:
    """A gap is never closed, because closing one decides that nothing happened in between."""
    from nexus.engines.imaging.tracking import link

    places = [np.array([[0.0, value]]) for value in (0.0, 5.0, 40.0, 45.0)]
    sizes = [np.array([100.0]) for _ in places]
    tracks = link(places, sizes, maximum_step=10.0)
    assert [track.length for track in tracks] == [2, 2]
    assert [track.first_frame for track in tracks] == [0, 2]


def test_the_engine_reports_the_paths_and_says_what_a_link_was_allowed(tmp_path: Path) -> None:
    """The whole way through: a time series in, tracks and a report section out."""
    data = generate_images(
        SyntheticImageConfig(
            images=2,
            size=256,
            objects=12,
            extra_objects=0,
            frames=8,
            step=4.0,
            wander=1.0,
            seed=7,
            pixel_size_um=0.5,
        )
    )
    parsed = run(tmp_path, data, track_objects=True, maximum_step_px=12.0)
    assert parsed.planes_are == "time"
    assert parsed.tracked_images == 2
    assert parsed.track_count >= 20
    assert parsed.maximum_step_px == 12.0
    assert parsed.tracks
    for track in parsed.tracks:
        assert track.frames >= 3
        assert track.mean_step_um == pytest.approx(track.mean_step_px * 0.5)
        assert 0.0 <= track.straightness <= 1.0
        assert len(track.rows) == len(track.columns) == track.frames
    report = ImagingEngine().render_report(parsed.model_dump(), data.manifest, PROVENANCE)
    assert "## Movement between frames" in report
    assert "A link between two frames was allowed up to 12 pixels" in report
    assert any("Hungarian" in line for line in parsed.methods)


def test_following_objects_is_refused_where_the_planes_are_not_moments(tmp_path: Path) -> None:
    """Depths of one moment hold no movement, and a flat image holds no frames."""
    stack = generate_images(
        SyntheticImageConfig(images=2, size=256, objects=8, extra_objects=0, frames=5, seed=3)
    )
    depths = stack.manifest.model_copy(
        update={
            "imaging": Imaging(
                projection=Projection.PLANE, plane_index=0, planes_are=StackAxis.DEPTH
            )
        }
    )
    with pytest.raises(InvalidInputError, match="planes are moments"):
        ImagingEngine().run(
            ImagingConfig(track_objects=True),
            EngineInputs(manifest=depths, files=written(tmp_path, stack)),
        )
    flat = generate_images(SyntheticImageConfig(images=2, seed=5))
    timed = flat.manifest.model_copy(
        update={"imaging": Imaging(planes_are=StackAxis.TIME)},
    )
    with pytest.raises(InvalidInputError, match="more than one plane"):
        ImagingEngine().run(
            ImagingConfig(track_objects=True),
            EngineInputs(manifest=timed, files=written(tmp_path / "flat", flat)),
        )


def test_a_dataset_of_volumes_is_measured_like_any_other(tmp_path: Path) -> None:
    """NIfTI in, the same segmentation out, with the scale read from the voxel size."""
    import nibabel as nib

    from nexus.datasets.manifest import (
        Access,
        Biology,
        DatasetManifest,
        MetadataColumns,
        Modality,
        Source,
        Study,
    )

    generator = np.random.default_rng(3)
    rows, columns = np.mgrid[0:128, 0:128]
    planted = {}
    names = []
    for index in range(4):
        count = 8 + 4 * (index % 2)
        data = np.full((128, 128, 4), 3000, dtype=np.uint16)
        placed: list[tuple[int, int]] = []
        while len(placed) < count:
            row, column = (int(value) for value in generator.integers(14, 114, 2))
            if any(abs(row - other) < 20 and abs(column - last) < 20 for other, last in placed):
                continue
            placed.append((row, column))
            data[..., 2][(rows - row) ** 2 + (columns - column) ** 2 <= 36] = 55_000
        volume = nib.Nifti1Image(data, np.eye(4))
        volume.header.set_zooms((0.5, 0.5, 2.0))
        volume.header.set_xyzt_units("mm")
        name = f"volume_{index}.nii"
        nib.save(volume, tmp_path / name)
        names.append(name)
        planted[name] = count
    pd.DataFrame({"image": names}).to_csv(tmp_path / "meta.csv", index=False)
    manifest = DatasetManifest(
        dataset_id="nifti-volumes",
        name="Volumes",
        description="Computer-generated volumes with a known number of bright spheres.",
        source=Source(repository="synthetic", retrieved_at=date(2026, 12, 23)),
        access=Access(classification="synthetic", license_or_terms="Generated by NEXUS BioAI"),
        biology=Biology(organism="synthetic", modality=Modality.IMAGING),
        imaging=Imaging(projection=Projection.MAXIMUM, planes_are=StackAxis.DEPTH),
        study=Study(design="Simulated volumes", sample_count=4),
        metadata_columns=MetadataColumns(sample_id="image"),
        files=[
            *(ManifestFile(name=name, role=FileRole.IMAGE) for name in names),
            ManifestFile(name="meta.csv", role=FileRole.SAMPLE_METADATA),
        ],
    )
    files = {name: tmp_path / name for name in [*names, "meta.csv"]}
    result = ImagingResult.model_validate(
        ImagingEngine().run(ImagingConfig(), EngineInputs(manifest, files)).result.model_dump()
    )

    assert result.image_count == 4
    assert result.stacked_images == 4
    assert result.scaled_images == 4
    found = {report.image: report.object_count for report in result.images}
    assert found == planted
    for report in result.images:
        # 0.5 millimetre voxels, stated in the file and not guessed from anything.
        assert report.pixel_size_um == pytest.approx(500.0)
    assert any("NIfTI voxel size" in line for line in result.methods)


def test_the_named_moment_of_a_series_is_the_one_measured(tmp_path: Path) -> None:
    """A four-dimensional file holds a series. Each moment has its own count, so the
    engine's answer shows which one it measured, rather than an average of all of them."""
    import nibabel as nib

    from nexus.datasets.manifest import (
        Access,
        Biology,
        DatasetManifest,
        MetadataColumns,
        Modality,
        Source,
        Study,
    )

    rows, columns = np.mgrid[0:128, 0:128]
    # Moment 0 holds 3 spheres, moment 1 holds 6, moment 2 holds 9.
    counts = [3, 6, 9]
    data = np.full((128, 128, 4, 3), 3000, dtype=np.uint16)
    for moment, count in enumerate(counts):
        for index in range(count):
            row = 20 + 30 * (index // 3)
            column = 20 + 30 * (index % 3)
            data[..., 2, moment][(rows - row) ** 2 + (columns - column) ** 2 <= 36] = 55_000
    volume = nib.Nifti1Image(data, np.eye(4))
    volume.header.set_zooms((0.5, 0.5, 2.0, 2000.0))
    volume.header.set_xyzt_units("mm", "msec")
    nib.save(volume, tmp_path / "series.nii")
    pd.DataFrame({"image": ["series.nii"]}).to_csv(tmp_path / "meta.csv", index=False)

    def dataset_with(time_index: int | None) -> DatasetManifest:
        return DatasetManifest(
            dataset_id="nifti-series",
            name="A series of volumes",
            description="One computer-generated file holding three moments.",
            source=Source(repository="synthetic", retrieved_at=date(2026, 12, 23)),
            access=Access(classification="synthetic", license_or_terms="Generated by NEXUS BioAI"),
            biology=Biology(organism="synthetic", modality=Modality.IMAGING),
            imaging=Imaging(
                projection=Projection.MAXIMUM, planes_are=StackAxis.DEPTH, time_index=time_index
            ),
            study=Study(design="Simulated series", sample_count=1),
            metadata_columns=MetadataColumns(sample_id="image"),
            files=[
                ManifestFile(name="series.nii", role=FileRole.IMAGE),
                ManifestFile(name="meta.csv", role=FileRole.SAMPLE_METADATA),
            ],
        )

    files = {name: tmp_path / name for name in ["series.nii", "meta.csv"]}
    # Without a moment named, the file is refused rather than flattened across both axes.
    with pytest.raises(InvalidInputError, match="failed validation") as refusal:
        ImagingEngine().run(ImagingConfig(), EngineInputs(dataset_with(None), files))
    assert "3 moments and 4 depths" in str(refusal.value.details)

    for moment, count in enumerate(counts):
        result = ImagingResult.model_validate(
            ImagingEngine()
            .run(ImagingConfig(), EngineInputs(dataset_with(moment), files))
            .result.model_dump()
        )
        assert [report.object_count for report in result.images] == [count]
        assert result.images[0].pixel_size_um == pytest.approx(500.0)
    # The warning says what was left unmeasured, and how far apart the moments are.
    measured = ImagingResult.model_validate(
        ImagingEngine()
        .run(ImagingConfig(), EngineInputs(dataset_with(1), files))
        .result.model_dump()
    )
    assert any(
        "3 moments, 2 s apart" in notice and "moment 1 was measured" in notice
        for notice in measured.warnings
    )


def test_a_five_channel_image_is_measured_in_every_channel(tmp_path: Path) -> None:
    """A microscope with five detectors writes a stack, not an RGB image."""
    from nexus.datasets.manifest import (
        Access,
        Biology,
        DatasetManifest,
        MetadataColumns,
        Modality,
        Source,
        Study,
    )

    size = 128
    rows, columns = np.mgrid[0:size, 0:size]
    objects = np.zeros((size, size), dtype=bool)
    for row in (30, 70, 100):
        for column in (30, 70, 100):
            objects |= (rows - row) ** 2 + (columns - column) ** 2 <= 49
    brightness = [0.9, 0.6, 0.3, 0.15, 0.0]
    names = []
    for index in range(2):
        stack = np.stack(
            [np.where(objects, 0.08 + level, 0.08).astype(np.float32) for level in brightness]
        )
        name = f"cells_{index}.tif"
        tifffile.imwrite(tmp_path / name, (stack * 65535).astype(np.uint16))
        names.append(name)
    pd.DataFrame({"image": names}).to_csv(tmp_path / "meta.csv", index=False)

    manifest = DatasetManifest(
        dataset_id="five-channels",
        name="Five channels",
        description="Computer-generated images with the same objects in five channels.",
        source=Source(repository="synthetic", retrieved_at=date(2026, 12, 23)),
        access=Access(classification="synthetic", license_or_terms="Generated by NEXUS BioAI"),
        biology=Biology(organism="synthetic", modality=Modality.IMAGING),
        imaging=Imaging(
            planes_are=StackAxis.CHANNEL,
            channel_names=["DAPI", "GFP", "RFP", "Cy5", "empty"],
        ),
        study=Study(design="Simulated channels", sample_count=2),
        metadata_columns=MetadataColumns(sample_id="image"),
        files=[
            *(ManifestFile(name=name, role=FileRole.IMAGE) for name in names),
            ManifestFile(name="meta.csv", role=FileRole.SAMPLE_METADATA),
        ],
    )
    files = {name: tmp_path / name for name in [*names, "meta.csv"]}
    result = ImagingResult.model_validate(
        ImagingEngine().run(ImagingConfig(), EngineInputs(manifest, files)).result.model_dump()
    )

    assert result.channel_count == 5
    # Read as channels, not as a stack: nothing was flattened, so no image counts as stacked.
    assert result.stacked_images == 0
    assert [len(report.channel_means) for report in result.images] == [5, 5]
    assert [report.object_count for report in result.images] == [9, 9]
    assert [channel.name for channel in result.channels] == [
        "DAPI",
        "GFP",
        "RFP",
        "Cy5",
        "empty",
    ]
    # Enrichment falls with the planted brightness, and the empty channel shows none.
    enrichment = [channel.enrichment for channel in result.channels]
    assert enrichment == sorted(enrichment, reverse=True)
    assert enrichment[0] > 5
    assert enrichment[-1] == pytest.approx(1.0, abs=0.01)
    report = ImagingEngine().render_report(result.model_dump(), manifest, PROVENANCE)
    assert "0 (DAPI)" in report


def test_planes_that_are_channels_are_not_flattened_by_a_projection() -> None:
    from nexus.datasets.manifest import Imaging as ImagingBlock

    with pytest.raises(ValidationError, match="neither stain"):
        ImagingBlock(projection=Projection.MAXIMUM, planes_are=StackAxis.CHANNEL)
    with pytest.raises(ValidationError, match="planes have to be channels"):
        ImagingBlock(channel_names=["DAPI", "GFP"])


def test_a_stack_of_too_many_planes_is_not_read_as_channels(tmp_path: Path) -> None:
    """Twenty planes called channels is a depth series mislabelled, not a spectral image."""
    from nexus.datasets.images import check_images
    from nexus.datasets.manifest import (
        Access,
        Biology,
        DatasetManifest,
        Modality,
        Source,
        Study,
    )

    stack = np.zeros((20, 32, 32), dtype=np.uint16)
    tifffile.imwrite(tmp_path / "deep.tif", stack)
    manifest = DatasetManifest(
        dataset_id="too-many",
        name="Too many",
        description="A twenty-plane stack whose manifest calls the planes channels.",
        source=Source(repository="synthetic", retrieved_at=date(2026, 12, 23)),
        access=Access(classification="synthetic", license_or_terms="Generated by NEXUS BioAI"),
        biology=Biology(organism="synthetic", modality=Modality.IMAGING),
        imaging=Imaging(planes_are=StackAxis.CHANNEL),
        study=Study(design="Simulated", sample_count=None),
        metadata_columns=None,
        files=[ManifestFile(name="deep.tif", role=FileRole.IMAGE)],
    )
    check = check_images(manifest, {"deep.tif": tmp_path / "deep.tif"})
    assert "too_many_channels" in {issue.code for issue in check.errors}


def _channels_and_depths(
    tmp_path: Path, order: str, *, depths: int = 3, channels: int = 4
) -> tuple[DatasetManifest, dict[str, Path], str]:
    """Four channels by three depths. Channel n holds n objects, each on a single depth."""
    from nexus.datasets.manifest import Access, Biology, Modality, Source, Study

    size = 128
    rows, columns = np.mgrid[0:size, 0:size]
    stack = np.full((channels, depths, size, size), 2000, dtype=np.uint16)
    for channel in range(channels):
        for index in range(channel):
            centre_row, centre_column = 20 + 25 * index, 20 + 25 * channel
            disc = (rows - centre_row) ** 2 + (columns - centre_column) ** 2 <= 81
            stack[channel, index % depths][disc] = 50000
    flat = (
        stack.reshape(channels * depths, size, size)
        if order == "channel_major"
        else np.swapaxes(stack, 0, 1).reshape(channels * depths, size, size)
    )
    name = "cells.tif"
    tmp_path.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(tmp_path / name, flat)
    manifest = DatasetManifest(
        dataset_id="channels-and-depths",
        name="Channels and depths",
        description="A generated file holding four channels, each three planes deep.",
        source=Source(repository="synthetic", retrieved_at=date(2026, 12, 23)),
        access=Access(classification="synthetic", license_or_terms="Generated by NEXUS BioAI"),
        biology=Biology(organism="synthetic", modality=Modality.IMAGING),
        imaging=Imaging(
            planes_are=StackAxis.CHANNEL,
            projection=Projection.MAXIMUM,
            depths_per_channel=depths,
            plane_order=PlaneOrder(order),
            channel_names=["DAPI", "GFP", "RFP", "Cy5"],
        ),
        study=Study(design="Simulated channels and depths", sample_count=1),
        files=[ManifestFile(name=name, role=FileRole.IMAGE)],
    )
    return manifest, {name: tmp_path / name}, name


def _bright_objects(image: SampleImage) -> list[int]:
    """How many planted discs each channel holds, counted by bright area."""
    return [round(float((channel > 0.5).sum()) / 254) for channel in image.channel_pixels]


@pytest.mark.parametrize("order", ["channel_major", "depth_major"])
def test_a_file_of_channels_and_depths_is_read_as_both(tmp_path: Path, order: str) -> None:
    manifest, files, _ = _channels_and_depths(tmp_path / order, order)
    image = load_images(manifest, files)[0]

    assert (image.channels, image.planes) == (4, 3)
    assert len(image.channel_pixels) == 4
    assert _bright_objects(image) == [0, 1, 2, 3], "every depth of every channel was read"

    result = ImagingResult.model_validate(
        ImagingEngine()
        .run(ImagingConfig(segmentation_channel=3), EngineInputs(manifest, files))
        .result.model_dump()
    )
    assert result.channel_count == 4
    assert result.images[0].object_count == 3
    assert [channel.name for channel in result.channels] == ["DAPI", "GFP", "RFP", "Cy5"]
    assert any("4 channels of 3 depths each" in warning for warning in result.warnings)


def test_which_axis_runs_first_cannot_be_guessed_from_the_pixels(tmp_path: Path) -> None:
    """Read the wrong way round, the same file gives different channels. Hence the manifest."""
    manifest, files, _ = _channels_and_depths(tmp_path, "depth_major")
    document = manifest.model_dump(mode="json")
    document["imaging"]["plane_order"] = "channel_major"
    misread = load_images(DatasetManifest.model_validate(document), files)[0]
    assert _bright_objects(misread) == [2, 1, 2, 1]


def test_one_depth_of_every_channel_can_be_asked_for(tmp_path: Path) -> None:
    manifest, files, _ = _channels_and_depths(tmp_path, "depth_major")
    document = manifest.model_dump(mode="json")
    document["imaging"]["projection"] = Projection.PLANE.value
    document["imaging"]["plane_index"] = 0
    image = load_images(DatasetManifest.model_validate(document), files)[0]
    # Each channel's objects sit on depths 0, 1, 2 in turn, so depth 0 holds one of each.
    assert _bright_objects(image) == [0, 1, 1, 1]


def test_planes_that_do_not_divide_into_channels_are_refused(tmp_path: Path) -> None:
    from nexus.datasets.images import check_images

    manifest, files, _ = _channels_and_depths(tmp_path, "channel_major")
    document = manifest.model_dump(mode="json")
    document["imaging"]["depths_per_channel"] = 5
    refused = check_images(DatasetManifest.model_validate(document), files)
    assert [issue.code for issue in refused.errors] == ["planes_do_not_divide"]
    assert "12 planes cannot be 5 depths" in refused.errors[0].message


def test_both_axes_have_to_be_named_together() -> None:
    from nexus.datasets.manifest import Imaging as ImagingBlock

    with pytest.raises(ValidationError, match="planes_are' to channel"):
        ImagingBlock(depths_per_channel=3, projection=Projection.MAXIMUM)
    with pytest.raises(ValidationError, match="needs a projection over the"):
        ImagingBlock(depths_per_channel=3, planes_are=StackAxis.CHANNEL)
    # Not refused: a manifest written out and read back carries plane_order whether it means
    # anything or not, so refusing it there would make every round trip invalid.
    assert ImagingBlock(plane_order=PlaneOrder.DEPTH_MAJOR).depths_per_channel is None


def _two_channels(
    tmp_path: Path,
    bleed: NDArray[np.float64],
    exposures: list[float],
    gains: list[float],
) -> tuple[DatasetManifest, dict[str, Path]]:
    """Nine shapes in channel 0, three stained in channel 1, mixed by measured = bleed @ true. Kept
    dim so nothing clips.
    """
    from nexus.datasets.manifest import (
        Access,
        Biology,
        MetadataColumns,
        Modality,
        Source,
        Study,
    )

    size = 160
    rows, columns = np.mgrid[0:size, 0:size]

    def discs(centres: list[tuple[int, int]]) -> NDArray[np.bool_]:
        mask = np.zeros((size, size), dtype=bool)
        for row, column in centres:
            mask |= (rows - row) ** 2 + (columns - column) ** 2 <= 100
        return mask

    shapes = discs([(row, column) for row in (30, 80, 130) for column in (30, 80, 130)])
    stained = discs([(30, 30), (80, 80), (130, 130)])
    tmp_path.mkdir(parents=True, exist_ok=True)
    names: list[str] = []
    table: list[dict[str, object]] = []
    for index, (exposure, gain) in enumerate(zip(exposures, gains, strict=True)):
        true = np.stack([np.where(shapes, 0.20, 0.02), np.where(stained, 0.16, 0.016)])
        measured = (bleed @ true.reshape(2, -1)).reshape(2, size, size)
        measured = measured * (exposure / 100.0) * gain
        name = f"cells_{index}.tif"
        tifffile.imwrite(tmp_path / name, (measured * 65535).astype(np.uint16))
        names.append(name)
        table.append(
            {
                "image": name,
                "exposure_ms": exposure,
                "gain": gain,
                "condition": "case" if index % 2 else "control",
            }
        )
    pd.DataFrame(table).to_csv(tmp_path / "meta.csv", index=False)
    manifest = DatasetManifest(
        dataset_id="bleed-through",
        name="Bleed-through",
        description="Generated two-channel images, one channel recorded partly in the other.",
        source=Source(repository="synthetic", retrieved_at=date(2026, 12, 23)),
        access=Access(classification="synthetic", license_or_terms="Generated by NEXUS BioAI"),
        biology=Biology(organism="synthetic", modality=Modality.IMAGING),
        imaging=Imaging(planes_are=StackAxis.CHANNEL, channel_names=["shape", "stain"]),
        study=Study(design="Simulated bleed-through", sample_count=len(names)),
        metadata_columns=MetadataColumns(sample_id="image"),
        files=[
            *(ManifestFile(name=name, role=FileRole.IMAGE) for name in names),
            ManifestFile(name="meta.csv", role=FileRole.SAMPLE_METADATA),
        ],
    )
    return manifest, {name: tmp_path / name for name in [*names, "meta.csv"]}


def _measured(
    manifest: DatasetManifest, files: dict[str, Path], **changes: object
) -> ImagingResult:
    config = ImagingConfig(segmentation_channel=0, **changes)
    return ImagingResult.model_validate(
        ImagingEngine().run(config, EngineInputs(manifest, files)).result.model_dump()
    )


def test_unmixing_recovers_what_the_stain_channel_really_held(tmp_path: Path) -> None:
    """30% bleed. Truth is (3 x 0.16 + 6 x 0.016) / 9 = 0.064 over a background of 0.016, so 4x.
    Mixed, it reads 5.6x.
    """
    bleed = np.array([[1.0, 0.0], [0.30, 1.0]])
    manifest, files = _two_channels(tmp_path, bleed, [100.0] * 4, [1.0] * 4)

    recorded = _measured(manifest, files)
    assert recorded.channels[1].mean_object_intensity == pytest.approx(0.124, abs=0.002)
    assert recorded.channels[1].enrichment == pytest.approx(5.64, abs=0.05)

    unmixed = _measured(manifest, files, bleed_matrix=[[1.0, 0.0], [0.30, 1.0]])
    assert unmixed.channels[1].mean_object_intensity == pytest.approx(0.064, abs=0.002)
    assert unmixed.channels[1].mean_background_intensity == pytest.approx(0.016, abs=0.002)
    assert unmixed.channels[1].enrichment == pytest.approx(4.0, abs=0.05)
    # The channel that bleeds into the other is itself untouched by the correction.
    assert unmixed.channels[0].mean_object_intensity == pytest.approx(0.2, abs=0.002)
    assert any("solving the stated bleed matrix" in line for line in unmixed.methods)


def test_a_bleed_matrix_that_is_not_true_moves_signal_and_says_so(tmp_path: Path) -> None:
    """Nothing measures the matrix, so the honest guard is what a wrong one does."""
    manifest, files = _two_channels(tmp_path, np.eye(2), [100.0] * 4, [1.0] * 4)
    wrong = _measured(manifest, files, bleed_matrix=[[1.0, 0.0], [0.30, 1.0]])
    assert wrong.channels[1].mean_object_intensity == pytest.approx(0.033, abs=0.002)
    assert any("negative intensity at" in warning for warning in wrong.warnings)


def test_exposure_and_gain_are_divided_out_when_asked(tmp_path: Path) -> None:
    manifest, files = _two_channels(
        tmp_path, np.eye(2), [50.0, 200.0, 50.0, 200.0], [1.0, 1.0, 2.0, 2.0]
    )
    recorded = _measured(manifest, files)
    means = [report.mean_object_intensity for report in recorded.images]
    assert means == pytest.approx([0.1, 0.4, 0.2, 0.8], abs=0.005), "four different brightnesses"
    assert any("not comparable between them" in warning for warning in recorded.warnings)
    assert [report.exposure_ms for report in recorded.images] == [50.0, 200.0, 50.0, 200.0]

    scaled = _measured(manifest, files, normalise_exposure=True)
    levelled = [report.mean_object_intensity for report in scaled.images]
    assert levelled == pytest.approx([0.2] * 4, abs=0.005), "the same sample, now the same number"
    assert any(f"{REFERENCE_EXPOSURE_MS:g} ms and gain 1" in line for line in scaled.methods)
    # The object count cannot change: Otsu's threshold does not care about a scale factor.
    assert [report.object_count for report in scaled.images] == [
        report.object_count for report in recorded.images
    ]


def test_groups_photographed_differently_are_called_out(tmp_path: Path) -> None:
    manifest, files = _two_channels(tmp_path, np.eye(2), [50.0, 200.0] * 4, [1.0] * 8)
    result = _measured(
        manifest, files, group_column="condition", first_group="case", second_group="control"
    )
    assert any("how they were photographed" in warning for warning in result.warnings)


def test_normalising_without_a_stated_exposure_is_refused(tmp_path: Path) -> None:
    manifest, files = _two_channels(tmp_path, np.eye(2), [100.0] * 4, [1.0] * 4)
    table = pd.read_csv(files["meta.csv"]).drop(columns=["exposure_ms", "gain"])
    table.to_csv(files["meta.csv"], index=False)
    with pytest.raises(InvalidInputError, match="neither exposure_ms nor gain"):
        _measured(manifest, files, normalise_exposure=True)


def test_a_bleed_matrix_has_to_describe_the_channels_it_is_given() -> None:
    with pytest.raises(ValidationError, match="must be square"):
        ImagingConfig(bleed_matrix=[[1.0, 0.0, 0.0], [0.1, 1.0, 0.0]])
    with pytest.raises(ValidationError, match="diagonal of a bleed matrix is 1"):
        ImagingConfig(bleed_matrix=[[0.9, 0.1], [0.1, 1.0]])
    with pytest.raises(ValidationError, match="a bleed share is between"):
        ImagingConfig(bleed_matrix=[[1.0, 0.8], [0.1, 1.0]])
    # A matrix at the limit of what each share may be is still accepted, and still invertible:
    # with every off-diagonal under a half, no pair of channels records the same mixture.
    assert ImagingConfig(bleed_matrix=[[1.0, 0.49], [0.49, 1.0]]).bleed_matrix


def test_a_bleed_matrix_of_the_wrong_size_is_refused_at_the_image(tmp_path: Path) -> None:
    manifest, files = _two_channels(tmp_path, np.eye(2), [100.0] * 4, [1.0] * 4)
    with pytest.raises(InvalidInputError, match="describes 3 channels"):
        _measured(
            manifest,
            files,
            bleed_matrix=[[1.0, 0.1, 0.0], [0.1, 1.0, 0.0], [0.0, 0.0, 1.0]],
        )


def _controls(
    tmp_path: Path,
    bleed: NDArray[np.float64],
    *,
    channels: int = 3,
    noise: float = 0.0,
    flat: tuple[int, ...] = (),
    seed: int = 3,
    exposures: tuple[float, ...] = (),
) -> tuple[DatasetManifest, dict[str, Path], list[SampleImage]]:
    """One control per channel, with measured = bleed @ true. Channels in `flat` get a control that
    failed to stain.
    """
    from nexus.datasets.manifest import (
        Access,
        Biology,
        MetadataColumns,
        Modality,
        Source,
        Study,
    )

    size = 160
    rows, columns = np.mgrid[0:size, 0:size]
    generator = np.random.default_rng(seed)
    tmp_path.mkdir(parents=True, exist_ok=True)
    names: list[str] = []
    table: list[dict[str, object]] = []
    for channel in range(channels):
        mask = np.zeros((size, size), dtype=bool)
        if channel not in flat:
            for index in range(3):
                centre = (40 + 35 * channel, 40 + 30 * index)
                mask |= (rows - centre[0]) ** 2 + (columns - centre[1]) ** 2 <= 144
        true = np.full((channels, size, size), 0.01)
        true[channel] = np.where(mask, 0.30, 0.01)
        measured = (bleed @ true.reshape(channels, -1)).reshape(channels, size, size)
        if exposures:
            # How long the control was photographed for, as a multiple of the others.
            measured = measured * exposures[channel]
        if noise:
            measured = measured + generator.normal(0.0, noise, measured.shape)
        name = f"control_{channel}.tif"
        tifffile.imwrite(
            tmp_path / name,
            np.clip(measured * 65535, 0, 65535).astype(np.uint16),
            photometric="minisblack",
        )
        names.append(name)
        table.append({"image": name, "stained_channel": channel})
    pd.DataFrame(table).to_csv(tmp_path / "controls.csv", index=False)
    manifest = DatasetManifest(
        dataset_id="bleed-controls",
        name="Bleed controls",
        description="Generated single-stain controls, one for each channel.",
        source=Source(repository="synthetic", retrieved_at=date(2026, 12, 23)),
        access=Access(classification="synthetic", license_or_terms="Generated by NEXUS BioAI"),
        biology=Biology(organism="synthetic", modality=Modality.IMAGING),
        imaging=Imaging(
            planes_are=StackAxis.CHANNEL,
            channel_names=[f"stain {index}" for index in range(channels)],
        ),
        study=Study(design="Single-stain controls", sample_count=len(names)),
        metadata_columns=MetadataColumns(sample_id="image"),
        files=[
            *(ManifestFile(name=name, role=FileRole.IMAGE) for name in names),
            ManifestFile(name="controls.csv", role=FileRole.SAMPLE_METADATA),
        ],
    )
    paths = {name: tmp_path / name for name in [*names, "controls.csv"]}
    loaded = load_images(manifest, paths, [])
    return manifest, paths, loaded


def _stains(images: list[SampleImage]) -> dict[str, int]:
    return {image.name: int(str(image.metadata["stained_channel"])) for image in images}


@pytest.mark.parametrize("noise", [0.0, 0.01])
def test_the_measured_matrix_is_the_one_the_controls_were_recorded_through(
    tmp_path: Path, noise: float
) -> None:
    """Single-stain controls recover the matrix they were photographed through."""
    planted = np.array([[1.00, 0.08, 0.00], [0.30, 1.00, 0.05], [0.00, 0.12, 1.00]])
    _, _, images = _controls(tmp_path / "controls", planted, noise=noise)

    measured = measure_bleed(images, _stains(images), channel_names=["a", "b", "c"])

    assert np.allclose(np.asarray(measured.matrix), planted, atol=0.01)
    assert [reading.stained_channel for reading in measured.readings] == [0, 1, 2]
    assert all(reading.contrast > 5.0 for reading in measured.readings)
    assert "Share of each channel" in measured.describe()
    assert measured.as_configuration()[0][0] == 1.0


def test_a_measured_matrix_corrects_the_images_it_was_measured_for(tmp_path: Path) -> None:
    """The matrix measured from controls, handed to a run, removes the bleed it describes."""
    planted = np.array([[1.0, 0.0], [0.3, 1.0]])
    _, _, controls = _controls(tmp_path / "controls", planted, channels=2)
    measured = measure_bleed(controls, _stains(controls))

    manifest, files = _two_channels(tmp_path / "study", planted, [100.0] * 4, [1.0] * 4)
    uncorrected = _measured(manifest, files)
    corrected = _measured(manifest, files, bleed_matrix=measured.as_configuration())

    # The study's own stain channel reads 0.16 inside its objects and 0.064 after the shape
    # channel's 30% is taken off it (decision 160); the measured matrix has to land there too.
    assert uncorrected.channels[1].mean_object_intensity > 0.10
    assert corrected.channels[1].mean_object_intensity == pytest.approx(0.064, abs=0.004)


def test_a_channel_without_a_control_cannot_be_measured(tmp_path: Path) -> None:
    """Leaving a column at the identity would be a claim, not a measurement."""
    planted = np.array([[1.00, 0.08, 0.00], [0.30, 1.00, 0.05], [0.00, 0.12, 1.00]])
    _, _, images = _controls(tmp_path / "controls", planted)
    stains = _stains(images)

    with pytest.raises(InvalidInputError, match="No usable control for channel 2"):
        measure_bleed(images[:2], {name: stains[name] for name in stains if name != images[2].name})


def test_a_control_that_did_not_stain_is_left_out_and_said_so(tmp_path: Path) -> None:
    """A control with nothing brighter than its background has measured nothing."""
    planted = np.array([[1.0, 0.0], [0.3, 1.0]])
    _, _, images = _controls(tmp_path / "controls", planted, channels=2, flat=(1,), noise=0.002)

    with pytest.raises(InvalidInputError) as refusal:
        measure_bleed(images, _stains(images))

    assert "channel_without_control" in str(refusal.value.details)


def test_a_control_has_to_say_which_channel_it_stains(tmp_path: Path) -> None:
    planted = np.array([[1.0, 0.0], [0.3, 1.0]])
    _, _, images = _controls(tmp_path / "controls", planted, channels=2)

    with pytest.raises(InvalidInputError, match="do not say which channel"):
        measure_bleed(images, {images[0].name: 0})


def test_two_controls_for_one_channel_are_averaged(tmp_path: Path) -> None:
    """A dim control counts as much as a bright one, because each becomes its own column."""
    planted = np.array([[1.0, 0.0], [0.3, 1.0]])
    _, _, images = _controls(tmp_path / "controls", planted, channels=2)
    twice = [*images, replace(images[0], name="repeat.tif")]
    stains = _stains(images) | {"repeat.tif": 0}

    measured = measure_bleed(twice, stains)

    assert any("measured on 2 controls" in note for note in measured.notes)
    assert abs(measured.matrix[1][0] - 0.3) < 0.01


def _illuminated(
    tmp_path: Path,
    *,
    falloff: float = 0.45,
    with_field: bool = True,
    dark: bool = True,
    channels: int = 1,
    field_channels: int | None = None,
    field_size: int | None = None,
    name_channels: bool = True,
) -> tuple[DatasetManifest, dict[str, Path]]:
    """Nine identical discs under uneven light: measured = true * field + dark."""
    from nexus.datasets.manifest import (
        Access,
        Biology,
        MetadataColumns,
        Modality,
        Source,
        Study,
    )

    size = 256
    rows, columns = np.mgrid[0:size, 0:size]
    centre = (size - 1) / 2
    field = 1.0 - falloff * (((rows - centre) ** 2 + (columns - centre) ** 2) / centre**2)
    offset = 0.02 if dark else 0.0
    tmp_path.mkdir(parents=True, exist_ok=True)
    names: list[str] = []
    table: list[dict[str, object]] = []
    for index in range(4):
        true = np.full((size, size), 0.05)
        for row in (40, 128, 216):
            for column in (40, 128, 216):
                true[(rows - row) ** 2 + (columns - column) ** 2 <= 169] = 0.5
        plane = true * field + offset
        stack = np.stack([plane] * channels) if channels > 1 else plane
        name = f"field_{index}.tif"
        tifffile.imwrite(
            tmp_path / name,
            np.clip(stack * 65535, 0, 65535).astype(np.uint16),
            photometric="minisblack",
        )
        names.append(name)
        table.append({"image": name, "condition": "case" if index % 2 else "control"})
    files = [ManifestFile(name=name, role=FileRole.IMAGE) for name in names]
    if with_field:
        width = field_size or size
        shaped = field[:width, :width] if width <= size else field
        flat = shaped * 0.6 + offset
        planes = field_channels if field_channels is not None else channels
        stack = np.stack([flat] * planes) if planes > 1 else flat
        tifffile.imwrite(
            tmp_path / "flat.tif",
            np.clip(stack * 65535, 0, 65535).astype(np.uint16),
            photometric="minisblack",
        )
        files.append(ManifestFile(name="flat.tif", role=FileRole.FLAT_FIELD))
        if dark:
            level = np.full((width, width), offset)
            stack = np.stack([level] * planes) if planes > 1 else level
            tifffile.imwrite(
                tmp_path / "dark.tif",
                (stack * 65535).astype(np.uint16),
                photometric="minisblack",
            )
            files.append(ManifestFile(name="dark.tif", role=FileRole.DARK_FIELD))
    pd.DataFrame(table).to_csv(tmp_path / "meta.csv", index=False)
    files.append(ManifestFile(name="meta.csv", role=FileRole.SAMPLE_METADATA))
    manifest = DatasetManifest(
        dataset_id="flat-field",
        name="Flat field",
        description="Generated images with a planted radial illumination gradient.",
        source=Source(repository="synthetic", retrieved_at=date(2026, 12, 23)),
        access=Access(classification="synthetic", license_or_terms="Generated by NEXUS BioAI"),
        biology=Biology(
            organism="synthetic",
            modality=Modality.IMAGING,
        ),
        imaging=Imaging(
            planes_are=StackAxis.CHANNEL if channels > 1 else StackAxis.UNSTATED,
            channel_names=[f"channel {index}" for index in range(channels)]
            if channels > 1 and name_channels
            else [],
        ),
        study=Study(design="Illumination gradient", sample_count=len(names)),
        metadata_columns=MetadataColumns(sample_id="image"),
        files=files,
    )
    return manifest, {file.name: tmp_path / file.name for file in files}


def _lit(manifest: DatasetManifest, files: dict[str, Path], **changes: object) -> ImagingResult:
    """Run over a greyscale gallery, which has no channel to segment on."""
    config = ImagingConfig(exclude_border_objects=False, **changes)
    return ImagingResult.model_validate(
        ImagingEngine().run(config, EngineInputs(manifest, files)).result.model_dump()
    )


def _spread(result: ImagingResult, image: str = "field_0.tif") -> float:
    """How much the same object's measured intensity depends on where in the field it sat."""
    means = [item.mean_intensity for item in result.objects if item.image == image]
    return (max(means) - min(means)) / float(np.mean(means))


@pytest.mark.parametrize("dark", [True, False])
def test_dividing_by_the_flat_field_levels_the_same_object_across_the_field(
    tmp_path: Path, dark: bool
) -> None:
    """Nine identical discs read differently across an uneven field, and the same after."""
    manifest, files = _illuminated(tmp_path / ("dark" if dark else "plain"), dark=dark)

    uncorrected = _lit(manifest, files, use_flat_field=False)
    corrected = _lit(manifest, files)

    assert [report.object_count for report in uncorrected.images] == [9, 9, 9, 9]
    assert [report.object_count for report in corrected.images] == [9, 9, 9, 9]
    assert _spread(uncorrected) > 0.4
    assert _spread(corrected) < 0.01
    assert corrected.flat_field == "flat.tif"
    assert corrected.dark_field == ("dark.tif" if dark else None)
    assert corrected.illumination_unevenness[0] > 1.0
    assert uncorrected.flat_field is None
    assert any("divided by the flat field" in line for line in corrected.methods)


def test_a_run_may_measure_the_images_as_the_detector_wrote_them(tmp_path: Path) -> None:
    """Turning the correction off says so, rather than silently leaving the field uneven."""
    manifest, files = _illuminated(tmp_path)

    result = _lit(manifest, files, use_flat_field=False)

    assert result.flat_field is None
    assert any("asked not to use it" in warning for warning in result.warnings)


def test_an_even_field_is_reported_as_even(tmp_path: Path) -> None:
    """Dividing by a flat field that barely varies adds its noise and little else."""
    manifest, files = _illuminated(tmp_path, falloff=0.002)

    result = _lit(manifest, files)

    assert result.illumination_unevenness[0] < 0.02
    assert any("was already even" in warning for warning in result.warnings)


def test_a_field_photographed_at_another_size_is_refused(tmp_path: Path) -> None:
    manifest, files = _illuminated(tmp_path, field_size=128)

    with pytest.raises(InvalidInputError, match="photographed at the same size"):
        _lit(manifest, files)


def test_a_field_has_to_state_every_channel(tmp_path: Path) -> None:
    """Illumination differs between wavelengths, so one plane cannot stand for three."""
    manifest, files = _illuminated(tmp_path, channels=3, field_channels=2, name_channels=False)

    with pytest.raises(InvalidInputError, match="Illumination differs between wavelengths"):
        _lit(manifest, files, segmentation_channel=0)

    # Where the manifest names its channels, the reader catches the same mistake first, and
    # says it in terms of the names.
    named, files = _illuminated(tmp_path / "named", channels=3, field_channels=2)
    with pytest.raises(InvalidInputError, match="failed validation"):
        _lit(named, files, segmentation_channel=0)


def test_each_channel_is_corrected_by_its_own_plane_of_the_field(tmp_path: Path) -> None:
    manifest, files = _illuminated(tmp_path, channels=3)

    result = _lit(manifest, files, segmentation_channel=0)

    assert len(result.illumination_unevenness) == 3
    assert _spread(result) < 0.01


def test_a_photographed_field_is_used_in_place_of_an_estimate(tmp_path: Path) -> None:
    """Asking for an estimate where the dataset already carries a field uses the field."""
    manifest, files = _illuminated(tmp_path / "set")
    parsed = _lit(manifest, files, estimate_flat_field=True)
    assert parsed.flat_field == "flat.tif"
    assert not parsed.estimated_field
    assert any("nothing was estimated from the images" in note for note in parsed.warnings)


def test_a_dark_field_without_a_flat_field_is_refused() -> None:
    """What the detector reads in the dark is only usable as part of a division."""
    from nexus.datasets.manifest import Access, Biology, MetadataColumns, Modality, Source, Study

    with pytest.raises(ValidationError, match="only usable beside a flat_field"):
        DatasetManifest(
            dataset_id="dark-only",
            name="Dark only",
            description="A gallery carrying a dark field and no flat field.",
            source=Source(repository="synthetic", retrieved_at=date(2026, 12, 23)),
            access=Access(classification="synthetic", license_or_terms="Generated"),
            biology=Biology(organism="synthetic", modality=Modality.IMAGING),
            imaging=Imaging(),
            study=Study(design="Broken", sample_count=1),
            metadata_columns=MetadataColumns(sample_id="image"),
            files=[
                ManifestFile(name="one.tif", role=FileRole.IMAGE),
                ManifestFile(name="dark.tif", role=FileRole.DARK_FIELD),
                ManifestFile(name="meta.csv", role=FileRole.SAMPLE_METADATA),
            ],
        )


def test_a_field_with_a_nearly_dark_corner_is_refused(tmp_path: Path) -> None:
    """Dividing by almost nothing multiplies that pixel's noise into every image."""
    manifest, files = _illuminated(tmp_path, falloff=0.999)

    with pytest.raises(InvalidInputError, match="multiplies the noise"):
        _lit(manifest, files)


def test_the_report_says_what_the_illumination_did(tmp_path: Path) -> None:
    manifest, files = _illuminated(tmp_path)
    engine = ImagingEngine()
    config = ImagingConfig(exclude_border_objects=False)
    output = engine.run(config, EngineInputs(manifest, files))

    provenance = {
        "run_id": "11111111-1111-4111-8111-111111111111",
        "dataset": {"version": 1, "files": [{"name": "flat.tif", "sha256": "a" * 64}]},
        "code": {"version": "0.1.0", "git_commit": None, "uncommitted_changes": False},
        "environment": {"python": "3.12.3", "platform": "linux", "packages": {}},
        "config": {},
    }
    report = engine.render_report(output.result.model_dump(), manifest, provenance)

    assert "## Illumination" in report
    assert "divided by the flat field flat.tif" in report
    assert "dark field dark.tif subtracted first" in report
    assert "No pixel was pushed above the top of the range" in report


def test_controls_photographed_at_different_settings_give_the_same_matrix(
    tmp_path: Path,
) -> None:
    """Each column is divided by its own stained channel, so the exposure cancels."""
    planted = np.array([[1.00, 0.08, 0.00], [0.30, 1.00, 0.05], [0.00, 0.12, 1.00]])
    _, _, together = _controls(tmp_path / "same", planted)
    _, _, apart = _controls(tmp_path / "varied", planted, exposures=(1.0, 2.0, 0.5))

    one = np.asarray(measure_bleed(together, _stains(together)).matrix)
    other = np.asarray(measure_bleed(apart, _stains(apart)).matrix)

    assert np.allclose(one, planted, atol=0.01)
    # The setting cancels exactly in the arithmetic; what is left is the camera's own integer
    # steps, which a brighter or dimmer exposure rounds differently.
    assert np.allclose(one, other, atol=1e-3)
    assert float(np.abs(one - other).max()) > 0


def test_a_control_photographed_too_brightly_is_left_out(tmp_path: Path) -> None:
    """A saturated stained channel reads smaller than it was, so every share reads larger."""
    planted = np.array([[1.00, 0.08, 0.00], [0.30, 1.00, 0.05], [0.00, 0.12, 1.00]])
    _, _, images = _controls(tmp_path / "bright", planted, exposures=(1.0, 1.0, 4.0))

    # Channel 2's only control is saturated, so it is left out, and the channel then has no
    # control at all: refused rather than guessed, and the refusal says which and why.
    with pytest.raises(InvalidInputError, match="No usable control for channel 2") as refusal:
        measure_bleed(images, _stains(images), channel_names=["a", "b", "c"])
    assert "saturated" in str(refusal.value)
    assert "shorter exposure" in str(refusal.value)

    # The same controls photographed within range measure the matrix as they always did.
    _, _, within = _controls(tmp_path / "within", planted, exposures=(1.0, 1.0, 2.0))
    assert np.allclose(
        np.asarray(measure_bleed(within, _stains(within)).matrix), planted, atol=0.01
    )


def _swaps(step: float, wander: float, seed: int, *, predict: bool) -> tuple[int, int]:
    """Identities swapped, and tracks found, against the paths the generator planted."""
    from nexus.engines.imaging.analysis import describe_objects, segment
    from nexus.engines.imaging.tracking import link

    data = generate_images(
        SyntheticImageConfig(
            images=2,
            size=256,
            objects=18,
            extra_objects=0,
            radius=6.0,
            frames=12,
            step=step,
            wander=wander,
            seed=seed,
        )
    )
    name = sorted(data.planes)[0]
    planted = data.tracks[name]
    centroids, areas = [], []
    for plane in data.planes[name]:
        labels, _ = segment(
            plane, smoothing=1.0, minimum_pixels=20, exclude_border=False, split_touching=True
        )
        found = describe_objects(labels, plane, 500)
        centroids.append(
            np.array(
                [[item.centroid_row, item.centroid_column] for item in found], dtype=float
            ).reshape(-1, 2)
        )
        areas.append(np.array([item.area for item in found], dtype=float))

    tracks = link(centroids, areas, max(step, 1.0) * 2.5 + wander * 2, predict=predict)
    swapped = 0
    for track in tracks:
        # Which planted disc each point of the track is nearest: a change is a swap.
        nearest = [
            int(
                np.argmin(
                    [np.hypot(row - path[frame][0], column - path[frame][1]) for path in planted]
                )
            )
            for frame, row, column in zip(track.frames, track.rows, track.columns, strict=True)
        ]
        swapped += sum(1 for before, after in pairwise(nearest) if before != after)
    return swapped, len(tracks)


def test_predicting_the_motion_helps_where_objects_travel_straight() -> None:
    """And is asked for rather than assumed, because on a random walk it does the opposite."""
    plain = [0, 0]
    predicted = [0, 0]
    for seed in range(6):
        for total, flag in ((plain, False), (predicted, True)):
            swapped, tracks = _swaps(8.0, 0.3, seed, predict=flag)
            total[0] += swapped
            total[1] += tracks
    assert predicted[0] < plain[0] / 1.5
    # The same objects are followed; it is who they are called that changes.
    assert predicted[1] == plain[1]


def test_predicting_the_motion_hurts_where_objects_wander() -> None:
    """The measurement that keeps it off by default."""
    plain = [0, 0]
    predicted = [0, 0]
    for seed in range(6):
        for total, flag in ((plain, False), (predicted, True)):
            swapped, tracks = _swaps(1.0, 6.0, seed, predict=flag)
            total[0] += swapped
            total[1] += tracks
    assert predicted[0] > plain[0]
    # And it breaks the tracks into more pieces, which is the worse half of it.
    assert predicted[1] > plain[1] * 1.2


def _divided(seed: int, dividing: int, *, follow: bool = True) -> tuple[int, int, int, int]:
    """Planted divisions, tracks called a division, calls whose lineage agrees, and joins."""
    from nexus.engines.imaging.analysis import describe_objects, segment
    from nexus.engines.imaging.tracking import link

    divide_at = 4
    data = generate_images(
        SyntheticImageConfig(
            images=2,
            size=384,
            objects=6,
            extra_objects=0,
            radius=10.0,
            radius_spread=0.5,
            frames=12,
            step=3.0,
            wander=0.3,
            divide_at_frame=divide_at,
            dividing_discs=dividing,
            seed=seed,
        )
    )
    name = sorted(data.planes)[0]
    centroids, areas = [], []
    for plane in data.planes[name]:
        labels, _ = segment(
            plane, smoothing=1.0, minimum_pixels=30, exclude_border=False, split_touching=True
        )
        found = describe_objects(labels, plane, 500)
        centroids.append(
            np.array(
                [[item.centroid_row, item.centroid_column] for item in found], dtype=float
            ).reshape(-1, 2)
        )
        areas.append(np.array([item.area for item in found], dtype=float))
    tracks = link(centroids, areas, maximum_step=15.0, follow_divisions=follow)
    by_id = {track.identifier: track for track in tracks}
    planted = data.divisions[name]
    paths, starts = data.tracks[name], data.track_starts[name]

    def nearest(frame: int, place: tuple[float, float]) -> tuple[int | None, float]:
        best, far = None, 1e9
        for which, path in enumerate(paths):
            offset = frame - starts[which]
            if 0 <= offset < len(path):
                gap = float(np.hypot(path[offset][0] - place[0], path[offset][1] - place[1]))
                if gap < far:
                    best, far = which, gap
        return best, far

    called = [track for track in tracks if track.parent is not None]
    agreeing = 0
    for track in called:
        assert track.parent is not None
        which, far = nearest(track.first_frame, (track.rows[0], track.columns[0]))
        if far > 12 or which not in {daughter for _, _, daughter in planted}:
            continue
        parent_disc = next(disc for _, disc, daughter in planted if daughter == which)
        family = {daughter for _, disc, daughter in planted if disc == parent_disc} | {parent_disc}
        other = by_id[track.parent]
        offset = track.first_frame - other.first_frame
        if not 0 <= offset < other.length:
            continue
        beside, gap = nearest(track.first_frame, (other.rows[offset], other.columns[offset]))
        if gap <= 12 and beside in family:
            agreeing += 1
    joins = sum(1 for track in tracks if track.merged_into is not None)
    return len(planted) // 2, len(called), agreeing, joins


def _touching(
    seed: int, pairs: int, *, split: bool = False, memory: int | None = None
) -> tuple[int, int, int]:
    """A gallery where pairs of discs pass through one another. Returns the touches planted,
    the divisions called and the tracks that came back out.
    """
    from nexus.engines.imaging import tracking
    from nexus.engines.imaging.analysis import describe_objects, segment

    held = tracking.TOUCH_MEMORY
    if memory is not None:
        tracking.TOUCH_MEMORY = memory
    try:
        data = generate_images(
            SyntheticImageConfig(
                images=2,
                size=384,
                objects=6,
                extra_objects=0,
                radius=10.0,
                radius_spread=0.5,
                frames=12,
                step=3.0,
                wander=0.3,
                touching_pairs=pairs,
                seed=seed,
            )
        )
        planted = called = came_back = 0
        for name in sorted(data.planes):
            centroids, areas = [], []
            for plane in data.planes[name]:
                labels, _ = segment(
                    plane,
                    smoothing=1.0,
                    minimum_pixels=30,
                    exclude_border=False,
                    split_touching=split,
                )
                found = describe_objects(labels, plane, 500)
                centroids.append(
                    np.array(
                        [[item.centroid_row, item.centroid_column] for item in found], dtype=float
                    ).reshape(-1, 2)
                )
                areas.append(np.array([item.area for item in found], dtype=float))
            tracks = tracking.link(centroids, areas, maximum_step=15.0, follow_divisions=True)
            planted += len(data.touches[name])
            called += sum(1 for track in tracks if track.parent is not None)
            came_back += sum(1 for track in tracks if track.paused)
        return planted, called, came_back
    finally:
        tracking.TOUCH_MEMORY = held


def test_two_objects_that_touch_and_part_are_not_read_as_a_division() -> None:
    """The case position and area cannot tell from a division in one frame. What tells them
    apart is the history: a pair comes out at the areas that went in, a division's daughters are
    each a part of their parent.
    """
    planted = loose = kept = resumed = 0
    for seed in range(4):
        events, called_without, _ = _touching(seed, 2, memory=0)
        _, called_with, back = _touching(seed, 2)
        planted += events
        loose += called_without
        kept += called_with
        resumed += back

    assert planted == 15
    # Measured: 13 of 15 touches read as a division before, 1 after, and 14 carried on instead.
    assert loose >= 10
    assert kept <= 2
    assert resumed >= planted - 2


def test_a_pair_the_segmentation_pulls_apart_never_looks_like_a_division() -> None:
    """Which is the real first line against this: a watershed split keeps them two objects, so
    nothing merges and nothing has to be told apart afterwards.
    """
    planted = called = came_back = 0
    for seed in range(4):
        events, calls, back = _touching(seed, 2, split=True)
        planted += events
        called += calls
        came_back += back

    assert planted == 15
    # Measured: 2 of 15 read as a division even so, against 13 when they are left merged.
    assert called <= 4
    # Nothing merged, so nothing had to come back out.
    assert came_back == 0


def test_a_division_is_followed_from_the_object_it_came_out_of() -> None:
    """Every planted division comes back, and its daughter is joined to the right track."""
    planted = called = agreeing = 0
    for seed in range(4):
        events, calls, agreed, _ = _divided(seed, 2)
        planted += events
        called += calls
        agreeing += agreed

    assert planted == 8
    # Every one found, and every call that matched a planted daughter named the right parent.
    assert agreeing >= planted
    # Some extra calls are expected: an object lost for a frame and found beside its neighbour
    # looks the same. They should stay a minority.
    assert called <= planted * 1.5


def test_nothing_is_called_a_division_where_nothing_divides() -> None:
    called = sum(_divided(seed, 0)[1] for seed in range(4))

    assert called <= 1


def test_divisions_are_not_followed_unless_they_are_asked_for() -> None:
    """The default is the old behaviour: a daughter is simply a new track."""
    _, called, _, joins = _divided(0, 2, follow=False)

    assert called == 0
    assert joins == 0


def test_the_engine_carries_a_track_through_an_object_it_went_into(tmp_path: Path) -> None:
    """End to end, with the watershed split off so the pair really is segmented as one object."""
    data = generate_images(
        SyntheticImageConfig(
            images=2,
            size=384,
            objects=6,
            extra_objects=0,
            radius=10.0,
            radius_spread=0.5,
            frames=12,
            step=3.0,
            wander=0.3,
            touching_pairs=2,
            seed=0,
        )
    )

    parsed = run(
        tmp_path,
        data,
        track_objects=True,
        maximum_step_px=15.0,
        follow_divisions=True,
        split_touching_objects=False,
    )

    assert parsed.came_back_seen >= 2
    paused = [track for track in parsed.tracks if track.paused_frames]
    assert paused
    assert all(track.paused_frames >= 1 for track in paused)
    report = ImagingEngine().render_report(parsed.model_dump(), data.manifest, PROVENANCE)
    assert "came out of it again at the area they went in with" in report
    assert any("carried on as the same track" in line for line in parsed.warnings)


def test_the_engine_reports_which_track_an_object_came_out_of(tmp_path: Path) -> None:
    data = generate_images(
        SyntheticImageConfig(
            images=2,
            size=384,
            objects=6,
            extra_objects=0,
            radius=10.0,
            radius_spread=0.5,
            frames=12,
            step=3.0,
            wander=0.3,
            divide_at_frame=4,
            dividing_discs=2,
            seed=0,
        )
    )

    parsed = run(tmp_path, data, track_objects=True, maximum_step_px=15.0, follow_divisions=True)

    assert parsed.divisions_seen >= 2
    daughters = [track for track in parsed.tracks if track.parent is not None]
    assert daughters
    named = {track.identifier for track in parsed.tracks}
    for track in daughters:
        assert track.first_frame > 0
        assert track.parent in named
    report = ImagingEngine().render_report(parsed.model_dump(), data.manifest, PROVENANCE)
    assert "tracks begin where an object became two" in report
    assert "Came out of" in report
    # The caveat travels with the number, in the report and in the run's own warnings.
    assert "touched and parted" in report
    assert any("before calling it a division" in line for line in parsed.warnings)


def test_the_engine_leaves_the_lineage_alone_unless_it_is_asked_for(tmp_path: Path) -> None:
    data = generate_images(
        SyntheticImageConfig(
            images=2,
            size=384,
            objects=6,
            extra_objects=0,
            radius=10.0,
            radius_spread=0.5,
            frames=12,
            step=3.0,
            wander=0.3,
            divide_at_frame=4,
            dividing_discs=2,
            seed=0,
        )
    )

    parsed = run(tmp_path, data, track_objects=True, maximum_step_px=15.0)

    assert parsed.divisions_seen == 0
    assert parsed.joins_seen == 0
    assert all(track.parent is None for track in parsed.tracks)
    report = ImagingEngine().render_report(parsed.model_dump(), data.manifest, PROVENANCE)
    assert "Came out of" not in report
    assert any("are not followed through it" in line for line in parsed.methods)


def _lapse(tmp_path: Path, **changes: object) -> tuple[SyntheticImages, dict[str, Path]]:
    """A multi-channel time lapse: every moment of the shapes, then every moment of the stain."""
    data = generate_images(
        SyntheticImageConfig(
            dataset_id="synthetic-lapse",
            images=2,
            objects=10,
            size=256,
            frames=8,
            step=4.0,
            wander=0.4,
            stain=0.25,
            stain_contrast=0.6,
            pixel_size_um=0.5,
            interleaved_stain=True,
            **changes,
        )
    )
    return data, written(tmp_path, data)


def test_a_file_of_channels_and_moments_is_read_as_the_channels_of_one_moment(
    tmp_path: Path,
) -> None:
    data, files = _lapse(tmp_path)
    imaging = data.manifest.imaging
    assert imaging is not None
    assert imaging.moments_per_channel == 8
    assert imaging.time_index == 0

    images = load_images(data.manifest, files, [])

    for image in images:
        assert len(image.channel_pixels) == 2, "the shapes and the stain, not twelve planes"
        assert image.planes == 8, "the moments each channel holds"
        assert image.pixels.ndim == 2


def test_following_objects_in_such_a_file_follows_the_moments_of_one_channel(
    tmp_path: Path,
) -> None:
    """Every plane of the file would be each object twice: once in each stain."""
    from nexus.datasets.images import read_planes

    data, files = _lapse(tmp_path)
    name = next(iter(data.planes))

    frames = read_planes(files[name], imaging=data.manifest.imaging, channel=0)
    other = read_planes(files[name], imaging=data.manifest.imaging, channel=1)
    every = read_planes(files[name])

    assert frames.shape[0] == 8
    assert every.shape[0] == 16
    assert frames.mean() > other.mean() * 3, "the stain channel holds the discs and nothing else"
    assert np.allclose(frames, every[:8])
    assert np.allclose(other, every[8:])


def test_a_lapse_reports_as_many_tracks_as_there_are_objects_not_twice_as_many(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Read as 16 frames instead of 8 moments, each object is followed once per channel."""
    data, _ = _lapse(tmp_path)
    planted = sum(len(paths) for paths in data.tracks.values())

    parsed = run(tmp_path, data, track_objects=True, maximum_step_px=15, segmentation_channel=0)
    assert abs(parsed.track_count - planted) <= 2
    assert parsed.frames_channel == 0

    monkeypatch.setattr(
        "nexus.engines.imaging.engine.read_planes",
        lambda path, **_: images_module.read_planes(path),
    )
    blind = run(tmp_path, data, track_objects=True, maximum_step_px=15)
    assert blind.track_count > planted * 1.5, "every object twice, each run cut at the channel"


def test_a_file_cannot_be_split_along_depths_and_moments_at_once(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="three axes in one stack"):
        Imaging(
            planes_are=StackAxis.CHANNEL,
            depths_per_channel=3,
            moments_per_channel=4,
            time_index=0,
            projection=Projection.MAXIMUM,
        )
    with pytest.raises(ValidationError, match="which moment the still measurements describe"):
        Imaging(planes_are=StackAxis.CHANNEL, moments_per_channel=4)
    with pytest.raises(ValidationError, match="needs both 'frames' and 'stain'"):
        SyntheticImageConfig(dataset_id="synthetic-lapse", interleaved_stain=True, frames=4)
