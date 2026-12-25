"""The signal-to-noise ratio, where there is no such ratio to take."""

import numpy as np

from nexus.engines.imaging.analysis import signal_to_noise


def test_a_plane_with_no_foreground_has_no_ratio() -> None:
    """None rather than nan: a nan does not survive being stored (decisions 283, 285)."""
    plane = np.random.default_rng(0).normal(0.3, 0.01, (32, 32))
    assert signal_to_noise(plane, np.zeros((32, 32), dtype=bool)) is None


def test_a_plane_that_is_all_foreground_has_no_ratio() -> None:
    plane = np.random.default_rng(0).normal(0.3, 0.01, (32, 32))
    assert signal_to_noise(plane, np.ones((32, 32), dtype=bool)) is None


def test_a_background_with_no_spread_has_nothing_to_divide_by() -> None:
    """An even background's standard deviation lands near 5e-17, not at zero.

    The old `== 0.0` guard therefore never fired, and this plane came back as a ratio of
    1.08e16 — a number with no meaning at all, reported to the reader as a measurement.
    """
    plane = np.full((32, 32), 0.3)
    plane[:8] = 0.9
    foreground = np.zeros((32, 32), dtype=bool)
    foreground[:8] = True
    assert signal_to_noise(plane, foreground) is None


def test_an_ordinary_plane_still_gives_a_ratio() -> None:
    plane = np.random.default_rng(0).normal(0.3, 0.01, (32, 32))
    plane[:8] += 0.5
    foreground = np.zeros((32, 32), dtype=bool)
    foreground[:8] = True
    ratio = signal_to_noise(plane, foreground)
    assert ratio is not None
    assert 40 < ratio < 60


def test_a_measure_no_image_carries_is_left_out_of_the_comparison() -> None:
    """Found by the ratio going missing: `_value` used to call float() on it and raise."""
    from nexus.engines.imaging.engine import _compare
    from nexus.engines.imaging.schemas import ImageReport

    def report(group: str, ratio: float | None, count: int) -> ImageReport:
        return ImageReport(
            image=f"{group}-{count}.tif",
            width=64,
            height=64,
            group=group,
            threshold=0.2,
            object_count=count,
            mean_area=10.0,
            mean_eccentricity=0.5,
            mean_solidity=0.9,
            mean_object_intensity=0.6,
            mean_background_intensity=0.3,
            mean_intensity=0.4,
            intensity_spread=0.1,
            focus=0.01,
            signal_to_noise=ratio,
            saturated_fraction=0.0,
            objects_per_megapixel=count / 0.004,
            covered_fraction=0.05,
        )

    reports = [
        report("case", None, 4),
        report("case", None, 5),
        report("control", None, 9),
        report("control", None, 10),
    ]
    comparisons = {item.measure: item for item in _compare(reports, "case", "control")}
    missing = comparisons["signal_to_noise"]
    assert missing.p_value is None
    assert missing.q_value is None
    assert missing.images_compared == 0
    # The measures the images do carry are still tested.
    counted = comparisons["object_count"]
    assert counted.p_value is not None
    assert counted.images_compared == 4


def test_the_comparison_figure_draws_an_untested_measure_as_untested() -> None:
    """A nan q-value used to reach the spec, and the dashboard refuses a spec holding one."""
    import json

    from nexus.figures.specs import measure_differences

    figure = measure_differences(
        {
            "first_group_images": 3,
            "second_group_images": 3,
            "comparisons": [
                {
                    "measure": "object_count",
                    "first_mean": 4.0,
                    "second_mean": 9.0,
                    "q_value": 0.01,
                },
                {
                    "measure": "signal_to_noise",
                    "first_mean": 0.0,
                    "second_mean": 0.0,
                    "q_value": None,
                },
            ],
        }
    )
    assert figure is not None
    json.dumps(figure.spec, allow_nan=False)
    statuses = {row["Status"] for row in figure.spec["data"]["values"]}
    assert statuses == {"q <= 0.05", "not tested"}
    assert "1 could not be tested" in " ".join(figure.spec["title"]["subtitle"])
