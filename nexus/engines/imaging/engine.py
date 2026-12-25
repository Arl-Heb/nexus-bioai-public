"""The imaging engine."""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, ClassVar

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel
from scipy import stats

from nexus.core.errors import InvalidInputError
from nexus.core.text import no_such_column
from nexus.datasets.images import (
    EXPOSURE_COLUMN,
    GAIN_COLUMN,
    SampleImage,
    load_reference_fields,
    read_planes,
    stream_images,
)
from nexus.datasets.manifest import DatasetManifest, Imaging, Modality, StackAxis
from nexus.engines.base import EngineConfig, EngineInputs, EngineOutput
from nexus.engines.imaging.analysis import (
    describe_objects,
    flatten_background,
    measure_quality,
    segment,
)
from nexus.engines.imaging.illumination import (
    CROWDED,
    LEAST_IMAGES_TO_ESTIMATE,
    FieldEstimate,
    Illumination,
    block_means,
    correct_illumination,
    estimate_field,
    field_blocks,
    gain_field,
    unevenness,
)
from nexus.engines.imaging.schemas import (
    ChannelReport,
    GrowthOverFrames,
    ImageReport,
    ImagingConfig,
    ImagingResult,
    MeasureComparison,
    ObjectMeasurement,
    ObjectTrack,
)
from nexus.engines.imaging.tracking import (
    MIN_TRACK_FRAMES,
    Track,
    growth_over_frames,
    link,
)
from nexus.engines.reporting import (
    BANNER,
    agree,
    bullets,
    dataset_section,
    escape,
    many,
    number,
    reproducibility_section,
    table,
)

# What an intensity is scaled to when exposure and gain are divided out: a convention, so
# that the numbers stay near the range a reader is used to.
REFERENCE_EXPOSURE_MS = 100.0
# A field this even says the microscope needs no correction.
_EVEN_ILLUMINATION = 0.02
_REPORTED_ROWS = 50
_REPORTED_OBJECTS = 2000
_REPORTED_TRACKS = 200
_MINIMUM_PER_GROUP = 3
# The comparison's name for the mean object intensity in one channel, with the channel
# number after it.
_CHANNEL_MEASURE = "mean_object_intensity_channel_"
_COMPARED = (
    "object_count",
    "mean_area",
    "mean_eccentricity",
    "mean_solidity",
    "mean_object_intensity",
    "covered_fraction",
    "focus",
    "signal_to_noise",
)
LIMITATIONS = [
    "Physical units come from a stated pixel size: the metadata column pixel_size_um, then the "
    "file's own record of it, which is a DICOM PixelSpacing, an OME-XML physical size, ImageJ's "
    "metadata or a TIFF resolution tag, then the run's configuration. A PNG's printing resolution "
    "is not read, and nothing is checked against a calibration slide, so a wrong pixel size "
    "produces wrong micrometres with no sign of it. Where no pixel size is stated, measurements "
    "stay in pixels and two datasets at different magnifications cannot be compared.",
    "Objects are found by Otsu's threshold, which assumes a bright foreground on a darker "
    "background and one threshold for the whole image. Unevenly lit images need the background "
    "flattened first, and faint objects near the threshold are found or missed by a hair.",
    "The watershed splits touching objects by shape alone. It can cut one irregular object in two "
    "and can leave two objects joined if they overlap heavily.",
    "Objects touching the border are cut off by the field of view, so they are left out by "
    "default. That biases the set towards objects that fit inside the frame.",
    "The focus measure is the variance of the Laplacian, which rises with noise as well as with "
    "sharpness, so it compares images from one instrument and not across instruments.",
    "An intensity in a channel is what the instrument recorded, not an amount of anything. "
    "Channel bleed-through is unmixed only where a run states a measured matrix, the exposure "
    "and gain are divided out only where the images state them, and the illumination is levelled "
    "only where the dataset carries a flat field. Without those an intensity cannot be compared "
    "between sessions, between channels or between two positions in the same field.",
    "No model is involved and nothing here classifies, diagnoses or detects disease. The engine "
    "measures what was segmented and nothing more.",
    "A difference between groups is a difference in the measurements of these images. It is not "
    "evidence of a biological cause, and with one image per sample the sample size is the number "
    "of images.",
]


@dataclass(frozen=True)
class _Seen:
    """What we keep about an image after dropping its pixels."""

    name: str
    planes: int
    pixel_size_um: float | None
    scale_source: str
    metadata: Mapping[str, str]
    exposure_ms: float | None = None
    gain: float | None = None


def _thinned_objects(measurements: Sequence[ObjectMeasurement]) -> list[ObjectMeasurement]:
    """At most `_REPORTED_OBJECTS` of them, taken evenly across the whole set.

    The objects arrive image by image, so keeping the first few thousand kept the first few
    images, which in a grouped study can be one group's images alone. An even step over the list
    gives every image a share of the places in proportion to its objects.
    """
    if len(measurements) <= _REPORTED_OBJECTS:
        return list(measurements)
    step = -(-len(measurements) // _REPORTED_OBJECTS)
    return list(measurements[::step])


def _value(report: ImageReport, measure: str) -> float | None:
    """None where this image does not carry the measure, such as a ratio that could not be taken."""
    if measure.startswith(_CHANNEL_MEASURE):
        return report.channel_means[int(measure.removeprefix(_CHANNEL_MEASURE))]
    value = getattr(report, measure)
    return None if value is None else float(value)


def _lineage_lines(parsed: ImagingResult) -> list[str]:
    """Only where divisions were followed, and always with the caveat: this is what the pixels
    did, and two objects that touched and parted look the same as one that divided.
    """
    if not parsed.divisions_seen and not parsed.joins_seen and not parsed.came_back_seen:
        return []
    return [
        f"{parsed.divisions_seen} tracks begin where an object became two, and "
        f"{parsed.joins_seen} end where two became one, counting only the frames where the "
        "areas either side agreed within a third. Each is a reading of the pixels. An object "
        "that was lost for a frame and found beside its neighbour looks exactly like a division "
        "here, and so does a pair that touched and parted where the areas on the way out do not "
        "match the ones that went in, so read the pair of tracks before believing one.",
        "",
    ] + (
        [
            f"{many(parsed.came_back_seen, 'track')} ran into another object and came out of it "
            "again "
            "at the area they went in with, which is two objects touching rather than one "
            "dividing, and they are carried on as the same track rather than counted as "
            "divisions. On generated series that turned 13 false divisions in 15 touches into "
            "1, at the price of one true division in sixteen read as a touch.",
            "",
        ]
        if parsed.came_back_seen
        else []
    )


def _growth_lines(parsed: ImagingResult) -> list[str]:
    """What the objects' size did over the frames, if anything."""
    growth = parsed.growth
    if growth is None:
        return []
    rate = growth.median_area_per_frame_px
    direction = "grew" if rate > 0 else "shrank"
    in_microns = (
        f" ({abs(growth.median_area_per_frame_um2):.2f} square micrometres a frame)"
        if growth.median_area_per_frame_um2 is not None
        else ""
    )
    return [
        f"Each track's area was fitted against the frames it was seen in, which gives one rate "
        f"per object and {growth.tracks} of them here. The median object {direction} by "
        f"{abs(rate):.2f} pixels of area a frame{in_microns}, and over the tracks that rate "
        f"differs from nothing with p = {growth.p_value:.3g}. The track is the unit, not the "
        "frame: a track's areas are one object measured again and again, and counting them "
        "separately would call a rate real in any cohort large enough."
        + (
            " Objects touching the edge of the frame were kept, and one drifting out of view "
            "shrinks as it goes, which is a rate this fit cannot tell from a real one."
            if not parsed.excluded_border_objects
            else ""
        ),
        "",
    ]


def _track_lines(parsed: ImagingResult) -> list[str]:
    if not parsed.tracks:
        return []
    lineage = bool(parsed.divisions_seen or parsed.joins_seen)
    steps = [track.mean_step_px for track in parsed.tracks]
    straight = [track.straightness for track in parsed.tracks]
    in_microns = all(track.mean_step_um is not None for track in parsed.tracks)
    step_heading = "Mean step (um)" if in_microns else "Mean step (px)"
    return [
        "## Movement between frames",
        "",
        f"{many(parsed.track_count, 'object')} "
        f"{agree(parsed.track_count, 'was', 'were')} followed through the frames of "
        f"{many(parsed.tracked_images, 'time series', 'time series')}, of which the "
        f"{min(len(parsed.tracks), parsed.track_count)} longest are listed. A link between two "
        f"frames was allowed up to {parsed.maximum_step_px:g} pixels. The median object moved "
        f"{float(np.median(steps)):.2f} pixels between frames, and the median track has a "
        f"displacement {float(np.median(straight)):.0%} of the distance it travelled, so a "
        "straightness near 1 is directed movement and one near 0 is an object staying put while "
        "noise moves its measured centre."
        + (
            f" The file holds its channels and its moments in one stack, so the frames followed "
            f"are the moments of channel {parsed.frames_channel}; the other channels are the "
            "same moments in another stain."
            if parsed.frames_channel is not None
            else ""
        ),
        "",
        *_lineage_lines(parsed),
        *_growth_lines(parsed),
        *table(
            [
                "Image",
                "Track",
                "First frame",
                "Frames",
                step_heading,
                "Displacement (px)",
                "Straightness",
                "Mean area (px)",
                *(["Came out of", "Ran into"] if lineage else []),
            ],
            [
                [
                    escape(track.image),
                    str(track.identifier),
                    str(track.first_frame),
                    str(track.frames),
                    number(
                        track.mean_step_um
                        if in_microns and track.mean_step_um is not None
                        else track.mean_step_px,
                        2,
                    ),
                    number(track.displacement_px, 1),
                    f"{track.straightness:.2f}",
                    number(track.mean_area_px, 1),
                    *(
                        [
                            "" if track.parent is None else str(track.parent),
                            "" if track.merged_into is None else str(track.merged_into),
                        ]
                        if lineage
                        else []
                    ),
                ]
                for track in parsed.tracks[:_REPORTED_ROWS]
            ],
        ),
        "",
    ]


def _measures(reports: Sequence[ImageReport]) -> tuple[str, ...]:
    """Micrometres if every image has a scale, otherwise pixels."""
    channels = min((len(report.channel_means) for report in reports), default=0)
    per_channel = tuple(f"{_CHANNEL_MEASURE}{index}" for index in range(channels))
    if reports and all(report.mean_area_um2 is not None for report in reports):
        return (
            *("mean_area_um2" if measure == "mean_area" else measure for measure in _COMPARED),
            *per_channel,
        )
    return (*_COMPARED, *per_channel)


def _compare(reports: Sequence[ImageReport], first: str, second: str) -> list[MeasureComparison]:
    """Welch on each per-image measure, with FDR."""
    left = [report for report in reports if report.group == first]
    right = [report for report in reports if report.group == second]
    rows, p_values = [], []
    for measure in _measures([*left, *right]):
        # An image that does not carry the measure is left out of both sides rather than counted
        # as a zero, and a side with nothing left to compare takes the measure out of the test.
        one = np.asarray(
            [value for value in (_value(report, measure) for report in left) if value is not None],
            dtype=float,
        )
        two = np.asarray(
            [value for value in (_value(report, measure) for report in right) if value is not None],
            dtype=float,
        )
        if len(one) < 2 or len(two) < 2:
            p_value = float("nan")
        elif one.std(ddof=1) == 0.0 and two.std(ddof=1) == 0.0:
            # Welch's t is undefined when neither group varies at all. Reporting p = 0 would
            # claim certainty the test cannot give, so the comparison is left out.
            p_value = float("nan")
        else:
            p_value = float(stats.ttest_ind(one, two, equal_var=False).pvalue)
        p_values.append(p_value)
        rows.append(
            MeasureComparison(
                measure=measure,
                first_mean=float(one.mean()) if len(one) else 0.0,
                second_mean=float(two.mean()) if len(two) else 0.0,
                difference=float(one.mean() - two.mean()) if len(one) and len(two) else 0.0,
                p_value=None if math.isnan(p_value) else p_value,
                q_value=None,
                images_compared=len(one) + len(two),
            )
        )
    usable = np.isfinite(p_values)
    adjusted = np.full(len(p_values), float("nan"))
    if usable.any():
        adjusted[usable] = stats.false_discovery_control(np.asarray(p_values)[usable])
    return [
        row.model_copy(update={"q_value": None if math.isnan(value) else float(value)})
        for row, value in zip(rows, adjusted, strict=True)
    ]


class ImagingEngine:
    kind: ClassVar[str] = "image_morphometry"
    modality: ClassVar[Modality] = Modality.IMAGING
    config_type: ClassVar[type[EngineConfig]] = ImagingConfig
    result_type: ClassVar[type[BaseModel]] = ImagingResult

    @staticmethod
    def _segmentation_plane(config: ImagingConfig, image: SampleImage) -> NDArray[np.float64]:
        """One channel, or the mean of them all."""
        index = config.segmentation_channel
        if index is None:
            return image.pixels
        if index >= len(image.channel_pixels):
            raise InvalidInputError(
                f"The run asks to segment channel {index} and {image.name} has "
                f"{len(image.channel_pixels) or 1}",
                [{"code": "missing_channel", "image": image.name, "channel": index}],
            )
        return image.channel_pixels[index]

    @staticmethod
    def _unmixed(config: ImagingConfig, image: SampleImage) -> tuple[SampleImage, int]:
        """Undo bleed-through: solve measured = matrix @ true at each pixel.

        Negative results are clipped to zero and counted.
        """
        if not config.bleed_matrix:
            return image, 0
        channels = len(image.channel_pixels)
        if channels != len(config.bleed_matrix):
            raise InvalidInputError(
                f"The bleed matrix describes {len(config.bleed_matrix)} channels and "
                f"{image.name} has {channels or 1}",
                [{"code": "bleed_matrix_size", "image": image.name, "channels": channels}],
            )
        matrix = np.asarray(config.bleed_matrix, dtype=float)
        stack = np.stack([np.asarray(channel, dtype=float) for channel in image.channel_pixels])
        shape = stack.shape[1:]
        unmixed = np.linalg.solve(matrix, stack.reshape(channels, -1))
        clipped = int((unmixed < 0.0).sum())
        unmixed = np.clip(unmixed, 0.0, None).reshape(channels, *shape)
        separate = tuple(np.asarray(plane, dtype=float) for plane in unmixed)
        return (
            replace(image, pixels=np.asarray(unmixed.mean(axis=0)), channel_pixels=separate),
            clipped,
        )

    @staticmethod
    def _at_reference_exposure(image: SampleImage) -> SampleImage:
        """Rescale to 100 ms and gain 1. The reference itself is arbitrary."""
        factor = REFERENCE_EXPOSURE_MS / (
            (image.exposure_ms or REFERENCE_EXPOSURE_MS) * (image.gain or 1.0)
        )
        if factor == 1.0:
            return image
        return replace(
            image,
            pixels=image.pixels * factor,
            channel_pixels=tuple(channel * factor for channel in image.channel_pixels),
        )

    def _follow(
        self,
        config: ImagingConfig,
        images: Sequence[_Seen],
        inputs: EngineInputs,
        imaging: Imaging,
    ) -> tuple[list[ObjectTrack], int, int, int, int, int, GrowthOverFrames | None]:
        """Track objects through each time series. The loader only gives one plane, so the frames
        are read again here.
        """
        if not config.track_objects:
            return [], 0, 0, 0, 0, 0, None
        lapse = imaging.moments_per_channel is not None
        if imaging.planes_are is not StackAxis.TIME and not lapse:
            raise InvalidInputError(
                "Following objects between frames needs a stack whose planes are moments. "
                f"The manifest says its planes are {imaging.planes_are.value}, and an object "
                "cannot move between two depths of one moment.",
                [{"code": "planes_not_time", "planes_are": imaging.planes_are.value}],
            )
        series = [image for image in images if image.planes > 1]
        if not series:
            raise InvalidInputError(
                "No image in the dataset holds more than one plane, so there are no frames to "
                "follow objects between",
                [{"code": "no_stacks"}],
            )
        found: list[ObjectTrack] = []
        # Every track of every gallery, because the growth question is about the objects and
        # not about one field of view.
        every: list[Track] = []
        seen_scales: list[float | None] = []
        total = 0
        divisions = 0
        came_back = 0
        joins = 0
        for image in series:
            path = inputs.files.get(image.name)
            if path is None:
                continue
            frames = read_planes(path, imaging=imaging, channel=config.segmentation_channel or 0)
            centroids: list[NDArray[np.float64]] = []
            areas: list[NDArray[np.float64]] = []
            for plane in frames:
                prepared = (
                    flatten_background(plane, config.flatten_radius)
                    if config.flatten_radius
                    else plane
                )
                labels, _ = segment(
                    prepared,
                    smoothing=config.smoothing,
                    minimum_pixels=config.minimum_object_pixels,
                    exclude_border=config.exclude_border_objects,
                    split_touching=config.split_touching_objects,
                )
                objects = describe_objects(labels, plane, config.max_objects_per_image)
                centroids.append(
                    np.array(
                        [[item.centroid_row, item.centroid_column] for item in objects], dtype=float
                    ).reshape(-1, 2)
                )
                areas.append(np.array([item.area for item in objects], dtype=float))
            scale = image.pixel_size_um if image.pixel_size_um is not None else config.pixel_size_um
            tracks = [
                track
                for track in link(
                    centroids,
                    areas,
                    config.maximum_step_px,
                    predict=config.predict_motion,
                    follow_divisions=config.follow_divisions,
                )
                if track.length >= MIN_TRACK_FRAMES
            ]
            total += len(tracks)
            every.extend(tracks)
            seen_scales.append(scale)
            divisions += sum(1 for track in tracks if track.parent is not None)
            joins += sum(1 for track in tracks if track.merged_into is not None)
            came_back += sum(1 for track in tracks if track.paused)
            found.extend(
                ObjectTrack(
                    image=image.name,
                    identifier=track.identifier,
                    first_frame=track.first_frame,
                    frames=track.length,
                    displacement_px=track.displacement,
                    path_length_px=track.path_length,
                    mean_step_px=track.mean_step,
                    straightness=track.straightness,
                    mean_area_px=track.mean_area,
                    area_per_frame_px=track.area_per_frame,
                    mean_step_um=track.mean_step * scale if scale is not None else None,
                    rows=list(track.rows),
                    columns=list(track.columns),
                    areas=[float(area) for area in track.areas],
                    seen_in=[int(frame) for frame in track.frames],
                    parent=track.parent,
                    merged_into=track.merged_into,
                    paused_frames=len(track.paused),
                )
                for track in tracks
            )
        found.sort(key=lambda track: (-track.frames, track.image, track.identifier))
        measured = growth_over_frames(every)
        scales = {scale for scale in seen_scales if scale is not None}
        growth = (
            GrowthOverFrames(
                tracks=measured.tracks,
                median_area_per_frame_px=measured.median,
                mean_area_per_frame_px=measured.mean,
                statistic=measured.statistic,
                p_value=measured.p_value,
                median_area_per_frame_um2=measured.median * next(iter(scales)) ** 2
                if len(scales) == 1 and None not in seen_scales
                else None,
            )
            if measured is not None
            else None
        )
        return found[:_REPORTED_TRACKS], total, len(series), divisions, joins, came_back, growth

    def _estimated_field(self, inputs: EngineInputs, reading: list[str]) -> FieldEstimate | None:
        """Read a flat field off the images themselves, a pass before the measuring one.

        Each image is reduced to block means and dropped again, so this costs a second read of
        the files but no more memory than one image (decision 222).
        """
        collected: list[list[NDArray[np.float64]]] = []
        shape: tuple[int, int] | None = None
        for image in stream_images(inputs.manifest, inputs.files, []):
            planes = list(image.channel_pixels) or [image.pixels]
            collected.append(field_blocks(planes))
            shape = image.shape
        if not collected or shape is None:
            return None
        found = estimate_field(collected, shape)
        reading.append(
            f"A flat field was estimated from {found.images} images, as the median of each "
            f"block over the set."
        )
        return found

    def run(self, config: ImagingConfig, inputs: EngineInputs) -> EngineOutput:
        inputs.report_stage("loading")
        reading: list[str] = []
        imaging = inputs.manifest.imaging or Imaging()
        projection = imaging.projection

        flat, dark = load_reference_fields(inputs.manifest, inputs.files, reading)
        if flat is not None and not config.use_flat_field:
            reading.append(
                f"The dataset carries the flat field {flat.name} and the run was asked not to "
                "use it, so the intensities are as the detector wrote them."
            )
        gains: tuple[NDArray[np.float64], ...] = ()
        illumination_clipped = 0
        illumination_images = 0
        estimated: FieldEstimate | None = None
        if config.estimate_flat_field:
            if flat is not None and config.use_flat_field:
                reading.append(
                    f"The dataset carries the flat field {flat.name}, so that was used and "
                    "nothing was estimated from the images."
                )
            else:
                estimated = self._estimated_field(inputs, reading)
                if estimated is not None and estimated.usable:
                    gains = estimated.gains

        inputs.report_stage("segmentation")
        reports: list[ImageReport] = []
        measurements: list[ObjectMeasurement] = []
        # One image's pixels in memory at a time (decision 157).
        seen: list[_Seen] = []
        groups: dict[str, str] = {}
        total = 0
        unmixing_clipped = 0
        # Mean outside the objects, per channel. Grows as images turn up with more channels.
        background: list[list[float]] = []
        for image in stream_images(inputs.manifest, inputs.files, reading):
            seen.append(
                _Seen(
                    name=image.name,
                    planes=image.planes,
                    pixel_size_um=image.pixel_size_um,
                    scale_source=image.scale_source,
                    metadata=image.metadata,
                    exposure_ms=image.exposure_ms,
                    gain=image.gain,
                )
            )
            group = self._group_of(config, image.metadata)
            if group is not None:
                groups[image.name] = group
            if len(seen) == 1:
                # Check the column on the first image, so a typo doesn't cost a whole gallery.
                self._groups(config, seen, counted=False)
            while len(background) < len(image.channel_pixels):
                background.append([])
            recorded = self._segmentation_plane(config, image)
            if flat is not None and config.use_flat_field:
                if not gains:
                    gains = gain_field(flat, dark, max(len(image.channel_pixels), 1), image.shape)
                image, over = correct_illumination(image, gains, dark)
                illumination_clipped += over
                illumination_images += 1
            elif estimated is not None and estimated.usable and gains:
                image, over = correct_illumination(image, gains, None)
                illumination_clipped += over
                illumination_images += 1
            image, clipped = self._unmixed(config, image)
            unmixing_clipped += clipped
            if config.normalise_exposure:
                if image.exposure_ms is None and image.gain is None:
                    raise InvalidInputError(
                        f"{image.name} states neither {EXPOSURE_COLUMN} nor {GAIN_COLUMN}, so "
                        "its intensities cannot be put on the same footing as the others'. "
                        "State one for every image or leave normalise_exposure off.",
                        [{"code": "exposure_missing", "image": image.name}],
                    )
                image = self._at_reference_exposure(image)
            plane = self._segmentation_plane(config, image)
            prepared = (
                flatten_background(plane, config.flatten_radius) if config.flatten_radius else plane
            )
            labels, threshold = segment(
                prepared,
                smoothing=config.smoothing,
                minimum_pixels=config.minimum_object_pixels,
                exclude_border=config.exclude_border_objects,
                split_touching=config.split_touching_objects,
            )
            objects = describe_objects(
                labels, plane, config.max_objects_per_image, image.channel_pixels
            )
            total += len(objects)
            height, width = image.shape
            scale = image.pixel_size_um if image.pixel_size_um is not None else config.pixel_size_um
            area_per_pixel = scale * scale if scale is not None else None
            # Focus, noise and saturation describe the acquisition, so they are measured on
            # what the detector wrote rather than on the corrected intensities.
            quality = measure_quality(recorded, labels > 0)
            outside = labels == 0
            for index, channel in enumerate(image.channel_pixels):
                if outside.any():
                    background[index].append(float(channel[outside].mean()))
            areas = [item.area for item in objects]
            reports.append(
                ImageReport(
                    image=image.name,
                    width=width,
                    height=height,
                    group=group,
                    threshold=threshold,
                    object_count=len(objects),
                    objects_per_megapixel=len(objects) / (width * height / 1e6),
                    covered_fraction=float(sum(areas) / (width * height)),
                    pixel_size_um=scale,
                    mean_area=float(np.mean(areas)) if areas else 0.0,
                    mean_area_um2=float(np.mean(areas)) * area_per_pixel
                    if areas and area_per_pixel is not None
                    else (0.0 if area_per_pixel is not None else None),
                    objects_per_square_mm=len(objects) / (width * height * area_per_pixel / 1e6)
                    if area_per_pixel is not None
                    else None,
                    mean_eccentricity=float(np.mean([item.eccentricity for item in objects]))
                    if objects
                    else 0.0,
                    mean_solidity=float(np.mean([item.solidity for item in objects]))
                    if objects
                    else 0.0,
                    mean_object_intensity=float(np.mean([item.mean_intensity for item in objects]))
                    if objects
                    else 0.0,
                    channel_means=[
                        float(np.mean([item.channel_means[index] for item in objects]))
                        if objects
                        else 0.0
                        for index in range(len(image.channel_pixels))
                    ],
                    focus=quality.focus,
                    signal_to_noise=quality.signal_to_noise,
                    saturated_fraction=quality.saturated_fraction,
                    exposure_ms=image.exposure_ms,
                    gain=image.gain,
                )
            )
            measurements.extend(
                ObjectMeasurement(
                    image=image.name,
                    **vars(item),
                    area_um2=item.area * area_per_pixel if area_per_pixel is not None else None,
                    equivalent_diameter_um=item.equivalent_diameter * scale
                    if scale is not None
                    else None,
                    perimeter_um=item.perimeter * scale if scale is not None else None,
                )
                for item in objects
            )

        # The field is drawn for the channel the objects were found in, because that is the
        # one a reader is looking at; the others differ, which the figure says.
        profile_channel = min(config.segmentation_channel or 0, max(len(gains) - 1, 0))
        illumination = (
            Illumination(
                flat_field=flat.name,
                dark_field=dark.name if dark is not None else None,
                unevenness=tuple(unevenness(plane) for plane in gains),
                clipped_pixels=illumination_clipped,
                corrected_images=illumination_images,
                profile=block_means(gains[profile_channel]),
                profile_channel=profile_channel,
            )
            if flat is not None and gains
            else Illumination(
                flat_field="",
                dark_field=None,
                unevenness=tuple(unevenness(plane) for plane in gains),
                clipped_pixels=illumination_clipped,
                corrected_images=illumination_images,
                profile=block_means(gains[profile_channel]),
                profile_channel=profile_channel,
                estimated=True,
                crowding=estimated.crowding,
            )
            if estimated is not None and estimated.usable and gains
            else None
        )
        channel_count = len(background)
        stacked = [item for item in seen if item.planes > 1]
        groups = self._groups(config, seen)
        named = inputs.manifest.imaging.channel_names if inputs.manifest.imaging else []
        channels = [
            ChannelReport(
                channel=index,
                name=named[index] if index < len(named) else "",
                mean_object_intensity=float(
                    np.mean([item.channel_means[index] for item in measurements])
                )
                if measurements
                else 0.0,
                mean_background_intensity=float(np.mean(background[index]))
                if background[index]
                else 0.0,
                enrichment=(
                    float(np.mean([item.channel_means[index] for item in measurements]))
                    / float(np.mean(background[index]))
                    if measurements and background[index] and float(np.mean(background[index]))
                    else float("nan")
                ),
            )
            for index in range(channel_count)
        ]

        inputs.report_stage("tracking")
        tracks, track_total, tracked_images, divisions, joins, came_back, growth = self._follow(
            config, seen, inputs, imaging
        )

        inputs.report_stage("comparison")
        comparisons: list[MeasureComparison] = []
        if config.group_column and config.first_group and config.second_group:
            comparisons = _compare(reports, config.first_group, config.second_group)

        empty = [report.image for report in reports if report.object_count == 0]
        scaled = [report for report in reports if report.pixel_size_um is not None]
        warnings = list(reading)
        if not scaled:
            warnings.append(
                "No pixel size is known for any image, so every measurement here is in pixels. "
                "State one in a pixel_size_um metadata column or in the run's configuration to "
                "have areas and lengths in micrometres."
            )
        elif len(scaled) < len(reports):
            warnings.append(
                f"A pixel size is known for {len(scaled)} of {len(reports)} images, so the group "
                "comparison stays in pixels. Either every image needs a scale or none does."
            )
        if len({report.pixel_size_um for report in scaled}) > 1:
            warnings.append(
                "The images were taken at more than one pixel size, so measurements in pixels "
                "are not comparable between them."
            )
        settings = {(item.exposure_ms, item.gain) for item in seen}
        stated = [item for item in seen if item.exposure_ms is not None or item.gain is not None]
        if len(settings) > 1 and not config.normalise_exposure:
            warnings.append(
                f"The images were recorded at {len(settings)} different combinations of exposure "
                "and gain, which multiply what the detector reports without changing what is in "
                "the sample. Intensities are therefore not comparable between them; set "
                "normalise_exposure to divide the settings out."
            )
        if config.group_column and len(settings) > 1:
            by_group: dict[str, set[tuple[float | None, float | None]]] = {}
            for item in seen:
                group = groups.get(item.name)
                if group is not None:
                    by_group.setdefault(group, set()).add((item.exposure_ms, item.gain))
            if len(by_group) > 1 and not set.intersection(*by_group.values()):
                warnings.append(
                    "The groups were recorded at different exposures or gains, with none in "
                    "common. A difference in intensity between them is then a difference in how "
                    "they were photographed as much as in what was photographed."
                )
        if stated and len(stated) < len(seen):
            warnings.append(
                f"{len(stated)} of {len(seen)} images state an exposure or a gain, so the "
                "settings cannot be divided out of all of them."
            )
        if growth is not None and not config.exclude_border_objects:
            warnings.append(
                "The objects' size was followed through the frames while objects touching the "
                "edge of a frame were kept. One drifting out of view shrinks as it goes, and "
                "that reads as a rate: on generated series with nothing growing, keeping them "
                "called a change in 2 galleries of 8 against none in 24 with them left out. "
                "Set exclude_border_objects to read the rate on objects that stayed in view."
            )
        if estimated is not None and not estimated.usable:
            warnings.append(
                "No flat field was estimated from the images, so the intensities are as the "
                + (
                    f"detector wrote them. Only {estimated.images} images were read and an "
                    f"estimate needs {LEAST_IMAGES_TO_ESTIMATE}: below that the median is "
                    "noisier than the unevenness it is meant to measure."
                    if estimated.images < LEAST_IMAGES_TO_ESTIMATE
                    else f"detector wrote them. {estimated.crowding:.0%} of the field's blocks "
                    f"were bright in more than half the images, over the {CROWDED:.0%} this "
                    "allows, so the median there holds the objects rather than the lighting. "
                    "Photograph a blank field of view and register it as a flat field."
                )
            )
        if illumination is not None and illumination.estimated:
            warnings.append(
                "The flat field was estimated from the images, not photographed. What it divides "
                "out is the lighting and anything else that held still across the set, a "
                "background of its own included, which it cannot tell apart: on generated images "
                "it put an edge object's brightness back to within a per cent of a middle one's, "
                "and over-corrected by 7 per cent where the background had a slope of its own, "
                "against 19 per cent uncorrected."
            )
        if illumination is not None:
            field_name = (
                "The estimated flat field"
                if illumination.estimated
                else f"The flat field {illumination.flat_field}"
            )
            worst = max(illumination.unevenness)
            if worst >= 0.5:
                warnings.append(
                    f"{field_name} varies by {worst:.0%} of its own mean across the field, so "
                    "before correction the same object read very differently depending on where "
                    "in the frame it sat. Anything measured from images taken before the field "
                    "was photographed carries that difference."
                    if not illumination.estimated
                    else f"{field_name} varies by {worst:.0%} of its own mean across the frame. "
                    "That is the lighting together with whatever else held still across the "
                    "images, which an estimate cannot separate, so read it as the size of the "
                    "correction and not as a measurement of the instrument."
                )
            elif worst < _EVEN_ILLUMINATION:
                warnings.append(
                    f"{field_name} varies by only {worst:.1%} across "
                    "the field, so the illumination was already even and dividing by it changed "
                    "little beyond adding the field's own noise."
                )
            if illumination.clipped_pixels:
                share = illumination.clipped_pixels / sum(
                    report.width * report.height * max(channel_count, 1) for report in reports
                )
                warnings.append(
                    f"Dividing by the flat field pushed {share:.2%} of the pixels above the top "
                    "of the range, where they were held at the top. Those pixels were already "
                    "near saturation, and a saturated pixel cannot be corrected by arithmetic."
                )
        if unmixing_clipped:
            share = unmixing_clipped / sum(
                report.width * report.height * max(channel_count, 1) for report in reports
            )
            warnings.append(
                f"Unmixing the channels gave a negative intensity at {share:.2%} of the pixels, "
                "which were set to zero. That happens where there is nothing to unmix, and a "
                "large share means the bleed matrix claims more bleed-through than the images "
                "hold."
            )
        undefined = [item.measure for item in comparisons if item.p_value is None]
        if undefined:
            warnings.append(
                "Neither group varies at all in "
                + ", ".join(undefined)
                + ", so the t-test is undefined there and no p-value is given."
            )
        if empty:
            warnings.append(
                f"No object was found in {len(empty)} images. Otsu's threshold always splits an "
                "image in two, so an image with nothing in it still has a threshold."
            )
        capped = [
            report.image
            for report in reports
            if report.object_count >= config.max_objects_per_image
        ]
        if capped:
            warnings.append(
                f"{len(capped)} images hit the limit of {config.max_objects_per_image} objects, so "
                "their measurements cover the largest objects only."
            )
        if len({(report.width, report.height) for report in reports}) > 1:
            warnings.append(
                "The images are not all the same size, so counts per megapixel are comparable but "
                "counts per image are not."
            )
        flattening = (
            f"white top hat, radius {config.flatten_radius}"
            if config.flatten_radius
            else "no background flattening"
        )
        sources = sorted({item.scale_source for item in seen if item.scale_source != "none"})
        scale_note = (
            f"Scale: {scaled[0].pixel_size_um:g} micrometres per pixel"
            if len(scaled) == len(reports) and len({r.pixel_size_um for r in scaled}) == 1
            else f"Scale: stated for {len(scaled)} of {len(reports)} images"
            if scaled
            else "Scale: none stated, so every measurement is in pixels"
        )
        if sources:
            scale_note += f", from the {' and the '.join(sources)}"
        if stacked:
            depths = sorted({item.planes for item in stacked})
            warnings.append(
                f"{many(len(stacked), 'image')} held {many(channel_count, 'channel')} of "
                f"{', '.join(str(d) for d in depths)} depths each, and each channel was "
                f"flattened over its depths by the {projection.value} projection named in the "
                "manifest. Every measurement describes that projection, not any single depth."
                if imaging.depths_per_channel is not None
                else f"{many(len(stacked), 'image')} "
                f"{agree(len(stacked), 'was a stack', 'were stacks')} of "
                f"{', '.join(str(d) for d in depths)} planes, reduced to one plane by the "
                f"{projection.value} projection named in the manifest. Every measurement "
                "describes that projection, not any single plane."
            )
            if imaging.planes_are is StackAxis.UNSTATED:
                warnings.append(
                    "The manifest does not say whether those planes are depths or moments. A "
                    "maximum over depths is a standard measurement; over moments it measures no "
                    "moment. Set 'imaging.planes_are' to depth or time."
                )
            elif imaging.planes_are is StackAxis.TIME:
                warnings.append(
                    "The planes are moments, so each measurement describes the one frame named "
                    "in the manifest and nothing about how the objects moved."
                )
        if config.track_objects and tracks:
            short = sum(
                1 for track in tracks if track.frames < max(item.planes for item in stacked)
            )
            if short:
                warnings.append(
                    f"{short} of the {len(tracks)} reported tracks stop before the last frame. "
                    "An object that leaves the field of view, or that the segmentation misses in "
                    "one frame, ends its track there, because a gap is not closed."
                )
            if config.follow_divisions and (divisions or joins):
                warnings.append(
                    f"{many(divisions, 'track')} "
                    f"{agree(divisions, 'was', 'were')} read as beginning where an object "
                    "divided and "
                    f"{joins} as ending where two became one. On generated series every planted "
                    "division came back and about one call in seven was something else, usually "
                    "an object lost for a frame and found beside a neighbour. Look at the pair "
                    "of tracks before calling it a division."
                )
            if came_back:
                warnings.append(
                    f"{many(came_back, 'track')} ran into another object and came out of it "
                    "again at "
                    "the area they went in with, so they are carried on as the same track "
                    "rather than counted as a division. Their steps across the frames they "
                    "were out of sight for cover more than one frame, and a track that went in "
                    "and never came out is still read as two objects becoming one."
                )
            straight = float(np.median([track.straightness for track in tracks]))
            if straight > 0.8 and not config.predict_motion:
                warnings.append(
                    f"These objects travel straight (median straightness {straight:.2f}), and "
                    "where they do, looking for one where its own speed would have carried it "
                    "swaps fewer identities as they pass. Try predict_motion."
                )
            if straight < 0.5 and config.predict_motion:
                warnings.append(
                    f"These objects wander (median straightness {straight:.2f}), and "
                    "predict_motion was asked for. On a random walk the prediction points the "
                    "wrong way as often as not, and it breaks tracks that plain linking keeps."
                )
            wandering = [track for track in tracks if track.straightness < 0.3]
            if wandering:
                warnings.append(
                    f"{len(wandering)} of the {len(tracks)} reported tracks have a displacement "
                    "under a third of the distance travelled, which is what an object that is "
                    "not really moving looks like once noise is added to its centre."
                )
        elif config.track_objects:
            warnings.append(
                "No track was long enough to report. Either the objects move further between "
                f"frames than the {config.maximum_step_px:g} pixels a link is allowed, or the "
                "segmentation does not find them in consecutive frames."
            )

        methods = [
            scale_note,
            f"Planes: {projection.value} projection of {imaging.planes_are.value} planes"
            if imaging.planes_are is not StackAxis.UNSTATED
            else f"Planes: {projection.value} projection"
            + (
                f", over stacks of up to {max(item.planes for item in stacked)} planes"
                if stacked
                else " (the images hold one plane each)"
            ),
            (
                f"Channels: {channel_count}, objects found in channel "
                f"{config.segmentation_channel} and measured in each"
                if channel_count and config.segmentation_channel is not None
                else f"Channels: {channel_count}, objects found in their mean and measured in each"
                if channel_count
                else "Channels: one"
            ),
            f"Preparation: {flattening}; Gaussian smoothing with sigma {config.smoothing}",
            f"Segmentation: Otsu's threshold per image, objects below "
            f"{config.minimum_object_pixels} pixels removed"
            f"{', objects touching the border removed' if config.exclude_border_objects else ''}"
            f"{', touching objects split by watershed' if config.split_touching_objects else ''}",
            "Morphometry: scikit-image region properties (area, equivalent diameter, perimeter, "
            "eccentricity, solidity, mean intensity)",
            "Quality: variance of the Laplacian for focus, object-to-background contrast in "
            "background standard deviations for signal to noise",
        ]
        if config.track_objects:
            methods.append(
                "Tracking: objects found in every frame with the same settings, then paired "
                "between consecutive frames by minimising the total distance (the Hungarian "
                f"algorithm), with no link longer than {config.maximum_step_px:g} pixels. Tracks "
                f"shorter than {MIN_TRACK_FRAMES} frames are not reported, gaps are not closed "
                "and a gap is not closed."
                + (
                    " An object was looked for where its own speed and direction would have "
                    "carried it, not where it was."
                    if config.predict_motion
                    else ""
                )
                + (
                    " Where an object became two, or two became one, and their areas agreed "
                    "within a third, that was recorded on the tracks instead of one ending and "
                    "another starting."
                    if config.follow_divisions
                    else " An object that became two, or two that became one, are not followed "
                    "through it."
                )
            )
        if illumination is not None:
            methods.append(
                f"Illumination: every image divided by the flat field {illumination.flat_field}"
                + (
                    f", with the dark field {illumination.dark_field} subtracted first"
                    if illumination.dark_field
                    else ""
                )
                + ", each normalised to a mean of one so the overall level is unchanged"
            )
        if config.bleed_matrix:
            methods.append(
                f"Channel unmixing: the {len(config.bleed_matrix)} channels separated by solving "
                "the stated bleed matrix at every pixel, with negative solutions set to zero"
            )
        if config.normalise_exposure:
            methods.append(
                "Intensity: divided by each image's own exposure and gain, and reported at "
                f"{REFERENCE_EXPOSURE_MS:g} ms and gain 1"
            )
        if comparisons:
            methods.append(
                f"Group comparison: Welch's t-test per measure between {config.first_group} and "
                f"{config.second_group}, with Benjamini-Hochberg control of the false "
                "discovery rate"
            )
        return EngineOutput(
            ImagingResult(
                image_count=len(seen),
                projection=projection.value,
                planes_are=imaging.planes_are.value,
                stacked_images=len(stacked),
                scaled_images=len(scaled),
                channel_count=channel_count,
                segmentation_channel=config.segmentation_channel,
                channels=channels,
                object_count=total,
                reported_objects=len(_thinned_objects(measurements)),
                tracked_images=tracked_images,
                track_count=track_total,
                divisions_seen=divisions,
                joins_seen=joins,
                came_back_seen=came_back,
                maximum_step_px=config.maximum_step_px if config.track_objects else None,
                frames_channel=(
                    config.segmentation_channel or 0
                    if tracked_images and imaging.moments_per_channel is not None
                    else None
                ),
                tracks=tracks,
                growth=growth,
                excluded_border_objects=config.exclude_border_objects,
                images=reports,
                objects=_thinned_objects(measurements),
                comparisons=comparisons,
                first_group_images=sum(
                    1 for report in reports if report.group == config.first_group
                )
                if config.first_group
                else 0,
                flat_field=illumination.flat_field if illumination else None,
                dark_field=illumination.dark_field if illumination else None,
                estimated_field=illumination.estimated if illumination else False,
                field_crowding=estimated.crowding if estimated is not None else None,
                illumination_unevenness=list(illumination.unevenness) if illumination else [],
                illumination_clipped_pixels=illumination.clipped_pixels if illumination else 0,
                illumination_profile=illumination.profile if illumination else [],
                illumination_profile_channel=illumination.profile_channel if illumination else None,
                second_group_images=sum(
                    1 for report in reports if report.group == config.second_group
                )
                if config.second_group
                else 0,
                methods=methods,
                warnings=warnings,
                limitations=LIMITATIONS,
            )
        )

    def _group_of(self, config: ImagingConfig, metadata: Mapping[str, str]) -> str | None:
        """None when the metadata doesn't say."""
        if not config.group_column:
            return None
        value = metadata.get(config.group_column)
        return None if value is None else str(value)

    def _groups(
        self, config: ImagingConfig, images: Sequence[_Seen], *, counted: bool = True
    ) -> dict[str, str]:
        """`counted` is False while images are being read, when group sizes aren't known."""
        if not config.group_column:
            return {}
        if not any(image.metadata for image in images):
            raise InvalidInputError(
                "The dataset has no sample metadata, so there is nothing to group images by"
            )
        missing = [image.name for image in images if config.group_column not in image.metadata]
        if missing:
            columns = {key for image in images for key in image.metadata}
            raise InvalidInputError(no_such_column(config.group_column, columns))
        groups = {image.name: str(image.metadata[config.group_column]) for image in images}
        if not counted:
            return groups
        for name in (config.first_group, config.second_group):
            present = sum(1 for value in groups.values() if value == name)
            if present < _MINIMUM_PER_GROUP:
                raise InvalidInputError(
                    f"Group {name!r} has {present} images; at least "
                    f"{_MINIMUM_PER_GROUP} are needed to compare groups"
                )
        return groups

    def render_report(
        self,
        result: Mapping[str, Any],
        manifest: DatasetManifest,
        provenance: Mapping[str, Any],
    ) -> str:
        parsed = ImagingResult.model_validate(result)
        significant = [
            item for item in parsed.comparisons if item.q_value is not None and item.q_value < 0.05
        ]
        in_microns = parsed.scaled_images == parsed.image_count and parsed.image_count > 0
        area_heading = "Mean area (um2)" if in_microns else "Mean area (px)"
        lines = [
            "# Imaging report",
            "",
            BANNER,
            "",
            *dataset_section(manifest, provenance),
            "## Methods",
            "",
            *bullets(parsed.methods),
            "## Set",
            "",
            *bullets(
                [
                    f"{parsed.image_count} images, {parsed.object_count} objects segmented",
                    f"{parsed.reported_objects} objects listed in the run's results"
                    + (
                        ", taken evenly across the set; the per-image measures were taken on "
                        "every object"
                        if parsed.reported_objects < parsed.object_count
                        else ""
                    ),
                    f"A pixel size is known for {parsed.scaled_images} of {parsed.image_count} "
                    "images"
                    + (
                        ", so areas and lengths are given in micrometres as well as pixels"
                        if in_microns
                        else ", so measurements are reported in pixels"
                    ),
                    f"{parsed.first_group_images} and {parsed.second_group_images} images in the "
                    "two compared groups"
                    if parsed.comparisons
                    else "No group comparison was requested",
                ]
            ),
            *(
                [
                    "## Illumination",
                    "",
                    (
                        "Every image was divided by a flat field read off the images themselves, "
                        f"the median of each block over the set. {parsed.field_crowding:.0%} of "
                        "those blocks were bright in more than half the images, which is inside "
                        "what the estimate allows; above that it would be the objects' shadow "
                        "rather than the lighting. What it divides out is the lighting and "
                        "anything else that held still across the set."
                        if parsed.estimated_field
                        else f"Every image was divided by the flat field "
                        f"{escape(parsed.flat_field or '')}"
                    )
                    + (
                        f", with the dark field {escape(parsed.dark_field)} subtracted first"
                        if parsed.dark_field
                        else ""
                    )
                    + ". The gain field is normalised to a mean of one, so the correction changes "
                    "how the brightness is spread across the field and not the overall level.",
                    "",
                    *bullets(
                        [
                            "Illumination varied by "
                            + ", ".join(f"{value:.0%}" for value in parsed.illumination_unevenness)
                            + " of its own mean across the field"
                            + (
                                " (one figure per channel)"
                                if len(parsed.illumination_unevenness) > 1
                                else ""
                            ),
                            f"{many(parsed.illumination_clipped_pixels, 'pixel')} "
                            f"{agree(parsed.illumination_clipped_pixels, 'was', 'were')} "
                            "pushed above the "
                            "top of the range by the division and held there"
                            if parsed.illumination_clipped_pixels
                            else "No pixel was pushed above the top of the range",
                        ]
                    ),
                ]
                if parsed.flat_field or parsed.estimated_field
                else []
            ),
            "## Images",
            "",
            *table(
                ["Image", "Group", "Objects", "Covered", area_heading, "Focus", "SNR", "Threshold"],
                [
                    [
                        escape(report.image),
                        escape(report.group or ""),
                        str(report.object_count),
                        f"{report.covered_fraction:.1%}",
                        number(
                            report.mean_area_um2
                            if in_microns and report.mean_area_um2 is not None
                            else report.mean_area,
                            1,
                        ),
                        number(report.focus, 5),
                        number(report.signal_to_noise, 1),
                        number(report.threshold, 3),
                    ]
                    for report in parsed.images[:_REPORTED_ROWS]
                ],
            ),
            *(
                [
                    "## Channels",
                    "",
                    f"The objects were found in channel {parsed.segmentation_channel} and measured "
                    "in every channel."
                    if parsed.segmentation_channel is not None
                    else "The objects were found in the mean of the channels and measured in each "
                    "of them. A stain that sits in one channel is better segmented on the channel "
                    "that shows the shapes, which the run's segmentation_channel chooses.",
                    "",
                    *table(
                        ["Channel", "Inside objects", "Outside", "Enrichment"],
                        [
                            [
                                f"{channel.channel} ({channel.name})"
                                if channel.name
                                else str(channel.channel),
                                number(channel.mean_object_intensity, 3),
                                number(channel.mean_background_intensity, 3),
                                number(channel.enrichment, 1),
                            ]
                            for channel in parsed.channels
                        ],
                    ),
                ]
                if parsed.channels
                else []
            ),
            *_track_lines(parsed),
            "## Group comparison",
            "",
            f"{many(len(significant), 'measure')} of {len(parsed.comparisons)} differ at a "
            "false discovery rate of 5%. Strongest first, so the ones that passed are at the top."
            if parsed.comparisons
            else "No group comparison was requested.",
            "",
            *(
                table(
                    ["Measure", "First group", "Second group", "Difference", "p", "q"],
                    [
                        [
                            item.measure,
                            number(item.first_mean, 3),
                            number(item.second_mean, 3),
                            number(item.difference, 3),
                            number(item.p_value),
                            number(item.q_value),
                        ]
                        # Sorted, because the sentence above says how many passed and an
                        # unsorted table leaves the reader to work out which ones they were.
                        # A measure with no q-value could not be tested, so it sorts last.
                        for item in sorted(
                            parsed.comparisons,
                            key=lambda row: (row.q_value is None, row.q_value or 0.0),
                        )
                    ],
                )
                if parsed.comparisons
                else []
            ),
            "## Warnings",
            "",
            *bullets(escape(warning) for warning in parsed.warnings),
            "## Limitations",
            "",
            *bullets(parsed.limitations),
            *reproducibility_section(provenance),
        ]
        return "\n".join(lines)
