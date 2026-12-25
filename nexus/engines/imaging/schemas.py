from typing import Self

import numpy as np
from pydantic import BaseModel, Field, model_validator

from nexus.datasets.manifest import _MAX_CHANNELS
from nexus.engines.base import EngineConfig

# A detector recording more than this share of another channel is not bleeding through; the
# channels have been mixed up, or the stains cannot be told apart at all.
_MAX_BLEED = 0.5
# Below this the matrix is singular for the purposes of unmixing, whatever floating point says.
_LEAST_DETERMINANT = 1e-6


class ImagingConfig(EngineConfig):
    segmentation_channel: int | None = Field(
        default=None,
        ge=0,
        le=15,
        description=(
            "Which channel of a colour or multi-channel image to find objects in. None uses "
            "the mean of the "
            "channels, which is right for an image whose shapes are in all of them and wrong "
            "for one where a stain sits in a channel of its own."
        ),
    )
    smoothing: float = Field(
        default=1.0, ge=0, le=10, description="Gaussian blur before thresholding, in pixels"
    )
    flatten_radius: int = Field(
        default=0,
        ge=0,
        le=500,
        description="White top hat radius for uneven illumination; 0 leaves the background alone",
    )
    minimum_object_pixels: int = Field(
        default=30, ge=2, le=1_000_000, description="Smaller objects are treated as noise"
    )
    exclude_border_objects: bool = Field(
        default=True, description="Objects touching the edge are cut off, so they are left out"
    )
    split_touching_objects: bool = Field(
        default=True, description="Part objects that touch, instead of measuring them as one"
    )
    max_objects_per_image: int = Field(
        default=5000,
        ge=1,
        le=200_000,
        description="Objects measured per image, largest first; an image with more is reported "
        "as having hit the limit",
    )
    pixel_size_um: float | None = Field(
        default=None,
        gt=0,
        le=10_000,
        description=(
            "Width of one pixel in micrometres, used for images whose metadata does not state "
            "one. Without it, measurements stay in pixels."
        ),
    )
    track_objects: bool = Field(
        default=False,
        description=(
            "Follow each object from frame to frame, for a stack the manifest says holds "
            "moments. The per-image measurements still describe the frame the projection "
            "names; this adds how the objects moved between them."
        ),
    )
    maximum_step_px: float = Field(
        default=15.0,
        gt=0,
        le=500,
        description=(
            "How far an object may move between consecutive frames and still be called the "
            "same object. Too large links strangers, too small breaks a track in two."
        ),
    )
    predict_motion: bool = Field(
        default=False,
        description=(
            "Look for an object where its own speed and direction would have carried it, "
            "rather than where it was. It halves the identities swapped where objects travel "
            "straight and fast, and makes things worse where they wander: on generated series "
            "at 8 pixels a frame it cut swaps from 20 to 9, and on a random walk it raised "
            "them from 39 to 57 and broke the tracks into half as many pieces again."
        ),
    )
    follow_divisions: bool = Field(
        default=False,
        description=(
            "Where an object became two, or two became one, and their areas agree, record it "
            "on the tracks involved instead of simply ending one and starting another. On "
            "generated series every planted division came back, with about one call in seven "
            "being something else: usually an object lost and found again, sometimes two that "
            "touched and parted. It is a reading of the pixels, not of biology."
        ),
    )
    normalise_exposure: bool = Field(
        default=False,
        description=(
            "Divide each image's intensities by its own exposure and gain, so that intensities "
            "recorded in different sessions can be compared. Needs an exposure_ms or a gain "
            "column for every image; the values are then intensity at 100 ms and gain 1, which "
            "is a convention and not the detector's own number."
        ),
    )
    use_flat_field: bool = Field(
        default=True,
        description=(
            "Divide each image by the dataset's flat field, where it carries one, so that an "
            "intensity means the same at the edge of the field as in the middle. Set it false "
            "to measure the images as the detector wrote them."
        ),
    )
    estimate_flat_field: bool = Field(
        default=False,
        description=(
            "Where the dataset carries no flat field, read one off the images themselves: the "
            "per-block median over the set, which is the lighting wherever the objects are "
            "sparse and move about. It cannot tell the lighting from a background of its own, "
            "and it is refused where the objects crowd the frame or sit in the same place, "
            "because correcting by a field made of their shadow is worse than not correcting."
        ),
    )
    bleed_matrix: list[list[float]] = Field(
        default_factory=list,
        max_length=_MAX_CHANNELS,
        description=(
            "How much of each channel's light the detectors record, measured on single-stain "
            "controls: row i, column j is the share of channel j's signal that appears in "
            "channel i, and the diagonal is 1. Given one, the channels are unmixed by solving "
            "that system at every pixel. Nothing here measures the matrix: it comes from the "
            "controls, and a guessed one moves signal between channels for no reason."
        ),
    )
    group_column: str | None = Field(
        default=None, description="Metadata column holding the two groups to compare"
    )
    first_group: str | None = Field(
        default=None, description="Value in that column naming the first group"
    )
    second_group: str | None = Field(
        default=None, description="Value naming the group it is compared with"
    )

    @model_validator(mode="after")
    def _check_groups(self) -> Self:
        named = (self.group_column, self.first_group, self.second_group)
        if any(named) and not all(named):
            raise ValueError(
                "to compare groups, give group_column, first_group and second_group together"
            )
        if self.first_group is not None and self.first_group == self.second_group:
            raise ValueError("the two groups must differ")
        return self

    @model_validator(mode="after")
    def _check_bleed(self) -> Self:
        if not self.bleed_matrix:
            return self
        size = len(self.bleed_matrix)
        if size < 2:
            raise ValueError("a bleed matrix describes two channels or more")
        if any(len(row) != size for row in self.bleed_matrix):
            raise ValueError(f"the bleed matrix must be square; it has {size} rows")
        for index, row in enumerate(self.bleed_matrix):
            if row[index] != 1.0:
                raise ValueError(
                    "the diagonal of a bleed matrix is 1: a channel records all of its own "
                    f"signal, and row {index} says {row[index]:g}"
                )
            for other, share in enumerate(row):
                if other != index and not 0.0 <= share < _MAX_BLEED:
                    raise ValueError(
                        f"row {index} column {other} is {share:g}; a bleed share is between 0 "
                        f"and {_MAX_BLEED:g}. More than that is not bleed-through but the wrong "
                        "channel being called the stain."
                    )
        # Hard to trigger while every share is under a half, and cheap beside the inverse this
        # matrix is put to at every pixel of every channel of every image.
        matrix = np.asarray(self.bleed_matrix, dtype=float)
        if abs(float(np.linalg.det(matrix))) < _LEAST_DETERMINANT:
            raise ValueError(
                "the bleed matrix cannot be inverted, so the channels it describes cannot be "
                "told apart: two of them record the same mixture"
            )
        return self


class ObjectMeasurement(BaseModel):
    image: str
    label: int
    area: float
    equivalent_diameter: float
    perimeter: float
    eccentricity: float
    solidity: float
    mean_intensity: float
    centroid_row: float
    centroid_column: float
    channel_means: list[float] = Field(
        default_factory=list,
        description="Mean intensity inside the object in each channel, for a colour image",
    )
    area_um2: float | None = None
    equivalent_diameter_um: float | None = None
    perimeter_um: float | None = None


class ChannelReport(BaseModel):
    channel: int
    name: str = Field(default="", description="What the channel holds, where the manifest names it")
    mean_object_intensity: float
    mean_background_intensity: float
    enrichment: float = Field(
        description="Mean intensity inside the objects over the mean outside them"
    )


class ImageReport(BaseModel):
    image: str
    width: int
    height: int
    group: str | None = None
    pixel_size_um: float | None = Field(
        default=None, description="Width of one pixel in micrometres, when it is known"
    )
    threshold: float = Field(description="The intensity Otsu's method chose for this image")
    object_count: int
    objects_per_megapixel: float
    covered_fraction: float = Field(description="Share of the image inside an object")
    mean_area: float
    mean_area_um2: float | None = None
    objects_per_square_mm: float | None = None
    mean_eccentricity: float
    mean_solidity: float
    mean_object_intensity: float
    channel_means: list[float] = Field(
        default_factory=list, description="Mean object intensity in each channel, in channel order"
    )
    focus: float
    signal_to_noise: float | None = Field(
        default=None,
        description="Object mean minus background mean, over the background spread. Missing where "
        "the plane holds no foreground or no background, or the background has no spread at all",
    )
    saturated_fraction: float
    exposure_ms: float | None = Field(
        default=None, description="How long the detector collected light, where it was stated"
    )
    gain: float | None = Field(
        default=None, description="How much the signal was amplified, where it was stated"
    )


class MeasureComparison(BaseModel):
    measure: str
    first_mean: float
    second_mean: float
    difference: float
    p_value: float | None = Field(
        default=None,
        description="Welch's test on this measure across the two groups. Missing where the test "
        "could not be run: neither group varied at all, or too few images carried the measure",
    )
    q_value: float | None = Field(
        default=None, description="The p-value after false discovery control, where there was one"
    )
    images_compared: int = Field(
        default=0, description="Images that carried this measure, over both groups"
    )


class GrowthOverFrames(BaseModel):
    """Whether the objects changed size over the frames, one rate per track."""

    tracks: int = Field(description="Tracks long enough to fit a rate to")
    median_area_per_frame_px: float
    mean_area_per_frame_px: float
    statistic: float = Field(description="One-sample t over the tracks' own rates")
    p_value: float
    median_area_per_frame_um2: float | None = Field(
        default=None, description="The same rate in micrometres, where the pixel size is known"
    )


class ObjectTrack(BaseModel):
    image: str
    identifier: int
    first_frame: int
    frames: int = Field(description="Frames the object was seen in")
    displacement_px: float = Field(description="Distance from the first frame to the last")
    path_length_px: float = Field(description="Distance travelled along the path")
    mean_step_px: float = Field(description="Mean distance between consecutive frames")
    straightness: float = Field(
        description="Displacement over path length: 1 is a straight line, 0 a walk that returns"
    )
    mean_area_px: float
    area_per_frame_px: float | None = Field(
        default=None,
        description=(
            "Least-squares change in the object's area per frame, in pixels. None where the "
            "track was seen in too few frames for a line to mean anything."
        ),
    )
    mean_step_um: float | None = Field(
        default=None, description="Mean step in micrometres, where the pixel size is known"
    )
    rows: list[float] = Field(description="Centre row in each frame it was seen in")
    columns: list[float] = Field(description="Centre column in each frame it was seen in")
    areas: list[float] = Field(
        default_factory=list,
        description=(
            "Area in pixels in each frame it was seen in, so a rate can be read as a line "
            "rather than taken on trust"
        ),
    )
    seen_in: list[int] = Field(
        default_factory=list,
        description="The frames it was seen in, which skip any it spent inside another object",
    )
    parent: int | None = Field(
        default=None,
        description=(
            "The track in the same image this one appeared out of, where an object became two "
            "and the areas agree. Only set where divisions were followed."
        ),
    )
    merged_into: int | None = Field(
        default=None,
        description=(
            "The track in the same image this one ran into, where two objects became one and "
            "the areas agree. Only set where divisions were followed."
        ),
    )
    paused_frames: int = Field(
        default=0,
        description=(
            "Frames this track spent inside another object before coming out of it again at "
            "the area it went in with. Its steps across that gap cover several frames."
        ),
    )


class ImagingResult(BaseModel):
    image_count: int
    projection: str = Field(
        default="single_plane", description="How a stack of planes was reduced to the one measured"
    )
    planes_are: str = Field(
        default="unstated",
        description="What a stack's planes were: depths, moments, or not stated in the manifest",
    )
    stacked_images: int = Field(
        default=0, description="Images that held more than one plane before projection"
    )
    scaled_images: int = Field(
        default=0, description="Images whose pixel size is known, so measured in micrometres"
    )
    channel_count: int = Field(
        default=0, description="Channels in the images; 0 for a greyscale set"
    )
    segmentation_channel: int | None = Field(
        default=None, description="The channel the objects were found in, where one was chosen"
    )
    channels: list[ChannelReport] = Field(
        default_factory=list, description="Each channel over the whole set"
    )
    object_count: int = Field(description="Objects segmented over the whole set")
    reported_objects: int = Field(
        description=(
            "Objects carried in the result. Past the cap they are taken evenly across the whole "
            "set, so every image keeps a share, and figures drawn from them are of a sample"
        )
    )
    tracked_images: int = Field(
        default=0, description="Images whose frames were followed from one to the next"
    )
    track_count: int = Field(default=0, description="Tracks found, before the reporting cap")
    divisions_seen: int = Field(
        default=0, description="Tracks that began where another object divided, across every series"
    )
    joins_seen: int = Field(
        default=0, description="Tracks that ended by running into another object"
    )
    came_back_seen: int = Field(
        default=0,
        description=(
            "Tracks that ran into another object and came out of it again at the area they "
            "went in with, which is two objects touching rather than one dividing"
        ),
    )
    maximum_step_px: float | None = Field(
        default=None, description="The step a link was allowed, where tracking ran"
    )
    frames_channel: int | None = Field(
        default=None,
        description=(
            "Where the file interleaves channels and moments, the channel whose moments were "
            "followed. The other channels hold the same moments in another stain, so following "
            "them too would follow every object more than once."
        ),
    )
    tracks: list[ObjectTrack] = Field(
        default_factory=list, description="The longest tracks, longest first"
    )
    excluded_border_objects: bool = Field(
        default=False,
        description="Whether objects touching the edge of a frame were left out of the run",
    )
    growth: GrowthOverFrames | None = Field(
        default=None,
        description=(
            "Whether the objects grew or shrank over the frames, taking each track as one "
            "observation. Only where objects were followed and enough tracks were long enough."
        ),
    )
    images: list[ImageReport]
    objects: list[ObjectMeasurement] = Field(
        description=(
            "One row per object, up to a cap, thinned evenly across the set past it. "
            "`object_count` says how many there were; the per-image measures were taken on all "
            "of them."
        )
    )
    comparisons: list[MeasureComparison]
    first_group_images: int = 0
    second_group_images: int = 0
    flat_field: str | None = Field(
        default=None, description="The flat field the images were divided by, where there was one"
    )
    dark_field: str | None = Field(
        default=None, description="The dark field subtracted before that division"
    )
    estimated_field: bool = Field(
        default=False,
        description=(
            "True where the field was read off the images themselves instead of photographed. "
            "It holds the lighting and whatever else held still across the set."
        ),
    )
    field_crowding: float | None = Field(
        default=None,
        description=(
            "Share of the field's blocks that were bright in more than half the images, where a "
            "field was estimated. Above 0.02 the estimate is the objects' shadow and is refused."
        ),
    )
    illumination_unevenness: list[float] = Field(
        default_factory=list,
        description=(
            "Per channel, how uneven the illumination was across the field before correction: "
            "the 1st to 99th percentile spread of the gain as a share of its own mean"
        ),
    )
    illumination_clipped_pixels: int = Field(
        default=0, description="Pixels the division pushed above the top of the range"
    )
    illumination_profile: list[list[float]] = Field(
        default_factory=list,
        description=(
            "The gain field of one channel averaged into blocks, so the shape of the lighting "
            "can be drawn. A summary: the field itself is a file of the dataset"
        ),
    )
    illumination_profile_channel: int | None = Field(
        default=None, description="Which channel's field the profile summarises"
    )
    methods: list[str]
    warnings: list[str]
    limitations: list[str]
