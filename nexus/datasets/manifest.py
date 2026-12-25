"""The dataset manifest: what a dataset is, where it came from and how to read it."""

from collections import Counter
from datetime import date
from enum import StrEnum
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, StringConstraints, model_validator

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)]
ColumnName = Annotated[str, StringConstraints(min_length=1, max_length=200)]
FileName = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,199}$")]
Sha256 = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
DatasetSlug = Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9_-]{2,99}$")]


class Modality(StrEnum):
    TRANSCRIPTOMICS = "transcriptomics"
    PROTEIN = "protein"
    COMPOUND = "compound"
    IMAGING = "imaging"
    LITERATURE = "literature"
    MICROBIOME = "microbiome"
    STRUCTURE = "structure"
    PROFILE = "profile"


class FileRole(StrEnum):
    EXPRESSION_MATRIX = "expression_matrix"
    SAMPLE_METADATA = "sample_metadata"
    PROTEIN_SEQUENCES = "protein_sequences"
    STRUCTURE_MODEL = "structure_model"
    TAXON_TABLE = "taxon_table"
    COMPOUND_TABLE = "compound_table"
    IMAGE = "image"
    RECORD_TABLE = "record_table"
    FEATURE_ANNOTATION = "feature_annotation"
    PROFILE_LIBRARY = "profile_library"
    FLAT_FIELD = "flat_field"
    DARK_FIELD = "dark_field"
    SCALE_SOURCE = "scale_source"


# Roles a modality may carry at most one of, beyond the ones it requires.
OPTIONAL_ROLES = {Modality.TRANSCRIPTOMICS: {FileRole.FEATURE_ANNOTATION}}

# Modalities that are missing from both tables cannot be registered yet.
REQUIRED_ROLES = {
    Modality.TRANSCRIPTOMICS: {FileRole.EXPRESSION_MATRIX, FileRole.SAMPLE_METADATA},
    Modality.PROTEIN: {FileRole.PROTEIN_SEQUENCES},
    Modality.MICROBIOME: {FileRole.TAXON_TABLE, FileRole.SAMPLE_METADATA},
    Modality.COMPOUND: {FileRole.COMPOUND_TABLE},
    Modality.LITERATURE: {FileRole.RECORD_TABLE},
    Modality.PROFILE: {FileRole.PROFILE_LIBRARY},
}
# Modalities whose matrix is read the same way, each with its own role for that file.
MATRIX_ROLE = {
    Modality.TRANSCRIPTOMICS: FileRole.EXPRESSION_MATRIX,
    Modality.MICROBIOME: FileRole.TAXON_TABLE,
}
# Modalities whose files all have one role, in any number: one structure per file.
REPEATED_ROLE = {Modality.STRUCTURE: FileRole.STRUCTURE_MODEL}
# Modalities with one file per sample and an optional table of metadata about those samples.
GALLERY_ROLE = {Modality.IMAGING: FileRole.IMAGE}


class Orientation(StrEnum):
    SAMPLES_BY_FEATURES = "samples_by_features"
    FEATURES_BY_SAMPLES = "features_by_samples"


class ValueScale(StrEnum):
    COUNTS = "counts"
    LINEAR = "linear"
    LOG2 = "log2"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Source(_Strict):
    repository: Text = Field(description="For example GEO, GDC, or 'synthetic'")
    accession: Text | None = None
    url: HttpUrl | None = None
    retrieved_at: date


class Access(_Strict):
    """Controlled-access data is refused; we can't protect it yet."""

    classification: Literal["public", "synthetic"]
    license_or_terms: Text
    controlled_access: Literal[False] = False


class Biology(_Strict):
    organism: Text
    modality: Modality
    tissue: Text | None = None


class Study(_Strict):
    design: Text
    sample_count: int | None = Field(
        default=None, ge=1, description="Samples, or sequences in a protein dataset"
    )


class Measurement(_Strict):
    """How to read the matrix. Never guessed."""

    orientation: Orientation
    value_scale: ValueScale


class Projection(StrEnum):
    """How to flatten a stack."""

    SINGLE_PLANE = "single_plane"
    MAXIMUM = "maximum"
    MEAN = "mean"
    PLANE = "plane"


class StackAxis(StrEnum):
    """What the planes of a stack are."""

    DEPTH = "depth"
    TIME = "time"
    CHANNEL = "channel"
    UNSTATED = "unstated"


class PlaneOrder(StrEnum):
    """Which axis runs first when a file has channels and depths."""

    CHANNEL_MAJOR = "channel_major"
    """Every depth of the first channel, then every depth of the second."""

    DEPTH_MAJOR = "depth_major"
    """Every channel of the first depth, then every channel of the second."""


# More planes than this are a depth or a time series read as channels by mistake. A microscope
# with more than sixteen detectors is a spectral instrument, which this does not pretend to read.
_MAX_CHANNELS = 16
# A stack deeper than this in one channel is a time series or a mosaic called a depth stack.
_MAX_DEPTHS = 1_000


class Imaging(_Strict):
    """Stacks are only read when this says how."""

    projection: Projection = Field(
        default=Projection.SINGLE_PLANE,
        description="single_plane refuses a stack rather than flattening it by guesswork",
    )
    planes_are: StackAxis = Field(
        default=StackAxis.UNSTATED,
        description=(
            "What the planes of a stack are. With 'time' only one frame may be taken, because "
            "a maximum or a mean over moments is a measurement of no moment."
        ),
    )
    plane_index: int | None = Field(
        default=None, ge=0, le=10_000, description="Required by, and only by, the plane projection"
    )
    time_index: int | None = Field(
        default=None,
        ge=0,
        le=100_000,
        description=(
            "Which moment of a file that holds a series of volumes to measure. Without it such "
            "a file is refused rather than flattened across depths and moments at once."
        ),
    )
    channel_names: list[str] = Field(
        default_factory=list,
        max_length=_MAX_CHANNELS,
        description=(
            "What each channel of a multi-channel image holds, in the order the planes are "
            "stored: the stains or the markers. Only meaningful when the planes are channels, "
            "and it must name every one of them."
        ),
    )
    depths_per_channel: int | None = Field(
        default=None,
        ge=2,
        le=_MAX_DEPTHS,
        description=(
            "How many depths each channel of the file holds, for a file that holds channels and "
            "depths at once. With it the planes are read as that many depths per channel, the "
            "projection flattens the depths of each channel, and the channels stay channels."
        ),
    )
    moments_per_channel: int | None = Field(
        default=None,
        ge=2,
        le=100_000,
        description=(
            "How many moments each channel of the file holds, for a multi-channel time lapse. "
            "The moments are not flattened, because a mean of a moving object is a smear: "
            "'time_index' says which moment the still measurements are taken from, and object "
            "tracking follows every moment of the channel it segments on."
        ),
    )
    plane_order: PlaneOrder = Field(
        default=PlaneOrder.CHANNEL_MAJOR,
        description=(
            "Whether the planes of such a file run channel by channel or depth by depth. Read "
            "only with 'depths_per_channel' or 'moments_per_channel' and ignored without them, "
            "out and read back carries every field whether it means anything or not. There is "
            "no way to tell the two orders apart from the pixels, so the manifest has to say."
        ),
    )
    dicom_series: bool = Field(
        default=False,
        description=(
            "Read the DICOM files of one series as one volume rather than as separate "
            "images, which is how a scanner usually writes a study: one file per slice. The "
            "slices are ordered by where they sit, and the series becomes a stack flattened "
            "like any other."
        ),
    )

    @model_validator(mode="after")
    def _check_plane(self) -> Self:
        if (self.projection is Projection.PLANE) != (self.plane_index is not None):
            raise ValueError("'plane_index' is needed exactly when the projection is 'plane'")
        if (
            self.planes_are is StackAxis.CHANNEL
            and self.depths_per_channel is None
            and self.projection is not Projection.SINGLE_PLANE
        ):
            raise ValueError(
                "planes that are channels are not flattened by a projection: a maximum over "
                "two stains is neither stain, and a mean of them is a colour nobody recorded. "
                "They are read as the channels they are, and a run chooses which to find "
                "objects in. Leave the projection unset, or say how deep each channel is with "
                "'depths_per_channel' and the projection will flatten the depths instead."
            )
        if self.depths_per_channel is not None:
            if self.planes_are is not StackAxis.CHANNEL:
                raise ValueError(
                    "'depths_per_channel' describes a file whose planes are channels, each "
                    "holding that many depths: set 'planes_are' to channel"
                )
            if self.projection is Projection.SINGLE_PLANE:
                raise ValueError(
                    "a file holding channels and depths at once needs a projection over the "
                    "depths of each channel: set 'imaging.projection' to maximum, mean or plane"
                )
        if self.moments_per_channel is not None:
            if self.depths_per_channel is not None:
                raise ValueError(
                    "a file cannot be split along depths and moments at once: that is three "
                    "axes in one stack, and nothing here reads it. State the one the file holds."
                )
            if self.planes_are is not StackAxis.CHANNEL:
                raise ValueError(
                    "'moments_per_channel' describes a file whose planes are channels, each "
                    "holding that many moments: set 'planes_are' to channel"
                )
            if self.time_index is None:
                raise ValueError(
                    "a multi-channel time lapse needs 'time_index' to say which moment the "
                    "still measurements describe; the moments cannot be flattened into one"
                )
        if self.channel_names and self.planes_are is not StackAxis.CHANNEL:
            raise ValueError(
                "'channel_names' says what each channel holds, so the planes have to be "
                "channels: set 'planes_are' to channel"
            )
        if self.planes_are is StackAxis.TIME and self.projection in {
            Projection.MAXIMUM,
            Projection.MEAN,
        }:
            raise ValueError(
                "planes taken at different times cannot be flattened into one: a maximum over "
                "moments is a measurement of no moment, and a mean of a moving object is a "
                "smear. Choose a frame with the 'plane' projection, or measure the frames as "
                "separate images."
            )
        return self


class MetadataColumns(_Strict):
    sample_id: ColumnName
    subject_id: ColumnName | None = Field(
        default=None, description="Set this when a subject can have several samples"
    )
    batch: ColumnName | None = None


class ManifestFile(_Strict):
    name: FileName
    role: FileRole
    sha256: Sha256 | None = Field(default=None, description="Checked against the upload if given")


class DatasetManifest(_Strict):
    schema_version: Literal["1"] = "1"
    dataset_id: DatasetSlug
    name: Text
    description: str = Field(default="", max_length=5000)
    source: Source
    access: Access
    biology: Biology
    study: Study
    measurement: Measurement | None = None
    imaging: Imaging | None = None
    metadata_columns: MetadataColumns | None = None
    files: list[ManifestFile] = Field(min_length=1, max_length=200)

    @model_validator(mode="after")
    def _check_files(self) -> Self:
        if len({file.name for file in self.files}) != len(self.files):
            raise ValueError("file names must be unique")
        modality = self.biology.modality
        required = REQUIRED_ROLES.get(modality)
        repeated = REPEATED_ROLE.get(modality)
        optional = OPTIONAL_ROLES.get(modality, set())
        if required:
            counted = Counter(file.role for file in self.files)
            allowed = Counter(required) + Counter(dict.fromkeys(optional, 1))
            if any(counted[role] != 1 for role in required) or counted - allowed:
                roles = " and one ".join(sorted(required))
                raise ValueError(
                    f"{modality} needs exactly one {roles}"
                    + (f", and at most one {' or '.join(sorted(optional))}" if optional else "")
                )
        if repeated and any(file.role is not repeated for file in self.files):
            raise ValueError(f"every {modality} file must be a {repeated}")
        gallery = GALLERY_ROLE.get(modality)
        if gallery:
            counts = Counter(file.role for file in self.files)
            # One flat field and one dark field are allowed. They aren't samples.
            alone = {
                FileRole.SAMPLE_METADATA,
                FileRole.FLAT_FIELD,
                FileRole.DARK_FIELD,
                FileRole.SCALE_SOURCE,
            }
            extra = set(counts) - {gallery} - alone
            if extra or any(counts[role] > 1 for role in alone) or not counts[gallery]:
                raise ValueError(
                    f"{modality} needs at least one {gallery} and at most one "
                    f"{FileRole.SAMPLE_METADATA}, one {FileRole.FLAT_FIELD}, one "
                    f"{FileRole.DARK_FIELD} and one {FileRole.SCALE_SOURCE}"
                )
            if counts[FileRole.DARK_FIELD] and not counts[FileRole.FLAT_FIELD]:
                raise ValueError(
                    f"a {FileRole.DARK_FIELD} describes what the detector reads with no light, "
                    f"which is only usable beside a {FileRole.FLAT_FIELD}"
                )
            has_metadata = bool(counts[FileRole.SAMPLE_METADATA])
            if has_metadata != (self.metadata_columns is not None):
                raise ValueError(
                    f"a {modality} dataset needs 'metadata_columns' exactly when it has a "
                    f"{FileRole.SAMPLE_METADATA} file"
                )
            if self.measurement is not None:
                raise ValueError(f"'measurement' does not apply to {modality}")
        if self.imaging is not None and modality is not Modality.IMAGING:
            raise ValueError(f"'imaging' does not apply to {modality}")
        describes_matrix = (self.measurement is not None, self.metadata_columns is not None)
        if modality in MATRIX_ROLE and not all(describes_matrix):
            raise ValueError(f"{modality} needs 'measurement' and 'metadata_columns'")
        if (
            modality is Modality.MICROBIOME
            and self.measurement is not None
            and self.measurement.value_scale is not ValueScale.COUNTS
        ):
            raise ValueError("a microbiome table must hold read counts")
        matrixless = (
            Modality.PROTEIN,
            Modality.STRUCTURE,
            Modality.COMPOUND,
            Modality.LITERATURE,
        )
        if modality in matrixless and any(describes_matrix):
            raise ValueError(f"'measurement' and 'metadata_columns' do not apply to {modality}")
        return self

    def file(self, role: FileRole) -> ManifestFile:
        return next(file for file in self.files if file.role is role)

    def optional_file(self, role: FileRole) -> ManifestFile | None:
        """None if the dataset doesn't have one."""
        return next((file for file in self.files if file.role is role), None)
