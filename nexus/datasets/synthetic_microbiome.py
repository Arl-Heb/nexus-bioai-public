"""Synthetic microbiome counts with a known answer."""

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field

from nexus.datasets.manifest import (
    Access,
    Biology,
    DatasetManifest,
    FileRole,
    ManifestFile,
    Measurement,
    MetadataColumns,
    Modality,
    Orientation,
    Source,
    Study,
    ValueScale,
)

TABLE_NAME = "taxon_table.csv"
METADATA_NAME = "sample_metadata.csv"


class SyntheticMicrobiomeConfig(BaseModel):
    """Cohorts that share ``biology_seed`` share their taxa and their true effects."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    dataset_id: str = Field(
        default="synthetic-microbiome", description="Name the dataset is written under"
    )
    biology_seed: int = Field(default=1, ge=0, description="Seed for the taxa and the true effects")
    cohort_seed: int = Field(
        default=1, ge=0, description="Seed for the samples drawn from that community"
    )
    samples: int = Field(default=80, ge=8, le=5000, description="Samples in the cohort")
    taxa: int = Field(default=150, ge=10, le=20_000, description="Taxa in the table")
    affected_taxa: int = Field(
        default=10, ge=0, description="Taxa that really do differ between the groups"
    )
    log2_fold_change: float = Field(
        default=2.0, ge=0, le=10, description="Change in the mean abundance of an affected taxon"
    )
    concentration: float = Field(
        default=1.0,
        gt=0,
        le=1e4,
        description=(
            "Dirichlet concentration: lower means communities differ more and the table is "
            "sparser. The default leaves about a quarter of the cells empty."
        ),
    )
    samples_per_subject: int = Field(
        default=1,
        ge=1,
        le=20,
        description=(
            "Samples drawn from each subject's own community, as a study that reads one subject "
            "several times produces. Repeated samples share the subject's community, so they are "
            "not independent of each other."
        ),
    )
    crossover: bool = Field(
        default=False,
        description=(
            "Read every subject in both conditions, as a crossover or a before-and-after study "
            "does. The effect is applied to the subject's own community, so it is consistent "
            "within a subject while subjects still differ from each other."
        ),
    )
    drawn_sequences: bool = Field(
        default=False,
        description=(
            "Give each subject their own order of the conditions rather than one order for "
            "everybody, which is what makes a crossover a crossover: only then can what the "
            "period before left behind be told from the condition itself."
        ),
    )
    second_carry_over: float = Field(
        default=0.0,
        ge=0,
        le=1,
        description=(
            "What is still there two periods after the condition that caused it, as a share "
            "of the change. 0 leaves nothing beyond the period immediately after."
        ),
    )
    carry_over: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description=(
            "How much of the planted change lingers into the period after the condition that "
            "caused it, as a share of that change. Needs drawn_sequences, since with one order "
            "for everybody a carry-over cannot be separated from the condition."
        ),
    )
    crossover_conditions: int = Field(
        default=2,
        ge=2,
        le=6,
        description=(
            "How many conditions each subject is read in. The planted change is applied in the "
            "last of them and in no other, so the conditions differ and a follow-up has "
            "something to find: which pairs differ is then known as well as whether any do."
        ),
    )
    blank_samples: int = Field(
        default=0,
        ge=0,
        le=50,
        description=(
            "Negative controls to add beside the cohort, marked 'blank' in the condition "
            "column. A blank is read shallowly and holds only the contaminant taxa."
        ),
    )
    measure_concentration: bool = Field(
        default=False,
        description=(
            "Add a dna_concentration column, in nanograms per microlitre, drawn log-uniformly "
            "between 0.5 and 50, and let the kit contaminant's share of a sample follow it. "
            "The kit contributes a fixed mass whatever the sample holds, so it dominates a "
            "sample with little DNA and disappears into one with plenty. Needs "
            "contaminant_taxa."
        ),
    )
    contaminant_taxa: int = Field(
        default=0,
        ge=0,
        description=(
            "Taxa that come from the kit rather than the community: present in every blank "
            "and, at a low level, in the samples too. Needs blank_samples to be visible."
        ),
    )
    contaminated_share: float = Field(
        default=1.0,
        gt=0.0,
        le=1.0,
        description=(
            "Share of the samples the kit contamination lands in. 1.0 is a contaminant carried "
            "by every sample, which is what a reagent gives and what the prevalence test cannot "
            "see; below 1.0 it lands in that fraction of samples, drawn at random, as a "
            "sporadic contaminant from handling does. Needs contaminant_taxa."
        ),
    )
    one_sided: bool = Field(
        default=False,
        description=(
            "Move every affected taxon the same way instead of half each way. A one-sided "
            "change alters the whole community's composition, which is the case a centred "
            "log-ratio handles worst, because the reference it divides by moves too."
        ),
    )
    exposure: bool = Field(
        default=False,
        description=(
            "Give each subject an exposure between 0 and 1 and scale the planted effect by it, "
            "so the community shifts along a measured quantity rather than between two groups. "
            "The value is written to the metadata as 'exposure'; the condition column still "
            "splits the subjects at the halfway mark."
        ),
    )
    minimum_depth: int = Field(
        default=2000, ge=100, le=10**7, description="Fewest reads a sample is given"
    )
    maximum_depth: int = Field(
        default=20000, ge=100, le=10**7, description="Most reads a sample is given"
    )


# The generator's DNA concentrations, in nanograms per microlitre: the span a kit's own
# fluorometer reading covers, and the fixed mass the kit itself contributes.
_MINIMUM_CONCENTRATION = 0.5
_MAXIMUM_CONCENTRATION = 50.0
_KIT_MASS = 0.5


@dataclass(frozen=True)
class SyntheticMicrobiome:
    manifest: DatasetManifest
    counts: pd.DataFrame
    metadata: pd.DataFrame
    # True log2 change of the affected taxa in the case group.
    true_effects: dict[str, float]
    # Taxa planted as coming from the kit rather than from any community.
    contaminants: tuple[str, ...] = ()

    def write(self, directory: Path) -> None:
        """Write the two data files, the manifest and the known truth."""
        directory.mkdir(parents=True, exist_ok=True)
        self.counts.to_csv(directory / TABLE_NAME, lineterminator="\n")
        self.metadata.to_csv(directory / METADATA_NAME, lineterminator="\n")
        (directory / "manifest.json").write_text(
            self.manifest.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )
        (directory / "known_truth.json").write_text(
            json.dumps(self.true_effects, indent=2) + "\n", encoding="utf-8"
        )


def _condition_names(
    condition: NDArray[np.int64], config: SyntheticMicrobiomeConfig
) -> NDArray[np.str_]:
    """Name each sample's condition: case and control, or visit1..visitN past two of them."""
    if config.crossover and config.crossover_conditions > 2:
        return np.asarray([f"visit{index + 1}" for index in condition], dtype=np.str_)
    return np.asarray(np.where(condition == 1, "case", "control"), dtype=np.str_)


def generate_microbiome(config: SyntheticMicrobiomeConfig) -> SyntheticMicrobiome:
    """Draw Dirichlet communities and sequence them. One configuration, one dataset."""
    if config.affected_taxa > config.taxa:
        raise ValueError("affected_taxa cannot exceed taxa")
    if config.maximum_depth < config.minimum_depth:
        raise ValueError("maximum_depth cannot be below minimum_depth")
    if (config.drawn_sequences or config.carry_over) and not config.crossover:
        raise ValueError("drawn_sequences and carry_over describe a crossover; set crossover")
    if config.second_carry_over and not config.carry_over:
        raise ValueError("second_carry_over is what is left after carry_over; set carry_over too")
    if config.carry_over and not config.drawn_sequences:
        raise ValueError(
            "a carry-over needs drawn_sequences: with one order for everybody nothing separates "
            "it from the condition that caused it"
        )
    if config.contaminated_share < 1.0 and not config.contaminant_taxa:
        raise ValueError("contaminated_share says where the kit contamination lands; set "
                         "contaminant_taxa")  # fmt: skip
    biology = np.random.default_rng([config.biology_seed, 0])
    cohort = np.random.default_rng([config.biology_seed, config.cohort_seed, 1])

    taxa = pd.Index([f"OTU{index:05d}" for index in range(config.taxa)], name="taxon_id")
    # A log-normal community: a few common taxa and a long tail of rare ones, as observed.
    baseline = np.exp(biology.normal(0, 1.5, config.taxa))
    baseline /= baseline.sum()
    affected = biology.choice(config.taxa, config.affected_taxa, replace=False)
    effects = np.zeros(config.taxa)
    directions = (
        np.ones(config.affected_taxa)
        if config.one_sided
        else biology.choice([-1.0, 1.0], config.affected_taxa)
    )
    effects[affected] = directions * config.log2_fold_change

    case_mean = baseline * np.exp2(effects)
    case_mean /= case_mean.sum()
    if config.crossover:
        # Each subject is in every condition. Only the last condition changes, so we know which
        # pairs should differ.
        conditions = config.crossover_conditions
        subject_of = np.arange(config.samples) // conditions
        subjects = int(subject_of[-1]) + 1
        period = np.arange(config.samples) % conditions
        if config.drawn_sequences:
            sequences = np.stack([cohort.permutation(conditions) for _ in range(subjects)])
        else:
            sequences = np.tile(np.arange(conditions), (subjects, 1))
        condition = sequences[subject_of, period]
        own = np.stack(
            [
                cohort.dirichlet(baseline * config.concentration * config.taxa)
                for _ in range(subjects)
            ]
        )
        changed = own * np.exp2(effects)
        changed /= changed.sum(axis=1, keepdims=True)
        affected_condition = conditions - 1
        proportions = np.where(
            (condition == affected_condition)[:, None], changed[subject_of], own[subject_of]
        )
        if config.carry_over > 0:
            # What the period before left behind: a share of the same change, in the period
            # that followed the condition which caused it.
            after = np.zeros(config.samples, dtype=bool)
            later = np.zeros(config.samples, dtype=bool)
            for sample in range(config.samples):
                if period[sample] == 0:
                    continue
                before = sequences[subject_of[sample], period[sample] - 1]
                after[sample] = before == affected_condition
                if period[sample] > 1 and config.second_carry_over > 0:
                    earlier = sequences[subject_of[sample], period[sample] - 2]
                    later[sample] = earlier == affected_condition
            lingering = own[subject_of] * np.exp2(effects * config.carry_over)
            lingering /= lingering.sum(axis=1, keepdims=True)
            proportions = np.where(after[:, None], lingering, proportions)
            if config.second_carry_over > 0:
                fading = own[subject_of] * np.exp2(effects * config.second_carry_over)
                fading /= fading.sum(axis=1, keepdims=True)
                # A period that holds both is the nearer one's: a condition cannot be two
                # periods back and one period back at once, so these never overlap.
                proportions = np.where(later[:, None], fading, proportions)
    else:
        period = np.zeros(config.samples, dtype=int)
        # A subject's samples share one community and one condition, so repeated reads of a
        # subject are correlated: that is what a test with a subject column has to allow for.
        subject_of = np.arange(config.samples) // config.samples_per_subject
        subjects = int(subject_of[-1]) + 1
        if config.exposure:
            # The effect scales with each subject's exposure. Splitting at halfway still gives a
            # condition column.
            strength = cohort.uniform(0.0, 1.0, subjects)
            condition = (strength[subject_of] >= 0.5).astype(int)
            subject_means = baseline * np.exp2(effects * strength[:, None])
            subject_means /= subject_means.sum(axis=1, keepdims=True)
        else:
            strength = None
            condition = subject_of % 2
            subject_means = np.where((np.arange(subjects) % 2)[:, None] == 1, case_mean, baseline)
        # Each subject's own community, then sequencing: a multinomial draw of its reads.
        subject_proportions = np.stack(
            [cohort.dirichlet(row * config.concentration * config.taxa) for row in subject_means]
        )
        proportions = subject_proportions[subject_of]
    if not config.exposure:
        strength = None
    contaminants = (
        biology.choice(config.taxa, config.contaminant_taxa, replace=False)
        if config.contaminant_taxa
        else np.array([], dtype=int)
    )
    concentrations: NDArray[np.float64] | None = None
    if len(contaminants):
        # A kit contaminant is a small share of every sample's reads, whatever the community
        # is. In a blank, where there is no community, it is all of them.
        carried = np.zeros(config.taxa)
        carried[contaminants] = 1.0 / len(contaminants)
        if config.measure_concentration:
            # Fixed mass of kit DNA, so its share is kit / (kit + sample).
            concentrations = np.exp(
                cohort.uniform(
                    np.log(_MINIMUM_CONCENTRATION), np.log(_MAXIMUM_CONCENTRATION), config.samples
                )
            )
            share = (_KIT_MASS / (_KIT_MASS + concentrations))[:, None]
        else:
            share = np.full((config.samples, 1), 0.05)
        if config.contaminated_share < 1.0:
            landed = cohort.random(config.samples) < config.contaminated_share
            share = share * landed[:, None]
        proportions = (1.0 - share) * proportions + share * carried
        proportions /= proportions.sum(axis=1, keepdims=True)
    depths = cohort.integers(config.minimum_depth, config.maximum_depth + 1, config.samples)
    counts = np.stack(
        [cohort.multinomial(depth, row) for depth, row in zip(depths, proportions, strict=True)]
    )

    prefix = f"C{config.cohort_seed}"
    samples = pd.Index([f"{prefix}-M{index:04d}" for index in range(config.samples)],
                       name="sample_id")  # fmt: skip
    metadata = pd.DataFrame(
        {
            "subject_id": [f"{prefix}-P{index:04d}" for index in subject_of],
            "condition": _condition_names(condition, config),
            "read_depth": depths,
        },
        index=samples,
    )
    if config.crossover:
        metadata["period"] = period + 1
    if strength is not None:
        metadata["exposure"] = strength[subject_of].round(4)
    if concentrations is not None:
        metadata["dna_concentration"] = concentrations.round(4)
    if config.blank_samples and len(contaminants):
        # A blank is read shallowly, because there is little to read, and holds the kit alone.
        blank_mean = np.zeros(config.taxa)
        blank_mean[contaminants] = 1.0 / len(contaminants)
        blank_depths = cohort.integers(
            config.minimum_depth // 10, config.minimum_depth // 2 + 1, config.blank_samples
        )
        blank_counts = np.stack(
            [
                cohort.multinomial(depth, cohort.dirichlet(blank_mean * 100 + 1e-6))
                for depth in blank_depths
            ]
        )
        blank_index = pd.Index(
            [f"{prefix}-B{index:04d}" for index in range(config.blank_samples)], name="sample_id"
        )
        counts = np.vstack([counts, blank_counts])
        samples = samples.append(blank_index)
        blank_metadata = pd.DataFrame(
            {
                "subject_id": [f"{prefix}-BLANK{index:04d}" for index in range(len(blank_index))],
                "condition": "blank",
                "read_depth": blank_depths,
            },
            index=blank_index,
        )
        if "exposure" in metadata.columns:
            blank_metadata["exposure"] = 0.0
        if "dna_concentration" in metadata.columns:
            # A blank holds no sample DNA. What a fluorometer reads from one is the kit and the
            # noise of the instrument, which is the smallest number the generator uses.
            blank_metadata["dna_concentration"] = _MINIMUM_CONCENTRATION
        metadata = pd.concat([metadata, blank_metadata])
    manifest = DatasetManifest(
        dataset_id=config.dataset_id,
        name=f"Synthetic microbiome cohort {config.cohort_seed}",
        description=(
            "Computer-generated Dirichlet-multinomial counts. Not sequenced from any community. "
            f"Generator settings: {config.model_dump_json()}"
        ),
        source=Source(repository="synthetic", retrieved_at=datetime.now(UTC).date()),
        access=Access(classification="synthetic", license_or_terms="Generated by NEXUS BioAI"),
        biology=Biology(organism="synthetic", modality=Modality.MICROBIOME),
        study=Study(
            design="Simulated two-group comparison",
            # The blanks are samples of the file, whatever the analysis later does with them.
            sample_count=len(samples),
        ),
        measurement=Measurement(
            orientation=Orientation.SAMPLES_BY_FEATURES, value_scale=ValueScale.COUNTS
        ),
        metadata_columns=MetadataColumns(sample_id="sample_id", subject_id="subject_id"),
        files=[
            ManifestFile(name=TABLE_NAME, role=FileRole.TAXON_TABLE),
            ManifestFile(name=METADATA_NAME, role=FileRole.SAMPLE_METADATA),
        ],
    )
    return SyntheticMicrobiome(
        manifest=manifest,
        counts=pd.DataFrame(counts, index=samples, columns=taxa),
        metadata=metadata,
        true_effects={str(taxa[index]): float(effects[index]) for index in np.sort(affected)},
        contaminants=tuple(str(taxa[index]) for index in np.sort(contaminants)),
    )
