"""Fake RNA-seq counts with a known answer. Describes nobody real."""

import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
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

MATRIX_NAME = "expression_matrix.csv"
METADATA_NAME = "sample_metadata.csv"


class SyntheticConfig(BaseModel):
    """Same `biology_seed`, same genes and true effects."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    dataset_id: str = Field(
        default="synthetic-expression", description="Name the dataset is written under"
    )
    biology_seed: int = Field(
        default=1, ge=0, description="Seed for the genes and the true effects"
    )
    cohort_seed: int = Field(
        default=1, ge=0, description="Seed for the subjects drawn from that biology"
    )
    subjects: int = Field(default=120, ge=8, le=5000, description="People in the cohort")
    samples_per_subject: int = Field(
        default=1, ge=1, le=10, description="Measurements taken of each person"
    )
    features: int = Field(default=500, ge=10, le=50_000, description="Genes measured")
    informative_features: int = Field(
        default=15, ge=0, description="Genes that really do differ between the groups"
    )
    log2_fold_change: float = Field(
        default=0.6, ge=0, le=10, description="How far those genes differ, in log2 units"
    )
    batches: int = Field(default=2, ge=1, le=20, description="Batches the samples were run in")
    batch_confounding: float = Field(
        default=0,
        ge=0,
        le=1,
        description="Share of subjects whose batch is decided by their condition",
    )
    batch_effect_sd: float = Field(
        default=0.2, ge=0, le=5, description="Size of each batch's own shift, in log2 units"
    )
    dispersion: float = Field(
        default=0.4, gt=0, le=5, description="Spread of the counts beyond what Poisson gives"
    )
    survival_hazard: float = Field(
        default=0,
        ge=0,
        le=5,
        description=(
            "Add a time to an event. A hidden risk, one standard normal draw per subject, "
            "raises the log hazard by this much and also raises the first informative "
            "feature's expression, so that feature tracks the risk without being it. Zero "
            "leaves the columns out."
        ),
    )
    survival_switch_hazard: float = Field(
        default=0,
        ge=0,
        le=5,
        description=(
            "Add a covariate that switches on partway through the follow-up and multiplies "
            "the hazard from that moment. Each subject's samples are then measured at even "
            "intervals and carry an 'exposed' column and a 'measured_at' column, which is "
            "what a time-dependent covariate looks like in a real study. Needs several "
            "samples per subject."
        ),
    )
    survival_feature_amplitude: float = Field(
        default=1.0,
        gt=0,
        le=10,
        description=(
            "How many log2 units of the driver feature's expression one unit of the hidden "
            "risk buys. Small values are a feature that barely reflects the risk at all."
        ),
    )
    survival_follow_up: float = Field(
        default=60,
        gt=0,
        le=1000,
        description=(
            "When the study stops watching. Anyone whose event falls after it is recorded as "
            "event-free at that time, which is what administrative censoring is."
        ),
    )
    survival_condition_hazard: float = Field(
        default=0,
        ge=-5,
        le=5,
        description="Log hazard added for the case condition, on top of the feature's own",
    )


@dataclass(frozen=True)
class SyntheticDataset:
    manifest: DatasetManifest
    counts: pd.DataFrame
    metadata: pd.DataFrame
    # True log2 fold change of case over control, for the informative features only.
    true_effects: dict[str, float]
    # True log hazard per unit of each feature that drives the time to the event, where one does.
    true_hazards: dict[str, float] = field(default_factory=dict)

    def write(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self.counts.to_csv(directory / MATRIX_NAME, lineterminator="\n")
        self.metadata.to_csv(directory / METADATA_NAME, lineterminator="\n")
        (directory / "manifest.json").write_text(
            self.manifest.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )
        (directory / "known_truth.json").write_text(
            json.dumps(self.true_effects, indent=2) + "\n", encoding="utf-8"
        )


def generate(config: SyntheticConfig) -> SyntheticDataset:
    """Negative-binomial counts. Same config, same data."""
    if config.informative_features > config.features:
        raise ValueError("informative_features cannot exceed features")
    biology = np.random.default_rng([config.biology_seed, 0])
    cohort = np.random.default_rng([config.biology_seed, config.cohort_seed, 1])

    features = pd.Index([f"SYN{i:05d}" for i in range(config.features)], name="feature_id")
    baseline = biology.normal(7.0, 1.5, config.features)
    informative = biology.choice(config.features, config.informative_features, replace=False)
    effects = np.zeros(config.features)
    signs = biology.choice([-1.0, 1.0], config.informative_features)
    effects[informative] = signs * config.log2_fold_change

    # Batches are balanced between the conditions unless confounding is requested.
    subject_condition = np.arange(config.subjects) % 2
    subject_batch = (np.arange(config.subjects) // 2) % config.batches
    # A separate generator keeps cohorts without confounding unchanged.
    confounded = np.random.default_rng([config.biology_seed, config.cohort_seed, 2]).random(
        config.subjects
    )
    subject_batch = np.where(
        confounded < config.batch_confounding, subject_condition % config.batches, subject_batch
    )
    subject_effect = cohort.normal(0, 0.2, (config.subjects, config.features))
    batch_effect = cohort.normal(0, config.batch_effect_sd, (config.batches, config.features))

    subject = np.repeat(np.arange(config.subjects), config.samples_per_subject)
    condition, batch = subject_condition[subject], subject_batch[subject]
    log2_mean = (
        baseline + np.outer(condition, effects) + subject_effect[subject] + batch_effect[batch]
    )
    depth = cohort.lognormal(0, 0.25, len(subject))
    mean = np.exp2(log2_mean) * depth[:, None]
    shape = 1 / config.dispersion
    counts = cohort.negative_binomial(shape, shape / (shape + mean))

    prefix = f"C{config.cohort_seed}"
    samples = pd.Index([f"{prefix}-S{i:04d}" for i in range(len(subject))], name="sample_id")
    metadata = pd.DataFrame(
        {
            "subject_id": [f"{prefix}-P{i:04d}" for i in subject],
            "condition": np.where(condition == 1, "case", "control"),
            "batch": [f"B{i + 1}" for i in batch],
        },
        index=samples,
    )
    manifest = DatasetManifest(
        dataset_id=config.dataset_id,
        name=f"Synthetic expression cohort {config.cohort_seed}",
        description=(
            "Computer-generated negative-binomial counts. Not measured from any organism. "
            f"Generator settings: {config.model_dump_json()}"
        ),
        source=Source(repository="synthetic", retrieved_at=datetime.now(UTC).date()),
        access=Access(classification="synthetic", license_or_terms="Generated by NEXUS BioAI"),
        biology=Biology(organism="synthetic", modality=Modality.TRANSCRIPTOMICS),
        study=Study(design="Simulated two-group comparison", sample_count=len(subject)),
        measurement=Measurement(
            orientation=Orientation.SAMPLES_BY_FEATURES, value_scale=ValueScale.COUNTS
        ),
        metadata_columns=MetadataColumns(
            sample_id="sample_id", subject_id="subject_id", batch="batch"
        ),
        files=[
            ManifestFile(name=MATRIX_NAME, role=FileRole.EXPRESSION_MATRIX),
            ManifestFile(name=METADATA_NAME, role=FileRole.SAMPLE_METADATA),
        ],
    )
    hazards: dict[str, float] = {}
    if config.survival_hazard > 0:
        if not config.informative_features:
            raise ValueError("a planted hazard needs an informative feature to ride on")
        driver = int(np.sort(informative)[0])
        # A hidden risk sets the survival time, and one feature is a noisy copy of it.
        risk = np.random.default_rng([config.biology_seed, config.cohort_seed, 5]).normal(
            size=config.subjects
        )[subject]
        log2_mean[:, driver] += config.survival_feature_amplitude * risk
        mean = np.exp2(log2_mean) * depth[:, None]
        counts = cohort.negative_binomial(shape, shape / (shape + mean))
        # One outcome per person, however many samples they gave.
        by_subject = config.survival_hazard * risk[:: config.samples_per_subject]
        if config.survival_condition_hazard:
            by_subject = by_subject + config.survival_condition_hazard * subject_condition
        clock = np.random.default_rng([config.biology_seed, config.cohort_seed, 3])
        rate = np.exp(by_subject) * 3 / config.survival_follow_up
        switch_at = np.full(config.subjects, np.inf)
        if config.survival_switch_hazard > 0:
            # Half switch at some point in the first half of follow-up. The rest never do.
            switching = np.random.default_rng([config.biology_seed, config.cohort_seed, 6])
            switch_at = np.where(
                switching.random(config.subjects) < 0.5,
                switching.uniform(
                    config.survival_follow_up / 12, config.survival_follow_up / 2, config.subjects
                ),
                np.inf,
            )
        unit = clock.exponential(1.0, config.subjects)
        # Time under a hazard that multiplies once the switch happens: the exponential is
        # inverted piece by piece, so the planted ratio is exactly what it says it is.
        before = rate * np.where(np.isfinite(switch_at), switch_at, 0.0)
        after_rate = rate * np.exp(config.survival_switch_hazard)
        early = unit < np.where(np.isfinite(switch_at), before, np.inf)
        drawn = np.where(
            early,
            unit / rate,
            np.where(np.isfinite(switch_at), switch_at, 0.0)
            + (unit - np.where(np.isfinite(before), before, 0.0)) / after_rate,
        )
        # Two reasons a time stops: the person left, or the study did.
        dropout = np.random.default_rng([config.biology_seed, config.cohort_seed, 4]).exponential(
            config.survival_follow_up, config.subjects
        )
        last_seen = np.minimum(dropout, config.survival_follow_up)
        metadata["time_to_event"] = np.minimum(drawn, last_seen).round(3)[subject]
        metadata["event"] = (drawn <= last_seen).astype(int)[subject]
        if config.survival_switch_hazard > 0:
            spacing = config.survival_follow_up / (3 * config.samples_per_subject)
            within = np.tile(np.arange(config.samples_per_subject), config.subjects) * spacing
            metadata["measured_at"] = within.round(3)
            metadata["exposed"] = (within >= switch_at[subject]).astype(int)
        hazards = {
            str(features[driver]): float(config.survival_hazard / config.survival_feature_amplitude)
        }
        if config.survival_switch_hazard > 0:
            hazards["exposed"] = float(config.survival_switch_hazard)

    return SyntheticDataset(
        manifest=manifest,
        counts=pd.DataFrame(counts, index=samples, columns=features),
        metadata=metadata,
        true_effects={str(features[i]): float(effects[i]) for i in np.sort(informative)},
        true_hazards=hazards,
    )
