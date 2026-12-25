"""Made-up compound series from a few cores. Valid structures, not real drugs."""

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator

from nexus.chem import canonical_smiles, log_p, parse
from nexus.datasets.manifest import (
    Access,
    Biology,
    DatasetManifest,
    FileRole,
    ManifestFile,
    Modality,
    Source,
    Study,
)

TABLE_NAME = "compounds.csv"
# Each core carries one or two substituents, written where the placeholders are.
CORES = [
    "{0}c1ccc({1})cc1",
    "{0}c1ccc({1})nc1",
    "{0}c1ccc2ccccc2c1{1}",
    "{0}C1CCN(C{1})CC1",
    "{0}n1cc({1})c(=O)[nH]c1=O",
    "{0}c1ccc(cc1)S(=O)(=O){1}",
]
SUBSTITUENTS = ["C", "CC", "CCC", "OC", "OCC", "N", "NC", "C(=O)O", "C(=O)N", "F", "Cl", "C#N"]


class SyntheticCompoundConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    dataset_id: str = Field(
        default="synthetic-compounds", description="Name the dataset is written under"
    )
    seed: int = Field(
        default=1,
        ge=0,
        description=(
            "Seed for the series; same seed, same compounds. It moves the walk through the "
            "substituent pairs as well as the simulated activity, so two seeds are two sets of "
            "structures and not the same molecules with different numbers beside them"
        ),
    )
    series: int = Field(default=4, ge=1, le=len(CORES), description="Scaffolds to build around")
    first_series: int = Field(
        default=0,
        ge=0,
        lt=len(CORES),
        description=(
            "Index of the first core to use, so that a second set can be built from cores the "
            "first one did not use, which is what validating on independent chemistry needs"
        ),
    )
    members: int = Field(default=6, ge=1, le=30, description="Compounds per scaffold")
    activity_noise: float = Field(
        default=0.3, ge=0, le=5, description="Standard deviation of the simulated activity"
    )

    @model_validator(mode="after")
    def _within_the_cores(self) -> "SyntheticCompoundConfig":
        if self.first_series + self.series > len(CORES):
            raise ValueError(
                f"first_series {self.first_series} plus series {self.series} is past the "
                f"{len(CORES)} cores this generator has"
            )
        return self


@dataclass(frozen=True)
class SyntheticCompounds:
    manifest: DatasetManifest
    table: pd.DataFrame
    # The series each compound belongs to, which similarity and scaffolds should recover.
    series: dict[str, int]

    def write(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self.table.to_csv(directory / TABLE_NAME, index=False, lineterminator="\n")
        (directory / "manifest.json").write_text(
            self.manifest.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )
        (directory / "known_truth.json").write_text(
            json.dumps(self.series, indent=2) + "\n", encoding="utf-8"
        )


def generate_compounds(config: SyntheticCompoundConfig) -> SyntheticCompounds:
    """Same config, same data."""
    generator = np.random.default_rng(config.seed)
    # Unordered pairs, so that two substituents swapped on a symmetric core cannot appear
    # twice as the same molecule.
    pairs = list(combinations(range(len(SUBSTITUENTS)), 2))
    # Where the walk starts. Seed 0 starts at the beginning, so it is the generator as it was.
    start = config.seed % len(pairs)
    rows, truth = [], {}
    for series in range(config.first_series, config.first_series + config.series):
        core = CORES[series]
        for member in range(config.members):
            left, right = pairs[(start + series * config.members + member) % len(pairs)]
            first, second = SUBSTITUENTS[left], SUBSTITUENTS[right]
            smiles = core.format(first, second)
            molecule = parse(smiles)
            if molecule is None:
                raise ValueError(f"The generator produced an unparsable structure: {smiles}")
            name = f"SYNC{series:02d}{member:03d}"
            truth[name] = series
            # A fictitious potency that follows lipophilicity, as a column to carry along.
            activity = 5.0 + 0.4 * log_p(molecule) + generator.normal(0, config.activity_noise)
            rows.append(
                {
                    "compound_id": name,
                    "smiles": canonical_smiles(molecule),
                    "series": f"S{series}",
                    "activity": round(float(activity), 3),
                }
            )
    manifest = DatasetManifest(
        dataset_id=config.dataset_id,
        name="Synthetic compound series",
        description=(
            "Computer-generated structures that are not known compounds and were never "
            f"measured; the activity column is simulated. Generator settings: "
            f"{config.model_dump_json()}"
        ),
        source=Source(repository="synthetic", retrieved_at=datetime.now(UTC).date()),
        access=Access(classification="synthetic", license_or_terms="Generated by NEXUS BioAI"),
        biology=Biology(organism="synthetic", modality=Modality.COMPOUND),
        study=Study(design="Simulated compound series", sample_count=len(rows)),
        files=[ManifestFile(name=TABLE_NAME, role=FileRole.COMPOUND_TABLE)],
    )
    table = pd.DataFrame(rows)
    if table["smiles"].nunique() != len(table):
        raise ValueError("The generator produced the same structure twice")
    return SyntheticCompounds(manifest, table, truth)
