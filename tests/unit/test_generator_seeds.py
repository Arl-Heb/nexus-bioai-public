"""Every generator's seed has to change the data, or a cohort is not a cohort."""

import hashlib
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from nexus.datasets import (
    synthetic,
    synthetic_compounds,
    synthetic_images,
    synthetic_microbiome,
    synthetic_proteins,
    synthetic_structures,
)

# Name, config class, builder, the field being varied, and the files that hold the subject matter
# rather than the numbers simulated beside it. One row per seed field the generators have: the
# expression, microbiome and protein ones separate the biology from the cohort drawn against it, so
# each of those seeds is checked on its own.
#
# The subject matters, not the bytes: the compound generator's seed used to move the activity
# column and nothing else, so three "cohorts" were the same 36 molecules with different numbers
# written next to them (decision 278). Hashing everything a generator writes would have passed.
GENERATORS: list[tuple[str, Any, Callable[[Any], Any], str, tuple[str, ...]]] = [
    (
        "expression cohort",
        synthetic.SyntheticConfig,
        synthetic.generate,
        "cohort_seed",
        (synthetic.MATRIX_NAME,),
    ),
    (
        "expression biology",
        synthetic.SyntheticConfig,
        synthetic.generate,
        "biology_seed",
        (synthetic.MATRIX_NAME,),
    ),
    (
        "microbiome cohort",
        synthetic_microbiome.SyntheticMicrobiomeConfig,
        synthetic_microbiome.generate_microbiome,
        "cohort_seed",
        (synthetic_microbiome.TABLE_NAME,),
    ),
    (
        "microbiome biology",
        synthetic_microbiome.SyntheticMicrobiomeConfig,
        synthetic_microbiome.generate_microbiome,
        "biology_seed",
        (synthetic_microbiome.TABLE_NAME,),
    ),
    (
        "protein ancestor",
        synthetic_proteins.SyntheticProteinConfig,
        synthetic_proteins.generate_proteins,
        "seed",
        (synthetic_proteins.FASTA_NAME,),
    ),
    (
        "protein cohort",
        synthetic_proteins.SyntheticProteinConfig,
        synthetic_proteins.generate_proteins,
        "cohort_seed",
        (synthetic_proteins.FASTA_NAME,),
    ),
    (
        "compounds",
        synthetic_compounds.SyntheticCompoundConfig,
        synthetic_compounds.generate_compounds,
        "seed",
        ("smiles",),
    ),
    (
        "images",
        synthetic_images.SyntheticImageConfig,
        synthetic_images.generate_images,
        "seed",
        (".png",),
    ),
    (
        "structures",
        synthetic_structures.SyntheticStructureConfig,
        synthetic_structures.generate_structures,
        "seed",
        (".cif",),
    ),
]


def _digest(directory: Path, wanted: tuple[str, ...]) -> str:
    """Hash only the files holding the subject matter, named outright or by extension."""
    chosen = [
        path
        for path in sorted(path for path in directory.rglob("*") if path.is_file())
        if path.name in wanted or path.suffix in wanted
    ]
    assert chosen, f"none of {wanted} was written to {directory}"
    sha = hashlib.sha256()
    for path in chosen:
        sha.update(path.name.encode())
        sha.update(path.read_bytes())
    return sha.hexdigest()


@pytest.mark.parametrize(
    ("name", "config", "build", "field", "subject"),
    GENERATORS,
    ids=[row[0] for row in GENERATORS],
)
def test_a_different_seed_writes_different_data(
    name: str,
    config: Any,
    build: Callable[[Any], Any],
    field: str,
    subject: tuple[str, ...],
    tmp_path: Path,
) -> None:
    digests = set()
    for seed in (0, 1, 2):
        data = build(config(**{field: seed}))
        if subject == ("smiles",):
            digests.add("".join(data.table["smiles"]))
            continue
        directory = tmp_path / f"{field}-{seed}"
        data.write(directory)
        digests.add(_digest(directory, subject))
    assert len(digests) == 3, f"{name}: {field} does not change the data itself"
