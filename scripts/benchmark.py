"""Measure how long each engine takes and how much memory it needs.

Run it with ``uv run python scripts/benchmark.py``. It writes synthetic data at a few sizes,
runs each engine on it in this process, and prints a table. Nothing here is a test: the numbers
depend on the machine, and they are recorded in ``docs/PERFORMANCE_REVIEW.md`` with the machine
they came from.
"""

import argparse
import json
import resource
import subprocess  # nosec B404 - only this script, with its own case names
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from nexus.datasets.manifest import DatasetManifest
from nexus.datasets.synthetic import MATRIX_NAME, METADATA_NAME, SyntheticConfig, generate
from nexus.datasets.synthetic_compounds import TABLE_NAME as COMPOUND_TABLE
from nexus.datasets.synthetic_compounds import SyntheticCompoundConfig, generate_compounds
from nexus.datasets.synthetic_images import METADATA_NAME as IMAGE_METADATA
from nexus.datasets.synthetic_images import SyntheticImageConfig, generate_images
from nexus.datasets.synthetic_microbiome import METADATA_NAME as TAXON_METADATA
from nexus.datasets.synthetic_microbiome import TABLE_NAME as TAXON_TABLE
from nexus.datasets.synthetic_microbiome import SyntheticMicrobiomeConfig, generate_microbiome
from nexus.datasets.synthetic_proteins import FASTA_NAME, SyntheticProteinConfig, generate_proteins
from nexus.datasets.synthetic_structures import SyntheticStructureConfig, generate_structures
from nexus.engines.base import EngineInputs
from nexus.engines.biomarkers.schemas import BiomarkerConfig
from nexus.engines.biomarkers.training import BiomarkerDiscoveryEngine
from nexus.engines.compounds.engine import CompoundEngine
from nexus.engines.compounds.schemas import CompoundConfig
from nexus.engines.imaging.engine import ImagingEngine
from nexus.engines.imaging.schemas import ImagingConfig
from nexus.engines.literature.engine import LiteratureEngine
from nexus.engines.literature.schemas import LiteratureConfig
from nexus.engines.microbiome.engine import MicrobiomeEngine
from nexus.engines.microbiome.schemas import MicrobiomeConfig
from nexus.engines.proteins.engine import ProteinSequenceEngine
from nexus.engines.proteins.schemas import ProteinConfig
from nexus.engines.structures.engine import ProteinStructureEngine
from nexus.engines.structures.schemas import StructureConfig


@dataclass
class Measurement:
    engine: str
    size: str
    seconds: float
    peak_megabytes: float
    note: str


def _peak_megabytes() -> float:
    """Never goes down, so each case runs in its own process."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


@contextmanager
def _timed(engine: str, size: str, results: list[Measurement]) -> Iterator[list[str]]:
    note: list[str] = []
    before_memory = _peak_megabytes()
    start = time.perf_counter()
    yield note
    results.append(
        Measurement(
            engine=engine,
            size=size,
            seconds=time.perf_counter() - start,
            peak_megabytes=max(_peak_megabytes() - before_memory, 0.0),
            note="; ".join(note),
        )
    )


def _write(directory: Path, data: object, names: list[str]) -> dict[str, Path]:
    data.write(directory)  # type: ignore[attr-defined]
    return {name: directory / name for name in names}


def biomarkers(results: list[Measurement], directory: Path, subjects: int, features: int) -> None:
    data = generate(SyntheticConfig(subjects=subjects, features=features))
    files = _write(directory, data, [MATRIX_NAME, METADATA_NAME])
    with _timed(
        "biomarker_discovery", f"{subjects} subjects x {features} features", results
    ) as note:
        output = BiomarkerDiscoveryEngine().run(
            BiomarkerConfig(
                label_column="condition", positive_class="case", negative_class="control"
            ),
            EngineInputs(manifest=data.manifest, files=files),
        )
        note.append(f"{len(output.models)} models trained")


def proteins(results: list[Measurement], directory: Path, families: int, members: int) -> None:
    data = generate_proteins(SyntheticProteinConfig(families=families, members=members))
    files = _write(directory, data, [FASTA_NAME])
    count = families * members
    with _timed("protein_sequence_analysis", f"{count} sequences", results) as note:
        ProteinSequenceEngine().run(
            ProteinConfig(max_alignment_cells=10**9),
            EngineInputs(manifest=data.manifest, files=files),
        )
        note.append(f"{count * (count - 1) // 2} pairs aligned")


def structures(results: list[Measurement], directory: Path, families: int, members: int) -> None:
    data = generate_structures(SyntheticStructureConfig(families=families, members=members))
    files = _write(directory, data, list(data.documents))
    with _timed("protein_structure_comparison", f"{families * members} structures", results):
        ProteinStructureEngine().run(
            StructureConfig(max_pairs=200_000), EngineInputs(manifest=data.manifest, files=files)
        )


def microbiome(results: list[Measurement], directory: Path, samples: int, taxa: int) -> None:
    data = generate_microbiome(SyntheticMicrobiomeConfig(samples=samples, taxa=taxa))
    files = _write(directory, data, [TAXON_TABLE, TAXON_METADATA])
    with _timed("microbiome_profile", f"{samples} samples x {taxa} taxa", results):
        MicrobiomeEngine().run(
            MicrobiomeConfig(
                group_column="condition",
                first_group="case",
                second_group="control",
                permutations=999,
            ),
            EngineInputs(manifest=data.manifest, files=files),
        )


def compounds(results: list[Measurement], directory: Path, series: int, members: int) -> None:
    data = generate_compounds(SyntheticCompoundConfig(series=series, members=members))
    files = _write(directory, data, [COMPOUND_TABLE])
    with _timed("compound_profile", f"{series * members} compounds", results):
        CompoundEngine().run(CompoundConfig(), EngineInputs(manifest=data.manifest, files=files))


def imaging(results: list[Measurement], directory: Path, images: int, size: int) -> None:
    data = generate_images(SyntheticImageConfig(images=images, size=size, objects=40))
    files = _write(directory, data, [*data.planes, IMAGE_METADATA])
    with _timed("image_morphometry", f"{images} images of {size}x{size}", results) as note:
        output = ImagingEngine().run(
            ImagingConfig(group_column="condition", first_group="case", second_group="control"),
            EngineInputs(manifest=data.manifest, files=files),
        )
        note.append(f"{output.result.object_count} objects")  # type: ignore[attr-defined]


def literature(results: list[Measurement], directory: Path, records: int) -> None:
    """Placeholder records. This times the counting, not the fetching."""
    rows = [
        {
            "record_id": f"B{index:06d}",
            "title": f"Placeholder title {index} about markers and imaging",
            "source": "benchmark",
            "year": 2000 + index % 25,
            "journal": f"Journal {index % 50}",
            "authors": f"Author{index % 500} A; Author{(index + 1) % 500} B",
            "doi": f"10.0000/benchmark.{index}",
            "abstract": (
                "A placeholder abstract written for timing only. It mentions a marker, an "
                f"imaging method and a cohort of {index % 100} subjects."
            ),
            "keywords": "",
            "url": "",
        }
        for index in range(records)
    ]
    path = directory / "records.csv"
    pd.DataFrame(rows).to_csv(path, index=False, lineterminator="\n")
    manifest = DatasetManifest.model_validate(
        {
            "dataset_id": "benchmark-records",
            "name": "Benchmark records",
            "source": {"repository": "benchmark", "retrieved_at": "2026-12-22"},
            "access": {"classification": "synthetic", "license_or_terms": "Benchmark only"},
            "biology": {"organism": "not applicable", "modality": "literature"},
            "study": {"design": "Benchmark", "sample_count": records},
            "files": [{"name": "records.csv", "role": "record_table"}],
        }
    )
    with _timed("literature_profile", f"{records} records", results):
        LiteratureEngine().run(
            LiteratureConfig(), EngineInputs(manifest=manifest, files={"records.csv": path})
        )


CASES: dict[str, Callable[[list[Measurement], Path], None]] = {
    "biomarkers-small": lambda results, directory: biomarkers(results, directory, 120, 500),
    "biomarkers-medium": lambda results, directory: biomarkers(results, directory, 200, 5_000),
    "biomarkers-large": lambda results, directory: biomarkers(results, directory, 400, 20_000),
    "proteins-small": lambda results, directory: proteins(results, directory, 5, 4),
    "proteins-large": lambda results, directory: proteins(results, directory, 25, 4),
    "structures": lambda results, directory: structures(results, directory, 5, 4),
    "microbiome-small": lambda results, directory: microbiome(results, directory, 80, 150),
    "microbiome-large": lambda results, directory: microbiome(results, directory, 300, 2_000),
    "compounds-small": lambda results, directory: compounds(results, directory, 4, 6),
    "compounds-large": lambda results, directory: compounds(results, directory, 6, 30),
    "imaging-small": lambda results, directory: imaging(results, directory, 8, 256),
    "imaging-large": lambda results, directory: imaging(results, directory, 20, 1024),
    "literature-small": lambda results, directory: literature(results, directory, 500),
    "literature-large": lambda results, directory: literature(results, directory, 20_000),
}


def _run_one(name: str) -> list[Measurement]:
    """Runs in the child process."""
    results: list[Measurement] = []
    with TemporaryDirectory() as directory:
        CASES[name](results, Path(directory))
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "cases", nargs="*", choices=[*CASES], help="which cases to run; all of them by default"
    )
    parser.add_argument("--json", action="store_true", help="print the measurements as JSON")
    parser.add_argument("--one", help=argparse.SUPPRESS)
    arguments = parser.parse_args()
    if arguments.one:
        print(json.dumps([vars(item) for item in _run_one(arguments.one)]))
        return
    results: list[Measurement] = []
    for name in arguments.cases or sorted(CASES):
        print(f"running {name}...", file=sys.stderr, flush=True)
        # Peak memory is a high-water mark for a whole process, so each case gets its own.
        finished = subprocess.run(  # noqa: S603  # nosec B603 - this script and a known case
            [sys.executable, __file__, "--one", name],
            capture_output=True,
            text=True,
            check=True,
        )
        results.extend(Measurement(**item) for item in json.loads(finished.stdout))
    if arguments.json:
        print(json.dumps([vars(item) for item in results], indent=2))
        return
    print(f"{'engine':<30} {'size':<32} {'seconds':>8} {'peak MiB':>9}  note")
    for item in results:
        print(
            f"{item.engine:<30} {item.size:<32} {item.seconds:>8.2f} "
            f"{item.peak_megabytes:>9.1f}  {item.note}"
        )


if __name__ == "__main__":
    main()
