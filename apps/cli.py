"""The ``nexus`` command."""

import argparse
import json
import shutil
import sys
from contextlib import ExitStack
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import pandas as pd
from pydantic import ValidationError
from sqlalchemy.exc import OperationalError

from nexus.accounts.models import ROLES
from nexus.accounts.service import create_key, list_keys, revoke_key
from nexus.connectors.chembl import ACTIVITY_TYPES, ChemblQuery
from nexus.connectors.chembl import fetch as fetch_activities
from nexus.connectors.geo import GeoQuery
from nexus.connectors.geo import fetch as fetch_series
from nexus.connectors.mgnify import MgnifyQuery
from nexus.connectors.mgnify import fetch as fetch_study
from nexus.connectors.pdb import PdbQuery
from nexus.connectors.pdb import fetch as fetch_structures
from nexus.connectors.pubmed import PubMedQuery, fetch
from nexus.core.compute import inspect_compute
from nexus.core.config import Settings, get_settings
from nexus.core.database import create_database_engine, create_session_factory
from nexus.core.errors import InvalidInputError, NexusError
from nexus.core.integrity import audit_results, audit_storage
from nexus.core.logging import configure_logging
from nexus.core.storage import LocalObjectStore
from nexus.core.text import agree
from nexus.datasets.images import load_images
from nexus.datasets.manifest import DatasetManifest, ValueScale
from nexus.datasets.references import import_references, summarise
from nexus.datasets.service import register_dataset
from nexus.datasets.synthetic import MATRIX_NAME, METADATA_NAME, SyntheticConfig, generate
from nexus.datasets.synthetic_compounds import (
    TABLE_NAME as COMPOUND_NAME,
)
from nexus.datasets.synthetic_compounds import (
    SyntheticCompoundConfig,
    generate_compounds,
)
from nexus.datasets.synthetic_images import (
    METADATA_NAME as IMAGE_METADATA_NAME,
)
from nexus.datasets.synthetic_images import (
    SyntheticImageConfig,
    generate_images,
)
from nexus.datasets.synthetic_microbiome import (
    TABLE_NAME,
    SyntheticMicrobiomeConfig,
    generate_microbiome,
)
from nexus.datasets.synthetic_proteins import (
    FASTA_NAME,
    SyntheticProteinConfig,
    generate_proteins,
)
from nexus.datasets.synthetic_structures import SyntheticStructureConfig, generate_structures
from nexus.engines.imaging.calibration import measure_bleed
from nexus.engines.imaging.tiling import (
    measure_in_tiles,
    memory_mapped_reader,
    page_reader,
)
from nexus.entities.service import index_everything
from nexus.experiments.models import AnalysisRun
from nexus.experiments.service import get_run, submit_run
from nexus.experiments.studies import gather_study, study_archive
from nexus.experiments.worker import Worker
from nexus.figures import figures_for, renderer_available
from nexus.figures.export import to_svg
from nexus.projects.service import create_project


def _doctor(settings: Settings, _: argparse.Namespace) -> None:
    print(inspect_compute(settings.enable_gpu).model_dump_json(indent=2))


def _check_storage(settings: Settings, arguments: argparse.Namespace) -> None:
    engine = create_database_engine(settings)
    store = LocalObjectStore(settings.object_storage_path)
    try:
        with create_session_factory(engine)() as session:
            audit = audit_storage(session, store, read_checksums=not arguments.quick)
            results = audit_results(session)
    finally:
        engine.dispose()
    how = "present and intact" if audit.checksums_read else "present"
    print(f"{audit.objects} stored objects named by {audit.records} records, checked {how}")
    for item in audit.broken:
        named = "" if item.named_by == 1 else f", named by {item.named_by} records"
        print(f"  {item.problem}: {item.kind} {item.name} of {item.owner}{named}")
        print(f"    key {item.key}")
    print(
        f"{results.results} stored results read back through the schema their engine declares, "
        f"{len(results.unreadable)} no longer {agree(len(results.unreadable), 'fits', 'fit')}"
    )
    for unreadable in results.unreadable:
        print(f"  {unreadable.kind} run {unreadable.run} of {unreadable.written}")
        print(f"    {unreadable.problem}")
    if results.unreadable:
        print(
            "  A result stored before a field existed cannot be read by today's code. The report "
            "written at the time is stored beside it, and its provenance names the code version."
        )
    for kind in results.unknown_kinds:
        print(f"  no engine answers for the stored kind {kind!r}")
    if audit.sound:
        print("Nothing is missing.")
        return
    raise NexusError(
        f"{audit.missing} missing and {audit.corrupt} with the wrong content. A run keeps its "
        "result and its figures when its report is gone, so this is the only place it shows."
    )


def _worker(settings: Settings, arguments: argparse.Namespace) -> None:
    from apps.worker.main import run_worker

    run_worker(settings, until_idle=arguments.until_idle)


def _synth(_: Settings, arguments: argparse.Namespace) -> None:
    expression = generate(
        SyntheticConfig(
            dataset_id=arguments.dataset_id,
            cohort_seed=arguments.cohort_seed,
            subjects=arguments.subjects,
            features=arguments.features,
        )
    )
    expression.write(arguments.output)
    samples, features = expression.counts.shape
    print(f"Wrote {samples} samples x {features} features to {arguments.output}")


def _synth_proteins(_: Settings, arguments: argparse.Namespace) -> None:
    config = SyntheticProteinConfig(
        dataset_id=arguments.dataset_id,
        families=arguments.families,
        members=arguments.members,
        length_spread=arguments.length_spread,
    )
    proteins = generate_proteins(config)
    proteins.write(arguments.output)
    print(f"Wrote {len(proteins.families)} protein sequences to {arguments.output}")


def _synth_microbiome(_: Settings, arguments: argparse.Namespace) -> None:
    config = SyntheticMicrobiomeConfig(
        dataset_id=arguments.dataset_id, samples=arguments.samples, taxa=arguments.taxa
    )
    community = generate_microbiome(config)
    community.write(arguments.output)
    print(f"Wrote {community.counts.shape[0]} samples x {community.counts.shape[1]} taxa "
          f"to {arguments.output}")  # fmt: skip


def _synth_compounds(_: Settings, arguments: argparse.Namespace) -> None:
    config = SyntheticCompoundConfig(
        dataset_id=arguments.dataset_id, series=arguments.series, members=arguments.members
    )
    compounds = generate_compounds(config)
    compounds.write(arguments.output)
    print(f"Wrote {len(compounds.table)} compounds to {arguments.output}")


def _key(settings: Settings, arguments: argparse.Namespace) -> None:
    engine = create_database_engine(settings)
    try:
        with create_session_factory(engine)() as session:
            if arguments.action == "create":
                key, token = create_key(
                    session,
                    arguments.name,
                    arguments.role,
                    expires_in_days=arguments.expires_in_days,
                )
                print(f"{key.name} ({key.role}), id {key.id}")
                print(f"token: {token}")
                print("Store it now: it is not kept and cannot be shown again.")
            elif arguments.action == "list":
                for key in list_keys(session):
                    state = "revoked" if key.revoked_at else "active"
                    print(f"{key.id}  {key.role:<7} {state:<8} {key.name}")
            else:
                key = revoke_key(session, UUID(arguments.key_id))
                print(f"revoked {key.name} at {key.revoked_at:%Y-%m-%d %H:%M:%S %Z}")
    finally:
        engine.dispose()


def _fetch_pubmed(_: Settings, arguments: argparse.Namespace) -> None:
    query = PubMedQuery(
        dataset_id=arguments.dataset_id, term=arguments.term, max_records=arguments.max_records
    )
    fetched = fetch(query)
    fetched.write(arguments.output)
    print(f"Wrote {len(fetched.table)} of {fetched.total_found} matching records "
          f"to {arguments.output}")  # fmt: skip
    if fetched.skipped:
        print(f"Left out {fetched.skipped} that PubMed listed but did not return in a usable form")
    for notice in fetched.notices:
        print(f"PubMed said of the query: {notice}")


def _import_references(_: Settings, arguments: argparse.Namespace) -> None:
    imported = import_references(arguments.file, arguments.dataset_id, arguments.name)
    imported.write(arguments.output)
    print(f"Wrote {len(imported.table)} records to {arguments.output}")
    if imported.skipped:
        print(f"Left out {len(imported.skipped)} entries:")
        for line in summarise(imported.skipped):
            print(f"  {line}")
        if len(imported.skipped) > 5:
            print(f"  and {len(imported.skipped) - 5} more")


def _fetch_chembl(_: Settings, arguments: argparse.Namespace) -> None:
    query = ChemblQuery(
        dataset_id=arguments.dataset_id,
        target_chembl_id=arguments.target,
        standard_type=arguments.standard_type,
        assay_type=None if arguments.assay_type == "any" else arguments.assay_type,
        max_records=arguments.max_records,
    )
    fetched = fetch_activities(query)
    fetched.write(arguments.output)
    print(f"Wrote {len(fetched.table)} compounds from {fetched.measurements} of "
          f"{fetched.total_found} measurements to {arguments.output}")  # fmt: skip
    for notice in fetched.notices:
        print(notice[0].upper() + notice[1:])
    print(f"Licence: {fetched.manifest.access.license_or_terms}")


def _fetch_geo(_: Settings, arguments: argparse.Namespace) -> None:
    query = GeoQuery(
        dataset_id=arguments.dataset_id,
        series_id=arguments.series,
        value_scale=arguments.value_scale,
        platform=arguments.platform,
        subject_column=arguments.subject_column,
        gene_symbols=arguments.gene_symbols,
    )
    fetched = fetch_series(query)
    fetched.write(arguments.output)
    features = len(fetched.matrix.splitlines()) - 1
    print(f"Wrote {len(fetched.samples)} samples by {features} features to {arguments.output}")
    print(f"Sample columns: {', '.join(fetched.sample_columns)}")
    if fetched.annotation is not None:
        named = sum(1 for _, symbol, _ in fetched.annotation if symbol)
        identified = sum(1 for *_, entrez in fetched.annotation if entrez)
        total = len(fetched.annotation)
        print(f"Gene symbols: {named} of {total} features are annotated")
        print(f"Entrez gene ids: {identified} of {total} features carry one")
    print(f"Licence: {fetched.manifest.access.license_or_terms}")
    print("Read this study's own terms before redistributing it: see the dataset description.")


def _fetch_mgnify(_: Settings, arguments: argparse.Namespace) -> None:
    fetched = fetch_study(MgnifyQuery(dataset_id=arguments.dataset_id, study_id=arguments.study))
    fetched.write(arguments.output)
    taxa, runs = fetched.table.shape
    print(f"Wrote {runs} runs by {taxa} taxa to {arguments.output}")
    print(f"Left out {sum(fetched.other_reads.values())} reads that were not bacterial or archaeal")
    print(f"Sample columns: {', '.join(fetched.sample_columns)}")
    print(f"Licence: {fetched.manifest.access.license_or_terms}")


def _measure_bleed(_: Settings, arguments: argparse.Namespace) -> None:
    directory = Path(arguments.directory)
    manifest = DatasetManifest.model_validate_json(
        (directory / "manifest.json").read_text(encoding="utf-8")
    )
    files = {file.name: directory / file.name for file in manifest.files}
    notices: list[str] = []
    images = load_images(manifest, files, notices)
    column = arguments.stain_column
    stained_of: dict[str, int] = {}
    for image in images:
        stated = str(image.metadata.get(column, "")).strip()
        if not stated:
            continue
        try:
            stained_of[image.name] = int(stated)
        except ValueError:
            raise InvalidInputError(
                f"{image.name}: {column} is {stated!r}, which is not a channel number"
            ) from None
    measurement = measure_bleed(
        images,
        stained_of,
        channel_names=manifest.imaging.channel_names if manifest.imaging else (),
    )
    for notice in notices:
        print(f"  note: {notice}")
    print(measurement.describe())
    print()
    for reading in measurement.readings:
        print(
            f"  {reading.image}: stain in channel {reading.stained_channel}, "
            f"{reading.object_pixels} pixels of objects, {reading.contrast:.1f} times the "
            "background"
        )
    for note in measurement.notes:
        print(f"  note: {note}")
    print()
    print("bleed_matrix for the run's configuration:")
    print(json.dumps(measurement.as_configuration()))


def _measure_large_image(_: Settings, arguments: argparse.Namespace) -> None:
    """Tile by tile."""
    path = Path(arguments.image)
    with ExitStack() as open_file:
        try:
            read, shape, read_channels = memory_mapped_reader(
                path, scale=float(arguments.full_scale), segment_on=arguments.segment_on
            )
            how = "memory-mapped"
        except ValueError:
            # Tiled, compressed or pyramidal: decode only the tiles each rectangle covers.
            read, shape, read_channels = open_file.enter_context(
                page_reader(
                    path, scale=float(arguments.full_scale), segment_on=arguments.segment_on
                )
            )
            how = "read through the file's own tiles"
        measurement = measure_in_tiles(
            read,
            shape,
            read_channels=read_channels,
            tile=arguments.tile,
            margin=arguments.margin,
            smoothing=arguments.smoothing,
            minimum_pixels=arguments.minimum_pixels,
            split_touching=not arguments.keep_touching_together,
            flatten_radius=arguments.flatten_radius,
            limit=arguments.limit,
        )
    quality = measurement.quality
    rows, columns = measurement.shape
    print(
        f"{path.name}: {rows} x {columns} pixels, {how}, measured in {measurement.tiles} "
        f"tiles of {arguments.tile} with a {measurement.margin} pixel margin"
    )
    print(
        f"  threshold {measurement.threshold:.6f} (Otsu, over every pixel of the image), "
        f"mean intensity {quality.mean_intensity:.4f}, focus {quality.focus:.3e}, "
        + (
            f"signal to noise {quality.signal_to_noise:.2f}, "
            if quality.signal_to_noise is not None
            else "signal to noise not measurable here, "
        )
        + f"saturated {quality.saturated_fraction * 100:.3f}%"
    )
    print(f"  {measurement.objects_found} objects found")
    if measurement.objects_measured_after_growing:
        print(
            f"  note: {measurement.objects_measured_after_growing} objects were wider than the "
            "margin and were read again in a window grown around each of them, under the same "
            "threshold. Where objects touch, a wider window can divide a crowd somewhere else, "
            "so a wide --margin is still the better way to measure them."
        )
    if measurement.objects_wider_than_the_margin:
        print(
            f"  note: {measurement.objects_wider_than_the_margin} objects are still cut off "
            "after that, either too big to read in one window or divided differently in it, so "
            "they were left out. Run again with a wider --margin to measure them."
        )
    if measurement.objects_found > len(measurement.objects):
        print(f"  note: the table holds the largest {len(measurement.objects)} of them (--limit)")
    if arguments.output:
        frame = pd.DataFrame(
            [
                {
                    "label": item.label,
                    "area": item.area,
                    "equivalent_diameter": item.equivalent_diameter,
                    "perimeter": item.perimeter,
                    "eccentricity": item.eccentricity,
                    "solidity": item.solidity,
                    "mean_intensity": item.mean_intensity,
                    "centroid_row": item.centroid_row,
                    "centroid_column": item.centroid_column,
                    **{
                        f"mean_other_channel_{index}": value
                        for index, value in enumerate(item.channel_means)
                    },
                }
                for item in measurement.objects
            ]
        )
        frame.to_csv(arguments.output, index=False)
        print(f"  wrote {len(frame)} objects to {arguments.output}")


def _index_entities(settings: Settings, arguments: argparse.Namespace) -> None:
    """For runs that finished before the index existed."""
    engine = create_database_engine(settings)
    try:
        with create_session_factory(engine)() as session:
            runs, entities = index_everything(
                session, project_id=UUID(arguments.project_id) if arguments.project_id else None
            )
    finally:
        engine.dispose()
    print(f"Indexed {entities} named things from {runs} finished runs")


def _study(settings: Settings, arguments: argparse.Namespace) -> None:
    """Several finished runs written up as one document, from the terminal."""
    engine = create_database_engine(settings)
    store = LocalObjectStore(settings.object_storage_path)
    run_ids = [UUID(item) for item in arguments.run_id]
    with create_session_factory(engine)() as session:
        document, packed, figures = gather_study(
            session,
            run_ids,
            read_report=lambda run: (
                store.verified_path(run.report_key).read_bytes().decode()
                if run.report_key
                else None
            ),
            title=arguments.title,
        )
    # Let go of the connection, or the interpreter closes it on the way out and complains.
    engine.dispose()
    output = Path(arguments.output)
    if output.suffix == ".zip":
        output.write_bytes(
            study_archive(document, packed, figures, pictures=not arguments.no_pictures)
        )
        print(f"Wrote {output} with {len(figures)} figures from {len(run_ids)} runs")
        return
    output.write_text(document, encoding="utf-8")
    print(f"Wrote {output} from {len(run_ids)} runs")


def _fetch_pdb(_: Settings, arguments: argparse.Namespace) -> None:
    query = PdbQuery(
        dataset_id=arguments.dataset_id,
        entry_ids=tuple(arguments.entries),
        name=arguments.name,
    )
    fetched = fetch_structures(query)
    fetched.write(arguments.output)
    print(f"Wrote {len(fetched.documents)} entries to {arguments.output}")
    for entry in fetched.entries:
        detail = ", ".join(
            part
            for part in (
                entry["method"].lower(),
                entry["organism"],
                entry["resolution"] and f"{entry['resolution']} angstrom",
            )
            if part
        )
        title = entry["title"] or "no title"
        print(f"  {entry['entry_id']}: {title}" + (f" [{detail}]" if detail else ""))
    print(f"Licence: {fetched.manifest.access.license_or_terms}")


def _synth_images(_: Settings, arguments: argparse.Namespace) -> None:
    config = SyntheticImageConfig(
        dataset_id=arguments.dataset_id,
        images=arguments.images,
        size=arguments.size,
        objects=arguments.objects,
    )
    images = generate_images(config)
    images.write(arguments.output)
    print(f"Wrote {len(images.planes)} images to {arguments.output}")


def _synth_structures(_: Settings, arguments: argparse.Namespace) -> None:
    config = SyntheticStructureConfig(
        dataset_id=arguments.dataset_id,
        families=arguments.families,
        members=arguments.members,
        permuted_members=arguments.permuted_members,
        vary_shapes=arguments.vary_shapes,
    )
    structures = generate_structures(config)
    structures.write(arguments.output)
    print(f"Wrote {len(structures.documents)} structures to {arguments.output}")
    if structures.permutation_cuts:
        print(
            f"{len(structures.permutation_cuts)} of them are circular permutations of their "
            "family's fold; known_permutations.json says where each chain was joined"
        )


def _write_figures(kind: str, result: dict[str, Any], directory: Path, name: str) -> int:
    """SVG if the drawing library is there. Skipped otherwise."""
    figures = figures_for(kind, result)
    if not figures or not renderer_available():
        return 0
    directory.mkdir(parents=True, exist_ok=True)
    for figure in figures:
        (directory / f"{name}-{figure.key}.svg").write_bytes(to_svg(figure.spec))
    return len(figures)


def _demo(settings: Settings, arguments: argparse.Namespace) -> None:
    engine = create_database_engine(settings)
    store = LocalObjectStore(settings.object_storage_path)
    worker = Worker(engine, store, settings.ml_n_jobs)
    suffix = uuid4().hex[:8]
    versions = []
    with create_session_factory(engine)() as session:
        project = create_project(session, f"Synthetic demonstration {suffix}")
        for cohort in (1, 2):
            data = generate(
                SyntheticConfig(dataset_id=f"synthetic-{suffix}-{cohort}", cohort_seed=cohort)
            )
            with store.staging_directory() as directory:
                data.write(directory)
                with (
                    (directory / MATRIX_NAME).open("rb") as matrix,
                    (directory / METADATA_NAME).open("rb") as metadata,
                ):
                    job = register_dataset(
                        session,
                        store,
                        data.manifest,
                        {MATRIX_NAME: matrix, METADATA_NAME: metadata},
                        settings.max_upload_bytes,
                    )
            if job.dataset_version_id is None:
                raise NexusError("Registration did not produce a dataset version")
            versions.append(job.dataset_version_id)

        def execute(kind: str, version: int, config: dict[str, object]) -> AnalysisRun:
            submitted = submit_run(
                session,
                project_id=project.id,
                dataset_version_id=versions[version],
                kind=kind,
                config=config,
            )
            # Runs queued earlier by someone else may come first.
            while worker.run_next() not in (submitted.id, None):
                pass
            session.expire_all()
            run = get_run(session, submitted.id)
            if run.status != "succeeded" or run.report_key is None:
                raise NexusError(f"Run {run.id} did not succeed: {run.error}")
            return run

        proteins = generate_proteins(
            # A spread, because a family whose members are all one length makes the length
            # figure a solid block and never exercises the coverage warning beside a hit.
            SyntheticProteinConfig(dataset_id=f"proteins-{suffix}", length_spread=25)
        )
        with store.staging_directory() as directory:
            proteins.write(directory)
            with (directory / FASTA_NAME).open("rb") as fasta:
                protein_job = register_dataset(
                    session,
                    store,
                    proteins.manifest,
                    {FASTA_NAME: fasta},
                    settings.max_upload_bytes,
                )
        if protein_job.dataset_version_id is None:
            raise NexusError("Registration did not produce a dataset version")
        versions.append(protein_job.dataset_version_id)

        training = execute(
            "biomarker_discovery",
            0,
            {"label_column": "condition", "positive_class": "case", "negative_class": "control"},
        )
        primary = next(model for model in training.models if model.is_primary)
        validation = execute("biomarker_external_validation", 1, {"model_id": str(primary.id)})
        proteins_run = execute("protein_sequence_analysis", 2, {})
        reference = generate_proteins(
            SyntheticProteinConfig(
                dataset_id=f"protein-reference-{suffix}",
                cohort_seed=2,
                members=2,
                length_spread=25,
            )
        )
        with store.staging_directory() as directory:
            reference.write(directory)
            with (directory / FASTA_NAME).open("rb") as fasta:
                reference_job = register_dataset(
                    session,
                    store,
                    reference.manifest,
                    {FASTA_NAME: fasta},
                    settings.max_upload_bytes,
                )
        if reference_job.dataset_version_id is None:
            raise NexusError("Registration did not produce a dataset version")
        versions.append(reference_job.dataset_version_id)
        arguments.output.mkdir(parents=True, exist_ok=True)
        runs = [
            ("discovery", training),
            ("external-validation", validation),
            ("proteins", proteins_run),
        ]
        if shutil.which("blastp") is None:
            print("blastp: not installed, skipping the database search")
        else:
            runs.append(
                (
                    "database-search",
                    execute(
                        "protein_database_search",
                        2,
                        {"reference_dataset_version_id": str(versions[3])},
                    ),
                )
            )
        structures = generate_structures(
            SyntheticStructureConfig(dataset_id=f"structures-{suffix}", families=2, members=2)
        )
        with store.staging_directory() as directory:
            structures.write(directory)
            handles = {name: (directory / name).open("rb") for name in structures.documents}
            try:
                structure_job = register_dataset(
                    session, store, structures.manifest, handles, settings.max_upload_bytes
                )
            finally:
                for handle in handles.values():
                    handle.close()
        if structure_job.dataset_version_id is None:
            raise NexusError("Registration did not produce a dataset version")
        versions.append(structure_job.dataset_version_id)
        structures_run = execute("protein_structure_comparison", len(versions) - 1, {})
        runs.append(("structures", structures_run))
        community = generate_microbiome(
            SyntheticMicrobiomeConfig(dataset_id=f"microbiome-{suffix}")
        )
        with store.staging_directory() as directory:
            community.write(directory)
            with (
                (directory / TABLE_NAME).open("rb") as taxa,
                (directory / METADATA_NAME).open("rb") as metadata,
            ):
                community_job = register_dataset(
                    session,
                    store,
                    community.manifest,
                    {TABLE_NAME: taxa, METADATA_NAME: metadata},
                    settings.max_upload_bytes,
                )
        if community_job.dataset_version_id is None:
            raise NexusError("Registration did not produce a dataset version")
        versions.append(community_job.dataset_version_id)
        microbiome_run = execute(
            "microbiome_profile",
            len(versions) - 1,
            {
                "group_column": "condition",
                "first_group": "case",
                "second_group": "control",
                # One sample per subject here, so this only states the design.
                "subject_column": "subject_id",
                "permutations": 299,
            },
        )
        runs.append(("microbiome", microbiome_run))
        molecules = generate_compounds(
            SyntheticCompoundConfig(dataset_id=f"compounds-{suffix}", series=6, members=6)
        )
        with store.staging_directory() as directory:
            molecules.write(directory)
            with (directory / COMPOUND_NAME).open("rb") as table:
                compound_job = register_dataset(
                    session,
                    store,
                    molecules.manifest,
                    {COMPOUND_NAME: table},
                    settings.max_upload_bytes,
                )
        if compound_job.dataset_version_id is None:
            raise NexusError("Registration did not produce a dataset version")
        versions.append(compound_job.dataset_version_id)
        # Average linkage rather than the default grouping: it is the one clustering that
        # says how far apart two clusters are, and the one the demonstration draws as a tree.
        compounds_run = execute(
            "compound_profile", len(versions) - 1, {"clustering": "average_linkage"}
        )
        runs.append(("compounds", compounds_run))
        activity_run = execute(
            "compound_activity",
            len(versions) - 1,
            {
                "activity_column": "activity",
                "cv_folds": 3,
                "trees": 100,
                "shuffled_repeats": 2,
                "use_fingerprints": False,
            },
        )
        runs.append(("activity", activity_run))
        # A cohort with survival times. The run has to find the one feature that tracks the hidden
        # risk.
        followed = generate(
            SyntheticConfig(
                dataset_id=f"survival-{suffix}",
                cohort_seed=5,
                subjects=200,
                survival_hazard=0.6,
                survival_condition_hazard=0.5,
            )
        )
        with store.staging_directory() as directory:
            followed.write(directory)
            with (
                (directory / MATRIX_NAME).open("rb") as matrix,
                (directory / METADATA_NAME).open("rb") as metadata,
            ):
                survival_job = register_dataset(
                    session,
                    store,
                    followed.manifest,
                    {MATRIX_NAME: matrix, METADATA_NAME: metadata},
                    settings.max_upload_bytes,
                )
        if survival_job.dataset_version_id is None:
            raise NexusError("Registration did not produce a dataset version")
        versions.append(survival_job.dataset_version_id)
        survival_run = execute(
            "survival_analysis",
            len(versions) - 1,
            {
                "time_column": "time_to_event",
                "event_column": "event",
                "time_unit": "months",
                "group_column": "condition",
                "groups": ["case", "control"],
                "screen_features": True,
                "test_assumption": True,
            },
        )
        runs.append(("survival", survival_run))
        pictures = generate_images(
            SyntheticImageConfig(
                dataset_id=f"images-{suffix}",
                images=12,
                # So the demo report shows micrometres. The number is made up.
                pixel_size_um=0.5,
            )
        )
        with store.staging_directory() as directory:
            pictures.write(directory)
            handles = {
                name: (directory / name).open("rb")
                for name in [*pictures.planes, IMAGE_METADATA_NAME]
            }
            try:
                image_job = register_dataset(
                    session, store, pictures.manifest, handles, settings.max_upload_bytes
                )
            finally:
                for handle in handles.values():
                    handle.close()
        if image_job.dataset_version_id is None:
            raise NexusError("Registration did not produce a dataset version")
        versions.append(image_job.dataset_version_id)
        imaging_run = execute(
            "image_morphometry",
            len(versions) - 1,
            {"group_column": "condition", "first_group": "case", "second_group": "control"},
        )
        runs.append(("imaging", imaging_run))
        drawn = 0
        for name, run in runs:
            path = arguments.output / f"{name}-{run.id}.md"
            path.write_bytes(store.verified_path(run.report_key or "").read_bytes())
            print(f"{name}: run {run.id}, report {path}")
            drawn += _write_figures(run.kind, run.result or {}, arguments.output / "figures", name)
        if drawn:
            print(f"figures: {drawn} drawn into {arguments.output / 'figures'}")
        elif not renderer_available():
            print("figures: install the figures extra to draw them beside the reports")
        external = (validation.result or {})["external"]["auroc"]
        clusters = len((proteins_run.result or {})["clusters"])
        folds = len((structures_run.result or {})["clusters"])
        print(f"proteins: {clusters} sequence clusters found")
        print(f"structures: {folds} folds found among 4 chains")
        taxa = (microbiome_run.result or {})["differences"]
        found = sum(1 for item in taxa if item["q_value"] < 0.05)
        print(f"microbiome: {found} taxa differ at a false discovery rate of 5%")
        images_result = imaging_run.result or {}
        differing = sum(1 for item in images_result["comparisons"] if item["q_value"] < 0.05)
        print(f"imaging: {images_result['object_count']} objects segmented in "
              f"{images_result['image_count']} images, {differing} measures differ "
              "between the groups")  # fmt: skip
        followed_up = survival_run.result or {}
        screened = followed_up.get("features") or []
        best = screened[0] if screened else None
        comparison = followed_up.get("comparison") or {}
        print(
            f"survival: {followed_up['event_count']} of {followed_up['subject_count']} had the "
            f"event; the groups differ at p {comparison.get('p_value', float('nan')):.3f}"
            + (
                f", and the strongest of {followed_up.get('tested_features', 0)} features "
                "screened is "
                f"{best['name']} at a hazard ratio of {best['hazard_ratio']:.2f} per "
                f"doubling (q {best['q_value']:.1e})"
                if best is not None
                else ""
            )
        )
        activity = activity_run.result or {}
        performance = activity["performance"]
        verdict = "beats" if performance["beats_baseline"] else "does not beat"
        print(
            f"activity: R-squared {performance['mean']:.2f} over {len(activity['folds'])} "
            f"scaffold-split folds, which {verdict} a model with no features "
            f"({performance['baseline']:.2f}); shuffled labels score "
            f"{performance['shuffled_mean']:.2f}"
        )
        result = compounds_run.result or {}
        print(f"compounds: {len(result['scaffolds'])} scaffolds and "
              f"{len(result['clusters'])} similarity clusters among "
              f"{result['compound_count']} molecules")  # fmt: skip
        print(f"{primary.name}: held-out AUROC {primary.metrics['auroc']:.3f}, "
              f"second cohort AUROC {external:.3f}")  # fmt: skip
        print("literature: needs network access to PubMed, so the demonstration leaves it out; "
              "run `nexus fetch-pubmed` and register the result")  # fmt: skip
        print("Synthetic data: these numbers say nothing about real biology.")
    engine.dispose()


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="nexus", description="NEXUS BioAI. Research use only.")
    commands = parser.add_subparsers(required=True, metavar="command")

    # `--help` is the only description of this tool anybody reads, so every argument carries a
    # line of its own. A bare `--features` says nothing about what it counts.
    def command(name: str, what: str) -> argparse.ArgumentParser:
        return commands.add_parser(name, help=what, description=what)

    doctor = command("doctor", "show the CPU, memory and GPU that were found")
    doctor.set_defaults(handler=_doctor)

    check = command(
        "check-storage", "check every stored report, table, model and dataset file is still there"
    )
    check.add_argument(
        "--quick",
        action="store_true",
        help="only check each object is present, without reading it to confirm its content",
    )
    check.set_defaults(handler=_check_storage)

    worker = command("worker", "execute queued analysis runs")
    worker.add_argument("--until-idle", action="store_true", help="exit when the queue is empty")
    worker.set_defaults(handler=_worker)

    synth = command("synth", "write a synthetic expression dataset")
    synth.add_argument("output", type=Path, help="directory to write the dataset into")
    synth.add_argument(
        "--dataset-id", default="synthetic-expression", help="name the dataset is written under"
    )
    synth.add_argument(
        "--cohort-seed", type=int, default=1, help="seed for the cohort; same seed, same data"
    )
    synth.add_argument("--subjects", type=int, default=120, help="samples in the cohort")
    synth.add_argument("--features", type=int, default=500, help="genes measured per sample")
    synth.set_defaults(handler=_synth)

    proteins = command("synth-proteins", "write synthetic protein families")
    proteins.add_argument("output", type=Path, help="directory to write the FASTA into")
    proteins.add_argument(
        "--dataset-id", default="synthetic-proteins", help="name the dataset is written under"
    )
    proteins.add_argument("--families", type=int, default=5, help="families to generate")
    proteins.add_argument("--members", type=int, default=4, help="sequences per family")
    proteins.add_argument(
        "--length-spread",
        type=int,
        default=0,
        help="how far a member's length may wander from its family's, in residues; 0 gives every "
        "member the same length",
    )
    proteins.set_defaults(handler=_synth_proteins)

    structures = command("synth-structures", "write synthetic structure families")
    structures.add_argument("output", type=Path, help="directory to write the PDB files into")
    structures.add_argument(
        "--dataset-id", default="synthetic-structures", help="name the dataset is written under"
    )
    structures.add_argument("--families", type=int, default=3, help="folds to generate")
    structures.add_argument("--members", type=int, default=2, help="structures per fold")
    structures.add_argument(
        "--permuted-members",
        type=int,
        default=0,
        help="extra members per family whose chain visits the same fold in another order",
    )
    structures.add_argument(
        "--vary-shapes",
        action="store_true",
        help="give each family its own number of elements, element length and packing, so two "
        "families are unrelated folds rather than two arrangements of the same parts",
    )
    structures.set_defaults(handler=_synth_structures)

    compounds = command("synth-compounds", "write synthetic compound series")
    compounds.add_argument("output", type=Path, help="directory to write the table into")
    compounds.add_argument(
        "--dataset-id", default="synthetic-compounds", help="name the dataset is written under"
    )
    compounds.add_argument("--series", type=int, default=4, help="scaffolds to build around")
    compounds.add_argument("--members", type=int, default=6, help="compounds per scaffold")
    compounds.set_defaults(handler=_synth_compounds)

    images = command("synth-images", "write synthetic images with known objects")
    images.add_argument("output", type=Path, help="directory to write the images into")
    images.add_argument(
        "--dataset-id", default="synthetic-images", help="name the dataset is written under"
    )
    images.add_argument("--images", type=int, default=8, help="images to draw")
    images.add_argument("--size", type=int, default=256, help="side of each image, in pixels")
    images.add_argument("--objects", type=int, default=25, help="objects planted in each image")
    images.set_defaults(handler=_synth_images)

    microbiome = command("synth-microbiome", "write a synthetic taxon table")
    microbiome.add_argument("output", type=Path, help="directory to write the table into")
    microbiome.add_argument(
        "--dataset-id", default="synthetic-microbiome", help="name the dataset is written under"
    )
    microbiome.add_argument("--samples", type=int, default=80, help="samples in the cohort")
    microbiome.add_argument("--taxa", type=int, default=150, help="taxa in the table")
    microbiome.set_defaults(handler=_synth_microbiome)

    pubmed = command("fetch-pubmed", "fetch literature records from PubMed")
    pubmed.add_argument("term", help="a PubMed query, as you would type it there")
    pubmed.add_argument("output", type=Path, help="directory to write the records into")
    pubmed.add_argument(
        "--dataset-id", default="pubmed-search", help="name the dataset is written under"
    )
    pubmed.add_argument(
        "--max-records", type=int, default=200, help="most records to ask PubMed for"
    )
    pubmed.set_defaults(handler=_fetch_pubmed)

    references = command("import-references", "read a BibTeX or RIS export as a literature dataset")
    references.add_argument("file", type=Path, help="a .bib, .ris or .nbib file you exported")
    references.add_argument("output", type=Path, help="directory to write the dataset into")
    references.add_argument(
        "--dataset-id", default="reference-list", help="name the dataset is written under"
    )
    references.add_argument("--name", default=None, help="what to call the dataset")
    references.set_defaults(handler=_import_references)

    chembl = command("fetch-chembl", "fetch measured activities from ChEMBL")
    chembl.add_argument("target", help="a ChEMBL target identifier, such as CHEMBL203")
    chembl.add_argument("output", type=Path, help="directory to write the activities into")
    chembl.add_argument(
        "--dataset-id", default="chembl-activities", help="name the dataset is written under"
    )
    chembl.add_argument(
        "--standard-type",
        choices=ACTIVITY_TYPES,
        default="IC50",
        help="the measurement to keep; two kinds of measurement do not belong in one column",
    )
    chembl.add_argument(
        "--assay-type",
        choices=["B", "F", "A", "P", "T", "U", "any"],
        default="B",
        help="B is a binding assay, F functional",
    )
    chembl.add_argument(
        "--max-records", type=int, default=2000, help="most activities to ask ChEMBL for"
    )
    chembl.set_defaults(handler=_fetch_chembl)

    bleed = command(
        "measure-bleed",
        "measure a channel bleed matrix from a directory of single-stain controls",
    )
    bleed.add_argument("directory", type=Path, help="a written imaging dataset of controls")
    bleed.add_argument(
        "--stain-column",
        default="stained_channel",
        help="metadata column saying which channel each control carries the stain for",
    )
    bleed.set_defaults(handler=_measure_bleed)

    large = command(
        "measure-large-image",
        "measure one image that is too large to hold in memory, tile by tile",
    )
    large.add_argument("image", type=Path, help="an uncompressed TIFF, one plane or a stack")
    large.add_argument(
        "--segment-on",
        type=int,
        default=None,
        help="channel to find the objects in, where the file holds a stack; the rest are "
        "measured inside those objects",
    )
    large.add_argument("--output", type=Path, help="write the objects to this CSV")
    large.add_argument("--tile", type=int, default=2048, help="side of each tile, in pixels")
    large.add_argument(
        "--margin",
        type=int,
        default=128,
        help="pixels read around every tile; must be wider than the largest object",
    )
    large.add_argument(
        "--smoothing",
        type=float,
        default=1.0,
        help="blur applied before the threshold, in pixels; 0 leaves the image as it is",
    )
    large.add_argument(
        "--minimum-pixels", type=int, default=50, help="objects smaller than this are dropped"
    )
    large.add_argument(
        "--flatten-radius",
        type=int,
        default=0,
        help="radius of the background estimate taken off first, in pixels; 0 takes off nothing",
    )
    large.add_argument(
        "--keep-touching-together",
        action="store_true",
        help="leave touching objects as one instead of parting them",
    )
    large.add_argument("--limit", type=int, default=2000, help="objects kept in the CSV")
    large.add_argument(
        "--full-scale",
        type=float,
        default=65535.0,
        help="intensity standing for full scale, which the pixels are divided by",
    )
    large.set_defaults(handler=_measure_large_image)

    index = command(
        "index-entities",
        "index what finished runs named, so findings can be followed across engines",
    )
    index.add_argument("--project-id", help="only the runs of this project")
    index.set_defaults(handler=_index_entities)

    study = command("study", "write several finished runs up as one document or archive")
    study.add_argument("run_id", nargs="+", help="the runs to write up, in the order to read them")
    study.add_argument("output", type=Path, help="a .md file, or a .zip for the figures as well")
    study.add_argument(
        "--title", default="NEXUS BioAI study", help="heading the document is written under"
    )
    study.add_argument(
        "--no-pictures", action="store_true", help="leave the drawn figures out of a zip"
    )
    study.set_defaults(handler=_study)

    pdb = command("fetch-pdb", "download structure entries from the PDB archive")
    pdb.add_argument("entries", nargs="+", help="PDB identifiers, such as 1CRN 2HHB")
    pdb.add_argument("output", type=Path, help="directory to write the structures into")
    pdb.add_argument(
        "--dataset-id", default="pdb-structures", help="name the dataset is written under"
    )
    pdb.add_argument("--name", default=None, help="what to call the dataset")
    pdb.set_defaults(handler=_fetch_pdb)

    geo = command("fetch-geo", "download an expression study from NCBI GEO")
    geo.add_argument("series", help="a GEO series accession, such as GSE121812")
    geo.add_argument("output", type=Path, help="directory to write the study into")
    geo.add_argument(
        "--value-scale",
        choices=[scale.value for scale in ValueScale],
        required=True,
        help="what the values are; a series matrix does not say, and it is never guessed",
    )
    geo.add_argument("--dataset-id", default="geo-series", help="name the dataset is written under")
    geo.add_argument("--platform", default=None, help="for a series split across platforms")
    geo.add_argument(
        "--subject-column",
        default=None,
        help="a characteristic column that identifies the subject, where the submitters gave one",
    )
    geo.add_argument(
        "--gene-symbols",
        action="store_true",
        help="also write each feature's gene, from the platform's own annotation, so that this "
        "study can be compared with a study on another platform",
    )
    geo.set_defaults(handler=_fetch_geo)

    mgnify = command("fetch-mgnify", "download a microbiome study from MGnify")
    mgnify.add_argument("study", help="a MGnify study accession, such as MGYS00001188")
    mgnify.add_argument("output", type=Path, help="directory to write the study into")
    mgnify.add_argument(
        "--dataset-id", default="mgnify-study", help="name the dataset is written under"
    )
    mgnify.set_defaults(handler=_fetch_mgnify)

    key = command("key", "create, list or revoke API keys")
    key_actions = key.add_subparsers(required=True, metavar="action", dest="action")
    key.set_defaults(handler=_key)
    create = key_actions.add_parser("create", help="create a key and print its token once")
    create.add_argument("name", help="what the key is for, so it can be told from the others")
    create.add_argument(
        "--role", choices=ROLES, default="reader", help="what the key is allowed to do"
    )
    create.add_argument(
        "--expires-in-days",
        type=int,
        default=None,
        help="days until the key stops working; left out, it does not expire",
    )
    key_actions.add_parser("list", help="list the keys, without their tokens")
    revoke = key_actions.add_parser("revoke", help="revoke a key by its id")
    revoke.add_argument("key_id", help="the id `key list` shows, not the token")

    demo = command("demo", "run the whole workflow on synthetic data")
    demo.add_argument(
        "--output",
        type=Path,
        default=Path("var/demo"),
        help="directory the datasets and reports are written into",
    )
    demo.set_defaults(handler=_demo)
    return parser


def main() -> None:
    arguments = _parser().parse_args()
    try:
        settings = get_settings()
        configure_logging(settings.log_level)
        arguments.handler(settings, arguments)
    except NexusError as error:
        sys.exit(f"Error: {error.message}")
    except ValidationError as error:
        details = "; ".join(
            f"{'.'.join(map(str, item['loc']))}: {item['msg']}" for item in error.errors()
        )
        sys.exit(f"Error: invalid settings or arguments: {details}")
    except OperationalError:
        sys.exit("Error: the database is not available. Is PostgreSQL running?")
