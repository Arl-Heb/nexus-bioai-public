from datetime import UTC, datetime
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Query
from fastapi.responses import Response

from apps.api.dependencies import (
    Limit,
    Offset,
    Reader,
    SessionDependency,
    SettingsDependency,
    StoreDependency,
    Writer,
)
from apps.api.reads import note_read
from apps.api.schemas import (
    EngineRead,
    EntityAppearance,
    EntityLinkRead,
    FigureRead,
    ModelRead,
    Page,
    RunActivity,
    RunComparison,
    RunCreate,
    RunEntities,
    RunFigures,
    RunRead,
    RunResults,
)
from nexus.core.errors import NotFoundError, StorageError, ToolUnavailableError
from nexus.engines.registry import ENGINES
from nexus.entities.extract import MATCHED_ON
from nexus.entities.service import entities_of_run, shared_between
from nexus.experiments import service
from nexus.experiments.bundle import (
    BundleRun,
    BundleTable,
    build_bundle,
    build_comparison_bundle,
    build_study_bundle,
)
from nexus.experiments.models import AnalysisRun, RunStatus
from nexus.experiments.study import (
    NOTES_PER_RUN,
    SharedFinding,
    StudyNote,
    StudyRun,
    build_study_report,
)
from nexus.figures import (
    FORMATS,
    MEDIA_TYPES,
    RendererMissingError,
    figure_bytes,
    figures_for,
    run_comparison,
)
from nexus.figures.specs import Figure, shared_findings
from nexus.notebook import service as notebook

router = APIRouter(tags=["runs"])


def _markdown(content: bytes, name: str) -> Response:
    return Response(
        content,
        media_type="text/markdown; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{name}.md"'},
    )


@router.get("/engines")
def list_engines(principal: Reader) -> list[EngineRead]:
    """List the available analysis kinds with the JSON Schema of their configuration."""
    return [
        EngineRead(
            kind=engine.kind,
            modality=engine.modality,
            config_schema=engine.config_type.model_json_schema(),
        )
        for engine in ENGINES.values()
    ]


@router.post("/runs", status_code=202)
def submit_run(body: RunCreate, session: SessionDependency, principal: Writer) -> RunRead:
    """Queue an analysis. A worker process executes it; poll the run for its status."""
    principal.require(body.project_id)
    run = service.submit_run(
        session,
        project_id=body.project_id,
        dataset_version_id=body.dataset_version_id,
        kind=body.kind,
        config=body.config,
    )
    return RunRead.model_validate(run)


@router.get("/runs")
def list_runs(
    session: SessionDependency,
    principal: Reader,
    project_id: UUID | None = None,
    status: RunStatus | None = None,
    limit: Limit = 50,
    offset: Offset = 0,
) -> Page[RunRead]:
    """List runs in the projects this key reaches."""
    if project_id is not None:
        principal.require(project_id)
    runs, total = service.list_runs(
        session,
        project_id=project_id,
        status=status,
        limit=limit,
        offset=offset,
        project_ids=principal.visible_projects(),
    )
    return Page(items=[RunRead.model_validate(run) for run in runs], total=total)


@router.get("/runs/activity")
def run_activity(
    session: SessionDependency,
    principal: Reader,
    since: datetime | None = None,
    limit: Limit = 200,
) -> RunActivity:
    """The runs whose state has moved since a moment, for a page watching work happen.

    Without ``since`` it answers with the runs it can see and a watermark to ask from, which
    is how a reader starts. A run's state moves when it is queued, picked up, reaches a new
    stage, or ends. Asking again with the watermark returned here misses nothing; it may
    repeat a run, because the watermark is held a little behind the clock so that a change
    still being written is not stepped over.
    """
    changed, watermark = service.runs_changed_since(
        session, since=since, limit=limit, project_ids=principal.visible_projects()
    )
    return RunActivity(
        runs=[RunRead.model_validate(run) for run in changed],
        watermark=watermark,
        more=len(changed) == limit,
    )


@router.get("/runs/compare")
def compare_runs(
    run_id: Annotated[list[UUID], Query(min_length=2, max_length=10)],
    session: SessionDependency,
    principal: Reader,
) -> RunComparison:
    """Compare the configurations and held-out metrics of finished runs."""
    for identifier in run_id:
        principal.require(service.get_run(session, identifier).project_id)
    comparison = service.compare_runs(session, run_id)
    figure = run_comparison(comparison)
    return RunComparison.model_validate(
        comparison
        | {
            "figures": [
                FigureRead(
                    key=figure.key,
                    title=figure.title,
                    note=figure.note,
                    description=figure.description,
                    spec=figure.spec,
                )
            ]
            if figure is not None
            else []
        }
    )


@router.get("/runs/compare/export", response_class=Response)
def export_comparison(
    run_id: Annotated[list[UUID], Query(min_length=2, max_length=10)],
    session: SessionDependency,
    store: StoreDependency,
    settings: SettingsDependency,
    principal: Reader,
    pictures: Annotated[
        bool, Query(description="Draw the comparison figure as SVG and PNG as well")
    ] = True,
) -> Response:
    """The comparison and each run it compares, in one archive."""
    for identifier in run_id:
        principal.require(service.get_run(session, identifier).project_id)
    comparison = service.compare_runs(session, run_id)
    figure = run_comparison(comparison)
    packed: list[BundleRun] = []
    for identifier in run_id:
        run = service.get_finished_run(session, identifier)
        note_read(session, settings, "run.results_read", run)
        packed.append(
            BundleRun(
                run_id=run.id,
                kind=run.kind,
                result=run.result or {},
                provenance=run.provenance or {},
                report=store.verified_path(run.report_key).read_bytes() if run.report_key else None,
            )
        )
    content = build_comparison_bundle(
        comparison=comparison,
        runs=packed,
        figures=[figure] if figure is not None else [],
        pictures=pictures,
    )
    return Response(
        content,
        media_type="application/zip",
        headers={"Content-Disposition": 'attachment; filename="nexus-comparison.zip"'},
    )


@router.get("/reports/study", response_class=Response)
def study_report(
    run_id: Annotated[list[UUID], Query(min_length=1, max_length=20)],
    session: SessionDependency,
    store: StoreDependency,
    settings: SettingsDependency,
    principal: Reader,
    title: Annotated[str, Query(max_length=200)] = "NEXUS BioAI study",
    pictures: Annotated[bool, Query(description="Draw every figure as SVG and PNG")] = True,
    archive: Annotated[
        bool, Query(description="Answer with a zip of the study and its figures")
    ] = True,
) -> Response:
    """Several runs written up as one study: what was run, what agreed, every limit.

    Nothing is recalculated. Each run's own report is carried inside the document, and the
    findings in common are the identifiers the runs named, taken from the entity index.
    `archive=false` answers with the Markdown alone.
    """
    for identifier in run_id:
        principal.require(service.get_run(session, identifier).project_id)
    runs: list[StudyRun] = []
    packed: list[BundleRun] = []
    figures: list[Figure] = []
    for identifier in run_id:
        run = service.get_run(session, identifier)
        note_read(session, settings, "run.results_read", run)
        report = (
            store.verified_path(run.report_key).read_bytes().decode() if run.report_key else None
        )
        written, _ = notebook.list_notes(session, limit=NOTES_PER_RUN + 1, offset=0, run_id=run.id)
        runs.append(
            StudyRun(
                notes=[
                    StudyNote(
                        body=note.body,
                        written_at=note.created_at,
                        pinned_figure=note.pinned_figure,
                    )
                    # Oldest first: a notebook reads as the thinking happened, and the list
                    # comes back newest first because that is what a notebook page wants.
                    for note in reversed(written)
                ],
                run_id=run.id,
                kind=run.kind,
                dataset=_dataset_name(run),
                status=run.status,
                created_at=run.created_at,
                result=run.result or {},
                report=report,
            )
        )
        packed.append(
            BundleRun(
                run_id=run.id,
                kind=run.kind,
                result=run.result or {},
                provenance=run.provenance or {},
                report=report.encode() if report else None,
            )
        )
        figures.extend(
            figure.renamed(f"{run.id}-{figure.key}")
            for figure in figures_for(run.kind, run.result or {})
        )
    agreed = shared_between(session, run_id)
    shared = [
        SharedFinding(label=label, kind=kind, named_by=where) for label, kind, where in agreed
    ]
    # Drawn first, so the one figure about the study as a whole is not buried among the runs'.
    grid = shared_findings(
        [
            {
                "label": label,
                "kind": kind,
                "named_by": [
                    {"run_id": str(run), "run_kind": run_kind, "role": role}
                    for run, run_kind, role in where
                ],
            }
            for label, kind, where in agreed
        ],
        runs=[{"run_id": str(run.run_id), "run_kind": run.kind} for run in runs],
    )
    if grid is not None:
        figures.insert(0, grid)
    document = build_study_report(
        title=title,
        runs=runs,
        shared=shared,
        written_at=datetime.now(UTC),
        matched_on=MATCHED_ON,
    )
    if not archive:
        return Response(
            document,
            media_type="text/markdown; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="nexus-study.md"'},
        )
    return Response(
        build_study_bundle(study=document, runs=packed, figures=figures, pictures=pictures),
        media_type="application/zip",
        headers={"Content-Disposition": 'attachment; filename="nexus-study.zip"'},
    )


def _dataset_name(run: AnalysisRun) -> str:
    """From the provenance."""
    dataset = (run.provenance or {}).get("dataset") or {}
    name = dataset.get("name") or dataset.get("dataset_id") or ""
    version = dataset.get("version")
    return f"{name} v{version}" if name and version else str(name)


@router.get("/runs/{run_id}")
def get_run(run_id: UUID, session: SessionDependency, principal: Reader) -> RunRead:
    run = service.get_run(session, run_id)
    principal.require(run.project_id)
    return RunRead.model_validate(run)


@router.post("/runs/{run_id}/rerun", status_code=202)
def rerun(run_id: UUID, session: SessionDependency, principal: Writer) -> RunRead:
    """Queue the same analysis again, with identical data and configuration."""
    principal.require(service.get_run(session, run_id).project_id)
    return RunRead.model_validate(service.rerun(session, run_id))


@router.get("/runs/{run_id}/results")
def get_results(
    run_id: UUID,
    session: SessionDependency,
    settings: SettingsDependency,
    principal: Reader,
) -> RunResults:
    principal.require(service.get_run(session, run_id).project_id)
    run = service.get_finished_run(session, run_id)
    note_read(session, settings, "run.results_read", run)
    return RunResults(
        run_id=run.id,
        kind=run.kind,
        provenance=run.provenance or {},
        models=[ModelRead.model_validate(model) for model in run.models],
        result=run.result or {},
    )


@router.get("/runs/{run_id}/figures")
def get_figures(
    run_id: UUID,
    session: SessionDependency,
    settings: SettingsDependency,
    principal: Reader,
) -> RunFigures:
    """The figures this run holds the numbers for, as Vega-Lite specifications.

    The data travels inside each specification, so a caller needs nothing else to draw one.
    """
    principal.require(service.get_run(session, run_id).project_id)
    run = service.get_finished_run(session, run_id)
    note_read(session, settings, "run.results_read", run)
    return RunFigures(
        run_id=run.id,
        kind=run.kind,
        figures=[
            FigureRead(
                key=figure.key,
                title=figure.title,
                note=figure.note,
                description=figure.description,
                spec=figure.spec,
            )
            for figure in figures_for(run.kind, run.result or {})
        ],
    )


@router.get("/runs/{run_id}/figures/{filename}", response_class=Response)
def download_figure(
    run_id: UUID,
    filename: str,
    session: SessionDependency,
    settings: SettingsDependency,
    principal: Reader,
) -> Response:
    """One figure, by its key and the form wanted: ``volcano.svg``, ``volcano.csv``, and so on.

    A reader who cannot carry a figure away cannot put it in a thesis or check it, so the
    picture and the rows behind it are served beside the specification. The two pictures need
    the optional drawing library; without it the specification and the rows are still served.
    """
    key, _, shape = filename.partition(".")
    if shape not in FORMATS:
        raise NotFoundError(
            f"A figure is served as {', '.join(FORMATS)}; {filename!r} asks for none of them"
        )
    principal.require(service.get_run(session, run_id).project_id)
    run = service.get_finished_run(session, run_id)
    figures = {figure.key: figure for figure in figures_for(run.kind, run.result or {})}
    if key not in figures:
        raise NotFoundError(f"This run has no figure named {key!r}")
    note_read(session, settings, "run.results_read", run)
    try:
        content = figure_bytes(figures[key].spec, shape)
    except RendererMissingError as error:
        raise ToolUnavailableError(str(error)) from error
    return Response(
        content,
        media_type=MEDIA_TYPES[shape],
        headers={"Content-Disposition": f'attachment; filename="nexus-{key}-{run_id}.{shape}"'},
    )


@router.get("/runs/{run_id}/tables/{name}.csv", response_class=Response)
def download_table(
    run_id: UUID,
    name: str,
    session: SessionDependency,
    settings: SettingsDependency,
    store: StoreDependency,
    principal: Reader,
) -> Response:
    """Download a full table the run wrote, such as every tested feature of a comparison.

    The result holds the most significant rows so that a page can be rendered without loading
    megabytes of JSON. This is where the rest of them live.
    """
    principal.require(service.get_run(session, run_id).project_id)
    run = service.get_finished_run(session, run_id)
    key = (run.table_keys or {}).get(name)
    if key is None:
        available = ", ".join(sorted(run.table_keys or {})) or "none"
        raise NotFoundError(f"This run has no table named {name!r}. It has: {available}")
    note_read(session, settings, "run.results_read", run)
    return Response(
        store.verified_path(key).read_bytes(),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="nexus-{name}-{run_id}.csv"'},
    )


@router.get("/runs/{run_id}/entities")
def run_entities(
    run_id: UUID, session: SessionDependency, principal: Reader, limit: Limit = 200
) -> RunEntities:
    """What this run named, and which other runs named the same things.

    The identifiers are matched as the data carries them and never by similarity of name, so
    a probe set and a gene symbol for the same gene do not link; `matched_on` says as much on
    every entry. Only runs in projects this key reaches are named.
    """
    run = service.get_run(session, run_id)
    principal.require(run.project_id)
    found = entities_of_run(session, run_id, limit=limit, project_ids=principal.visible_projects())
    return RunEntities(
        run_id=run_id,
        entities=[
            EntityLinkRead(
                entity_id=item.entity_id,
                kind=item.kind,
                label=item.label,
                role=item.role,
                matched_on=item.matched_on,
                appears_in=[
                    EntityAppearance(
                        run_id=where.run_id,
                        run_kind=where.run_kind,
                        role=where.role,
                        label=where.label,
                    )
                    for where in item.appears_in
                ],
            )
            for item in found
        ],
    )


@router.get("/runs/{run_id}/export", response_class=Response)
def export_run(
    run_id: UUID,
    session: SessionDependency,
    store: StoreDependency,
    settings: SettingsDependency,
    principal: Reader,
    pictures: Annotated[
        bool,
        Query(
            description="Draw each figure as SVG and PNG as well, where the optional "
            "rendering library is installed"
        ),
    ] = True,
) -> Response:
    """The whole run in one archive: results, report, every figure and every full table.

    A result that can only be read inside this application cannot be taken to a supervisor or
    into a thesis. Everything in the archive stands on its own: the figures carry their data
    inside their specifications, and nothing points back at this server.
    """
    principal.require(service.get_run(session, run_id).project_id)
    run = service.get_finished_run(session, run_id)
    report = store.verified_path(run.report_key).read_bytes() if run.report_key else None
    tables = [
        BundleTable(name=name, content=store.verified_path(key).read_bytes())
        for name, key in sorted((run.table_keys or {}).items())
    ]
    note_read(session, settings, "run.results_read", run)
    if report is not None:
        note_read(session, settings, "run.report_read", run)
    content = build_bundle(
        run_id=run.id,
        kind=run.kind,
        result=run.result or {},
        provenance=run.provenance or {},
        figures=figures_for(run.kind, run.result or {}),
        report=report,
        tables=tables,
        pictures=pictures,
    )
    return Response(
        content,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="nexus-run-{run_id}.zip"'},
    )


@router.get("/runs/{run_id}/report", response_class=Response)
def get_report(
    run_id: UUID,
    session: SessionDependency,
    store: StoreDependency,
    settings: SettingsDependency,
    principal: Reader,
) -> Response:
    """Download the report as Markdown."""
    principal.require(service.get_run(session, run_id).project_id)
    run = service.get_finished_run(session, run_id)
    if run.report_key is None:
        raise StorageError("The run has no stored report")
    note_read(session, settings, "run.report_read", run)
    return _markdown(store.verified_path(run.report_key).read_bytes(), f"nexus-report-{run.id}")


@router.get("/models/{model_id}")
def get_model(model_id: UUID, session: SessionDependency, principal: Reader) -> ModelRead:
    model = service.get_model(session, model_id)
    principal.require(service.get_run(session, model.run_id).project_id)
    return ModelRead.model_validate(model)


@router.get("/models/{model_id}/card", response_class=Response)
def get_model_card(
    model_id: UUID,
    session: SessionDependency,
    settings: SettingsDependency,
    principal: Reader,
) -> Response:
    """Download a model card, including the external validations run so far."""
    model = service.get_model(session, model_id)
    principal.require(service.get_run(session, model.run_id).project_id)
    note_read(session, settings, "model.card_read", model)
    return _markdown(service.model_card(session, model_id).encode(), f"model-card-{model_id}")
