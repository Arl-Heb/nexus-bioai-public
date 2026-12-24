"""Dashboard pages. Same services and same access checks as the API."""

from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Annotated, Any
from uuid import UUID

from fastapi import APIRouter, Form, Query, Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from fastapi.templating import Jinja2Templates

from apps.api.dependencies import (
    Principal,
    SessionDependency,
    SettingsDependency,
    StoreDependency,
)
from apps.api.reads import note_read
from apps.dashboard import figures as figure_pages
from apps.dashboard import markup, panels, queries, shell
from apps.dashboard.auth import AdminViewer, Viewer, forget, remember, sign_in_principal
from apps.dashboard.charts import Chart, bar_chart, column_chart, meter
from apps.dashboard.panels import Section, Tile
from nexus import __version__
from nexus.accounts import service as accounts
from nexus.core.compute import inspect_compute
from nexus.core.config import Settings
from nexus.core.errors import NotFoundError, StorageError
from nexus.datasets import service as datasets
from nexus.datasets.manifest import Modality
from nexus.engines.registry import ENGINES
from nexus.experiments import service as experiments
from nexus.experiments.models import AnalysisRun
from nexus.projects import service as projects

router = APIRouter(include_in_schema=False)
templates = Jinja2Templates(directory=str(__file__.rsplit("/", 1)[0] + "/templates"))
templates.env.autoescape = True

PREFIX = "/dashboard"
_PAGE_SIZE = 24

NAVIGATION = (
    ("Overview", PREFIX, "reader"),
    ("Datasets", f"{PREFIX}/datasets", "reader"),
    ("Runs", f"{PREFIX}/runs", "reader"),
    ("Models", f"{PREFIX}/models", "reader"),
    ("Projects", f"{PREFIX}/projects", "reader"),
    ("Engines", f"{PREFIX}/engines", "reader"),
    ("System", f"{PREFIX}/system", "reader"),
    ("Keys", f"{PREFIX}/keys", "admin"),
)


def _since(moment: datetime | None) -> str:
    if moment is None:
        return "—"
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    seconds = (datetime.now(UTC) - moment).total_seconds()
    if seconds < 90:
        return "just now"
    for size, name in ((3600, "minute"), (86400, "hour"), (86400 * 30, "day")):
        if seconds < size * (60 if name == "minute" else 24 if name == "hour" else 30):
            count = int(
                seconds // (size / (60 if name == "minute" else 24 if name == "hour" else 30))
            )
            if count <= 0:
                continue
            return f"{count} {name}{'s' if count != 1 else ''} ago"
    return moment.strftime("%Y-%m-%d")


def _duration(run: AnalysisRun) -> str:
    if run.started_at is None:
        return "—"
    end = run.finished_at or datetime.now(UTC)
    start, finish = run.started_at, end
    if start.tzinfo is None:
        start = start.replace(tzinfo=UTC)
    if finish.tzinfo is None:
        finish = finish.replace(tzinfo=UTC)
    seconds = max(0.0, (finish - start).total_seconds())
    if seconds < 60:
        return f"{seconds:.1f} s"
    return f"{int(seconds // 60)} min {int(seconds % 60)} s"


templates.env.filters["since"] = _since
templates.env.filters["duration"] = _duration


def _is_fragment(request: Request) -> bool:
    """The workstation adds fragment=1 to get a page without its frame."""
    return request.query_params.get("fragment") == "1"


def _target_of(request: Request) -> str:
    """The tree's name for this page. Taken from the address so the two can't drift apart."""
    rest = request.url.path[len(PREFIX) :].strip("/")
    parts = rest.split("/") if rest else []
    query = request.query_params
    if not parts:
        return "page:workstation"
    if parts[0] == "datasets":
        if len(parts) > 1:
            return f"dataset:{parts[1]}"
        if query.get("modality"):
            return f"modality:{query['modality']}"
        return "page:datasets"
    if parts[0] == "runs":
        if len(parts) > 1:
            return f"run:{parts[1]}"
        for name, prefix in (("kind", "engine"), ("status", "status"), ("project_id", "project")):
            if query.get(name):
                return f"{prefix}:{query[name]}"
        return "page:runs"
    if parts[0] == "models" and len(parts) > 1:
        return f"model:{parts[1]}"
    return f"page:{parts[0]}"


def _page(
    request: Request,
    template: str,
    viewer: Principal | None,
    settings: Settings,
    **context: Any,  # noqa: ANN401
) -> HTMLResponse:
    navigation = [
        (name, href)
        for name, href, role in NAVIGATION
        if viewer is not None and (role != "admin" or viewer.is_admin)
    ]
    fragment = _is_fragment(request)
    return templates.TemplateResponse(
        request,
        template,
        {
            "viewer": viewer,
            "navigation": navigation,
            "layout": "fragment.html" if fragment else "base.html",
            "fragment_target": _target_of(request),
            "current": request.url.path,
            "app_name": settings.app_name,
            "version": __version__,
            "environment": settings.app_env,
            "prefix": PREFIX,
            **context,
        },
    )


# --- Signing in and out ----------------------------------------------------------------------


@router.get("/signin", response_class=HTMLResponse)
def sign_in_page(
    request: Request,
    settings: SettingsDependency,
    next_page: Annotated[str, Query(alias="next", max_length=300)] = PREFIX,
    error: Annotated[str, Query(max_length=300)] = "",
) -> HTMLResponse:
    return _page(request, "signin.html", None, settings, next=_safe_next(next_page), error=error)


def _safe_next(target: str) -> str:
    """Never redirect to another site."""
    if target.startswith(PREFIX) and "//" not in target and "\\" not in target:
        return target
    return PREFIX


@router.post("/signin")
def sign_in(
    request: Request,
    session: SessionDependency,
    settings: SettingsDependency,
    key: Annotated[str, Form(max_length=200)],
    next_page: Annotated[str, Form(alias="next", max_length=300)] = PREFIX,
) -> Response:
    principal = sign_in_principal(session, key)
    target = _safe_next(next_page)
    if principal is None:
        return RedirectResponse(
            f"{PREFIX}/signin?error=That+key+is+not+valid%2C+has+expired+or+was+revoked"
            f"&next={target}",
            status_code=303,
        )
    response = RedirectResponse(target, status_code=303)
    remember(response, key.strip(), settings)
    return response


@router.post("/signout")
def sign_out() -> Response:
    response = RedirectResponse(f"{PREFIX}/signin", status_code=303)
    forget(response)
    return response


# --- The workstation shell --------------------------------------------------------------------


@router.get("", response_class=HTMLResponse)
def workstation(
    request: Request,
    session: SessionDependency,
    settings: SettingsDependency,
    viewer: Viewer,
    open_target: Annotated[str, Query(alias="open", max_length=200)] = "",
) -> HTMLResponse:
    """The shell. Each region loads a normal page with fragment=1."""
    visible = viewer.visible_projects()
    tree = shell.explorer(session, visible, viewer.is_admin)
    start = open_target if _known_target(open_target) else "page:overview"
    return _page(
        request,
        "workstation.html",
        viewer,
        settings,
        tree=tree,
        icons=shell.ICONS,
        start=start,
        start_href=_href_of(start),
        bench=_bench(session, settings, visible),
        inspection=None,
    )


def _known_target(target: str) -> bool:
    """Whether the shell can open it."""
    kind, _, rest = target.partition(":")
    return bool(rest) and kind in {
        "page",
        "dataset",
        "run",
        "model",
        "project",
        "engine",
        "status",
        "modality",
    }


def _href_of(target: str) -> str:
    kind, _, rest = target.partition(":")
    if kind == "page":
        return PREFIX if rest == "workstation" else f"{PREFIX}/{rest}"
    if kind == "dataset":
        return f"{PREFIX}/datasets/{rest}"
    if kind == "run":
        return f"{PREFIX}/runs/{rest}"
    if kind == "model":
        return f"{PREFIX}/models/{rest}/card"
    if kind == "project":
        return f"{PREFIX}/runs?project_id={rest}"
    if kind == "engine":
        return f"{PREFIX}/runs?kind={rest}"
    if kind == "status":
        return f"{PREFIX}/runs?status={rest}"
    if kind == "modality":
        return f"{PREFIX}/datasets?modality={rest}"
    return PREFIX


def _bench(
    session: SessionDependency,
    settings: Settings,
    visible: Any,  # noqa: ANN401
) -> shell.Bench:
    return shell.bench(
        session,
        visible,
        datasets.stored_bytes(session),
        settings.storage_quota_bytes,
        settings.rate_limit_per_minute,
    )


@router.get("/panels/activity", response_class=HTMLResponse)
def activity_panel(
    request: Request,
    session: SessionDependency,
    settings: SettingsDependency,
    viewer: Viewer,
) -> HTMLResponse:
    """On its own, so it can be refreshed."""
    return _page(
        request,
        "panels/activity.html",
        viewer,
        settings,
        bench=_bench(session, settings, viewer.visible_projects()),
    )


@router.get("/panels/inspector", response_class=HTMLResponse)
def inspector_panel(
    request: Request,
    session: SessionDependency,
    settings: SettingsDependency,
    viewer: Viewer,
    target: Annotated[str, Query(max_length=200)] = "",
) -> HTMLResponse:
    return _page(
        request,
        "panels/inspector.html",
        viewer,
        settings,
        inspection=_inspection(session, settings, viewer, target),
        target=target,
    )


def _inspection(
    session: SessionDependency,
    settings: Settings,
    viewer: Principal,
    target: str,
) -> shell.Inspection | None:
    kind, _, rest = target.partition(":")
    if kind == "dataset" and rest:
        return shell.inspect_dataset(datasets.get_dataset(session, rest))
    if kind == "run" and rest:
        try:
            identifier = UUID(rest)
        except ValueError:
            return None
        run = experiments.get_run(session, identifier)
        viewer.require(run.project_id)
        return shell.inspect_run(run, projects.get_project(session, run.project_id).name)
    if kind == "engine" and rest in ENGINES:
        counts = dict(queries.runs_by_kind(session, viewer.visible_projects()))
        return shell.inspect_engine(rest, counts.get(rest, 0))
    if kind == "model" and rest:
        try:
            identifier = UUID(rest)
        except ValueError:
            return None
        model = experiments.get_model(session, identifier)
        run = experiments.get_run(session, model.run_id)
        viewer.require(run.project_id)
        return shell.inspect_run(run, projects.get_project(session, run.project_id).name)
    return None


@router.get("/palette.json")
def palette(
    session: SessionDependency,
    viewer: Viewer,
) -> dict[str, Any]:
    """Everything this key can open."""
    return {"entries": shell.palette(session, viewer.visible_projects(), viewer.is_admin)}


# --- Overview --------------------------------------------------------------------------------


@router.get("/overview", response_class=HTMLResponse)
def overview(
    request: Request,
    session: SessionDependency,
    settings: SettingsDependency,
    viewer: Viewer,
) -> HTMLResponse:
    visible = viewer.visible_projects()
    counts = queries.totals(session, visible)
    used = datasets.stored_bytes(session)
    quota = settings.storage_quota_bytes
    recent = queries.recent_runs(session, visible)
    figures: list[Chart] = [
        column_chart(
            "Runs submitted per day",
            [(day[5:], float(count)) for day, count in queries.runs_per_day(session, visible)],
            label_column="Day",
            value_column="Runs",
            label_every=2,
        ),
        bar_chart(
            "Runs by engine",
            [(kind, float(count)) for kind, count in queries.runs_by_kind(session, visible)],
            digits=0,
            label_column="Engine",
            value_column="Runs",
        ),
        bar_chart(
            "Datasets by modality",
            [(name, float(count)) for name, count in queries.datasets_by_modality(session)],
            digits=0,
            label_column="Modality",
            value_column="Datasets",
        ),
    ]
    if quota:
        figures.append(
            meter(
                "Storage",
                used / quota,
                f"{_bytes(used)} of {_bytes(quota)} used by registered datasets",
                note="Content shared between versions is counted once.",
            )
        )
    status_tiles = [
        Tile(
            status.capitalize(),
            f"{counts.runs_by_status.get(status, 0):,}",
            "runs",
            status="good" if status == "succeeded" else "critical" if status == "failed" else "",
        )
        for status in queries.RUN_STATUSES
    ]
    return _page(
        request,
        "overview.html",
        viewer,
        settings,
        counts=counts,
        status_tiles=status_tiles,
        figures=figures,
        recent_runs=recent,
        ingestion=queries.recent_ingestion_jobs(session),
        activity=queries.recent_activity(session),
        storage_used=_bytes(used),
        storage_quota=_bytes(quota) if quota else "no ceiling",
    )


def _bytes(count: int) -> str:
    size = float(count)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if size < 1024 or unit == "TiB":
            return f"{size:,.0f} {unit}" if unit == "B" else f"{size:,.1f} {unit}"
        size /= 1024
    return f"{size:,.1f} TiB"


# --- Datasets --------------------------------------------------------------------------------


@router.get("/datasets", response_class=HTMLResponse)
def dataset_list(
    request: Request,
    session: SessionDependency,
    settings: SettingsDependency,
    viewer: Viewer,
    search: str = "",
    modality: str = "",
    organism: str = "",
    page: Annotated[int, Query(ge=1, le=1000)] = 1,
) -> HTMLResponse:
    chosen = modality if modality in {item.value for item in Modality} else ""
    found, total = datasets.list_datasets(
        session,
        search=search or None,
        modality=Modality(chosen) if chosen else None,
        organism=organism or None,
        limit=_PAGE_SIZE,
        offset=(page - 1) * _PAGE_SIZE,
    )
    cards = [
        {
            "dataset": dataset,
            "version": dataset.versions[-1] if dataset.versions else None,
            "versions": len(dataset.versions),
        }
        for dataset in found
    ]
    return _page(
        request,
        "datasets.html",
        viewer,
        settings,
        cards=cards,
        total=total,
        page=page,
        pages=max(1, (total + _PAGE_SIZE - 1) // _PAGE_SIZE),
        search=search,
        modality=chosen,
        organism=organism,
        modalities=[item.value for item in Modality],
    )


@router.get("/datasets/{slug}", response_class=HTMLResponse)
def dataset_detail(
    slug: str,
    request: Request,
    session: SessionDependency,
    settings: SettingsDependency,
    viewer: Viewer,
) -> HTMLResponse:
    dataset = datasets.get_dataset(session, slug)
    note_read(session, settings, "dataset.read", dataset, slug=slug)
    versions = list(reversed(dataset.versions))
    runs = queries.runs_for_versions(
        session, [version.id for version in dataset.versions], viewer.visible_projects()
    )
    newest = versions[0] if versions else None
    figures: list[Chart] = []
    if newest is not None:
        counts = {
            key: value
            for key, value in newest.summary.items()
            if isinstance(value, int) and not isinstance(value, bool)
        }
        if counts:
            figures.append(
                bar_chart(
                    "What the registry measured in the newest version",
                    [(key.replace("_", " "), float(value)) for key, value in counts.items()],
                    digits=0,
                    label_column="Measure",
                    value_column="Count",
                )
            )
    return _page(
        request,
        "dataset.html",
        viewer,
        settings,
        dataset=dataset,
        versions=versions,
        newest=newest,
        runs=runs,
        figures=figures,
        bytes_of=_bytes,
    )


# --- Runs -------------------------------------------------------------------------------------


@router.get("/runs", response_class=HTMLResponse)
def run_list(
    request: Request,
    session: SessionDependency,
    settings: SettingsDependency,
    viewer: Viewer,
    status: str = "",
    kind: str = "",
    project_id: str = "",
    page: Annotated[int, Query(ge=1, le=1000)] = 1,
) -> HTMLResponse:
    chosen_project: UUID | None = None
    if project_id:
        try:
            chosen_project = UUID(project_id)
        except ValueError:
            chosen_project = None
        if chosen_project is not None:
            viewer.require(chosen_project)
    found, total = experiments.list_runs(
        session,
        project_id=chosen_project,
        status=status if status in queries.RUN_STATUSES else None,  # type: ignore[arg-type]
        limit=_PAGE_SIZE,
        offset=(page - 1) * _PAGE_SIZE,
        project_ids=viewer.visible_projects(),
    )
    if kind:
        found = [run for run in found if run.kind == kind]
    visible, _ = projects.list_projects(session, 100, 0, project_ids=viewer.visible_projects())
    return _page(
        request,
        "runs.html",
        viewer,
        settings,
        runs=found,
        total=total,
        page=page,
        pages=max(1, (total + _PAGE_SIZE - 1) // _PAGE_SIZE),
        status=status,
        kind=kind,
        project_id=project_id,
        statuses=queries.RUN_STATUSES,
        kinds=sorted(ENGINES),
        projects=visible,
        models=queries.models_of_runs(session, [run.id for run in found]),
    )


@router.get("/runs/{run_id}", response_class=HTMLResponse)
def run_detail(
    run_id: UUID,
    request: Request,
    session: SessionDependency,
    settings: SettingsDependency,
    viewer: Viewer,
) -> HTMLResponse:
    run = experiments.get_run(session, run_id)
    viewer.require(run.project_id)
    sections: Sequence[Section] = []
    drawings: Sequence[figure_pages.DrawnFigure] = []
    if run.status == "succeeded" and run.result:
        note_read(session, settings, "run.results_read", run)
        sections = panels.sections_for(run.kind, run.result)
        drawings = figure_pages.drawn_for(run.kind, run.result)
    engine = ENGINES.get(run.kind)
    return _page(
        request,
        "run.html",
        viewer,
        settings,
        run=run,
        project=projects.get_project(session, run.project_id),
        dataset=run.dataset_version.dataset,
        version=run.dataset_version,
        sections=sections,
        drawings=drawings,
        engine=engine,
        config_rows=_flatten(run.config),
        provenance=run.provenance or {},
        packages=(run.provenance or {}).get("environment", {}).get("packages", {}),
    )


@router.get("/runs/{run_id}/figures/{key}.csv", response_class=Response)
def run_figure_numbers(
    run_id: UUID,
    key: str,
    session: SessionDependency,
    settings: SettingsDependency,
    viewer: Viewer,
) -> Response:
    """A figure's numbers as CSV."""
    run = experiments.get_run(session, run_id)
    viewer.require(run.project_id)
    figure = figure_pages.figure_named(run.kind, run.result or {}, key)
    if figure is None:
        raise NotFoundError("This run has no figure by that name.")
    note_read(session, settings, "run.results_read", run)
    return Response(
        figure_pages.as_csv(figure.spec),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{run.kind}-{key}.csv"'},
    )


def _flatten(data: Mapping[str, Any], prefix: str = "") -> list[tuple[str, str]]:
    """Nested config as table rows."""
    rows: list[tuple[str, str]] = []
    for key, value in data.items():
        name = f"{prefix}{key}"
        if isinstance(value, Mapping):
            rows += _flatten(value, f"{name}.")
        elif isinstance(value, list):
            rows.append((name, ", ".join(str(item) for item in value) or "none"))
        else:
            rows.append((name, "not set" if value is None else str(value)))
    return rows


@router.get("/runs/{run_id}/report", response_class=HTMLResponse)
def run_report(
    run_id: UUID,
    request: Request,
    session: SessionDependency,
    store: StoreDependency,
    settings: SettingsDependency,
    viewer: Viewer,
) -> HTMLResponse:
    run = experiments.get_run(session, run_id)
    viewer.require(run.project_id)
    finished = experiments.get_finished_run(session, run_id)
    if finished.report_key is None:
        raise StorageError("This run has no stored report")
    note_read(session, settings, "run.report_read", finished)
    text = store.verified_path(finished.report_key).read_bytes().decode()
    return _page(
        request,
        "document.html",
        viewer,
        settings,
        title="Analysis report",
        subtitle=f"{run.kind}, run {run.id}",
        body=markup.render(text),
        contents=markup.headings(text),
        download=f"/api/v1/runs/{run.id}/report",
        back=(f"{PREFIX}/runs/{run.id}", "this run"),
    )


# --- Models -------------------------------------------------------------------------------------


@router.get("/models", response_class=HTMLResponse)
def model_list(
    request: Request,
    session: SessionDependency,
    settings: SettingsDependency,
    viewer: Viewer,
    page: Annotated[int, Query(ge=1, le=1000)] = 1,
) -> HTMLResponse:
    runs, total = experiments.list_runs(
        session,
        limit=200,
        offset=0,
        project_ids=viewer.visible_projects(),
    )
    by_run = queries.models_of_runs(session, [run.id for run in runs])
    rows = [
        {"model": model, "run": run}
        for run in runs
        for model in sorted(
            by_run.get(run.id, []), key=lambda item: (not item.is_primary, item.name)
        )
    ]
    return _page(request, "models.html", viewer, settings, rows=rows, total=len(rows), runs=total)


@router.get("/models/{model_id}/card", response_class=HTMLResponse)
def model_card(
    model_id: UUID,
    request: Request,
    session: SessionDependency,
    settings: SettingsDependency,
    viewer: Viewer,
) -> HTMLResponse:
    model = experiments.get_model(session, model_id)
    run = experiments.get_run(session, model.run_id)
    viewer.require(run.project_id)
    note_read(session, settings, "model.card_read", model)
    text = experiments.model_card(session, model_id)
    return _page(
        request,
        "document.html",
        viewer,
        settings,
        title="Model card",
        subtitle=f"{model.name}, from run {run.id}",
        body=markup.render(text),
        contents=markup.headings(text),
        download=f"/api/v1/models/{model.id}/card",
        back=(f"{PREFIX}/runs/{run.id}", "the run that produced it"),
    )


# --- Comparison, projects, engines, system, keys ------------------------------------------------


@router.get("/compare", response_class=HTMLResponse)
def compare(
    request: Request,
    session: SessionDependency,
    settings: SettingsDependency,
    viewer: Viewer,
    run_id: Annotated[list[UUID], Query(max_length=10)] = [],  # noqa: B006 - FastAPI reads the default
) -> HTMLResponse:
    chosen = list(dict.fromkeys(run_id))
    comparison: dict[str, Any] | None = None
    runs: list[AnalysisRun] = []
    figures: list[Chart] = []
    if len(chosen) >= 2:
        for identifier in chosen:
            viewer.require(experiments.get_run(session, identifier).project_id)
        comparison = experiments.compare_runs(session, chosen)
        runs = [experiments.get_run(session, identifier) for identifier in chosen]
        scores = [
            (f"{str(run.id)[:8]} {name}", float(metrics.get("auroc") or metrics.get("mean") or 0.0))
            for run in runs
            for name, metrics in sorted(
                ((model.name, model.metrics) for model in run.models), key=lambda item: item[0]
            )
        ]
        if any(value for _, value in scores):
            figures.append(
                bar_chart(
                    "Held-out score of every model in the compared runs",
                    scores,
                    label_column="Run and model",
                    value_column="AUROC or mean score",
                    note="Runs of one kind only, so the scores mean the same thing.",
                )
            )
    available, _ = experiments.list_runs(
        session, status="succeeded", limit=100, offset=0, project_ids=viewer.visible_projects()
    )
    return _page(
        request,
        "compare.html",
        viewer,
        settings,
        comparison=comparison,
        runs=runs,
        chosen=[str(item) for item in chosen],
        available=available,
        figures=figures,
        config_rows=_flatten(comparison["config_differences"]) if comparison else [],
    )


@router.get("/projects", response_class=HTMLResponse)
def project_list(
    request: Request,
    session: SessionDependency,
    settings: SettingsDependency,
    viewer: Viewer,
) -> HTMLResponse:
    visible, total = projects.list_projects(session, 100, 0, project_ids=viewer.visible_projects())
    counts = {
        project.id: experiments.list_runs(
            session, project_id=project.id, limit=1, offset=0, project_ids=viewer.visible_projects()
        )[1]
        for project in visible
    }
    return _page(
        request, "projects.html", viewer, settings, projects=visible, total=total, counts=counts
    )


@router.get("/engines", response_class=HTMLResponse)
def engine_list(request: Request, settings: SettingsDependency, viewer: Viewer) -> HTMLResponse:
    entries = [
        {
            "kind": engine.kind,
            "modality": engine.modality,
            "fields": [
                {
                    "name": name,
                    "type": field.get("type", "") or "one of several",
                    "default": field.get("default", "required"),
                    "description": field.get("description", ""),
                }
                for name, field in sorted(
                    engine.config_type.model_json_schema().get("properties", {}).items()
                )
            ],
        }
        for engine in sorted(ENGINES.values(), key=lambda item: item.kind)
    ]
    return _page(request, "engines.html", viewer, settings, engines=entries)


@router.get("/system", response_class=HTMLResponse)
def system(
    request: Request,
    session: SessionDependency,
    settings: SettingsDependency,
    viewer: Viewer,
) -> HTMLResponse:
    used = datasets.stored_bytes(session)
    quota = settings.storage_quota_bytes
    total_keys, usable_keys = queries.active_keys(session) if viewer.is_admin else (0, 0)
    return _page(
        request,
        "system.html",
        viewer,
        settings,
        compute=inspect_compute(settings.enable_gpu),
        storage_used=_bytes(used),
        storage_quota=_bytes(quota) if quota else "no ceiling",
        storage_meter=meter(
            "Storage",
            (used / quota) if quota else 0.0,
            f"{_bytes(used)} of {_bytes(quota) if quota else 'an unlimited store'}",
        ),
        rate_limit=settings.rate_limit_per_minute,
        burst=settings.rate_limit_burst,
        audit_reads=settings.audit_reads,
        total_keys=total_keys,
        usable_keys=usable_keys,
    )


@router.get("/keys", response_class=HTMLResponse)
def key_list(
    request: Request,
    session: SessionDependency,
    settings: SettingsDependency,
    viewer: AdminViewer,
) -> HTMLResponse:
    keys = accounts.list_keys(session)
    grants = {key.id: accounts.granted_projects(session, key) for key in keys}
    names = {
        project.id: project.name
        for project in projects.list_projects(session, 200, 0, project_ids=None)[0]
    }
    return _page(
        request,
        "keys.html",
        viewer,
        settings,
        keys=keys,
        grants=grants,
        project_names=names,
        now=datetime.now(UTC),
    )


# --- Error pages ---------------------------------------------------------------------------------


def error_page(
    request: Request, settings: Settings, heading: str, message: str, status: int
) -> HTMLResponse:
    """HTML instead of a JSON error."""
    response = _page(
        request, "error.html", None, settings, heading=heading, message=message, status=status
    )
    response.status_code = status
    return response
