"""The workstation: explorer tree, inspector and activity panel.

It all comes from the same services as the pages, so a key only sees its own projects.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from apps.dashboard import queries
from nexus.datasets.manifest import Modality
from nexus.datasets.models import Dataset, DatasetVersion
from nexus.engines.registry import ENGINES
from nexus.experiments.models import AnalysisRun, ModelRecord
from nexus.projects.models import Project

PREFIX = "/dashboard"

# Engine kinds grouped for the tree. `engine_families` catches any kind missing from this list.
FAMILIES: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    (
        "biomarkers",
        "Biomarker discovery",
        ("biomarker_discovery", "biomarker_external_validation"),
    ),
    (
        "proteins",
        "Protein intelligence",
        ("protein_sequence_analysis", "protein_structure_comparison", "protein_database_search"),
    ),
    (
        "compounds",
        "Drug discovery",
        ("compound_profile", "compound_activity", "compound_activity_validation"),
    ),
    ("imaging", "Medical imaging", ("image_morphometry",)),
    ("microbiome", "Microbiome intelligence", ("microbiome_profile",)),
    ("literature", "Research intelligence", ("literature_profile",)),
)

# The icons are one glyph each, drawn as text. They mark a kind of thing in the tree; the label
# beside each one carries the meaning, so a reader who sees no glyph loses nothing.
ICONS = {
    "root": "◆",
    "project": "▣",
    "experiments": "⚗",
    "run": "▸",
    "status": "◷",
    "recent": "↻",
    "datasets": "▦",
    "dataset": "▤",
    "modality": "▥",
    "models": "◈",
    "model": "◇",
    "engine": "⚙",
    "family": "⚛",
    "literature": "¶",
    "graph": "⌗",
    "page": "□",
    "missing": "⊘",
}


@dataclass
class Node:
    key: str
    label: str
    icon: str = "page"
    href: str = ""
    target: str = ""
    count: int | None = None
    note: str = ""
    status: str = ""
    children: list[Node] = field(default_factory=list)
    open: bool = False
    available: bool = True
    container: bool = False

    @property
    def leaf(self) -> bool:
        return not self.children


@dataclass(frozen=True)
class Property:
    label: str
    value: str
    kind: str = "text"  # text | code | link | status
    # What the line means, where a reader cannot be expected to know. Shown on hover and as the
    # accessible description, never as a guess: a key with no entry in GLOSSARY carries none.
    help: str = ""


@dataclass(frozen=True)
class Group:
    title: str
    rows: Sequence[Property]
    note: str = ""
    # A long group opens on demand: a reader looking for the dataset an analysis ran on should
    # not have to scroll past forty configuration keys to find it.
    open: bool = True


# What a configuration key means, for the keys a reader meets most. A key with no entry here
# shows no explanation rather than a guessed one.
GLOSSARY: dict[str, str] = {
    "allow_missing_features": "Fill features this cohort lacks with the training median.",
    "allow_shared_subjects": "Score a cohort that shares participants with the training set.",
    "additional_groups": "Further group labels, which turn the two-group test into a one-way test.",
    "clustering": "How compounds are grouped: Butina, single linkage or average linkage.",
    "design": "paired tests each subject against itself; independent treats the groups as "
    "separate populations.",
    "false_discovery_rate": "The share of significant findings allowed to be false.",
    "feature_space": "feature keeps the platform's own identifiers; gene_symbol collapses the "
    "matrix onto genes so another platform can be compared with it.",
    "inside_domain_above": "Similarity to the nearest training compound counted as inside the "
    "applicability domain.",
    "label_column": "The column read as the outcome.",
    "model_covariates": "Covariates given to the model as features as well as adjusted for.",
    "min_samples_per_group": "The smallest group the engine will analyse.",
    "negative_class": "The label counted as the negative outcome.",
    "pairing": "sequence pairs residues by alignment; structure maximises the TM-score.",
    "permutations": "How many label shuffles the significance of a separation is measured against.",
    "pixel_size_um": "Micrometres per pixel, used when the images themselves do not say.",
    "positive_class": "The label counted as the positive outcome.",
    "post_hoc_q": "The overall q below which pairwise follow-up tests are run at all.",
    "projection": "How a multi-plane image becomes one plane: maximum, mean or a named plane.",
    "random_state": "The seed, so the same data gives the same answer.",
    "segmentation_channel": "The channel objects are found in; the others are measured in place.",
    "standardise": "Clean salts, charges and tautomers before anything is measured.",
    "subject_column": "The column naming the person or animal a sample came from, so repeated "
    "samples are not counted as independent.",
    "test_size": "The share of samples held out of fitting entirely.",
    "tune": "Choose hyperparameters inside each fold rather than once over everything.",
}


def explorer(session: Session, project_ids: Collection[UUID] | None, is_admin: bool) -> list[Node]:
    visible_projects = _projects(session, project_ids)
    runs_by_kind = dict(queries.runs_by_kind(session, project_ids))
    by_modality = dict(queries.datasets_by_modality(session))
    totals = queries.totals(session, project_ids)
    return [
        Node(
            key="research",
            label="Research",
            icon="root",
            open=True,
            children=[
                _projects_node(session, visible_projects, project_ids),
                _experiments_node(session, totals, project_ids),
                _datasets_node(session, by_modality),
                _models_node(session, project_ids, totals.models),
            ],
        ),
        Node(
            key="engines",
            label="Engines",
            icon="root",
            open=True,
            children=engine_families(runs_by_kind),
        ),
        Node(
            key="resources",
            label="Resources",
            icon="root",
            open=True,
            children=_resources(session, runs_by_kind, is_admin),
        ),
    ]


def _projects(session: Session, project_ids: Collection[UUID] | None) -> Sequence[Project]:
    query = select(Project).order_by(Project.name)
    if project_ids is not None:
        query = query.where(Project.id.in_(project_ids))
    return list(session.scalars(query).all())


def _projects_node(
    session: Session, visible: Sequence[Project], project_ids: Collection[UUID] | None
) -> Node:
    counts = {
        project.id: len(
            session.scalars(
                select(AnalysisRun.id).where(AnalysisRun.project_id == project.id)
            ).all()
        )
        for project in visible
    }
    children = [
        Node(
            key=f"project:{project.id}",
            label=project.name,
            icon="project",
            href=f"{PREFIX}/runs?project_id={project.id}",
            target=f"project:{project.id}",
            count=counts.get(project.id),
            note="runs",
        )
        for project in visible
    ]
    return Node(
        key="projects",
        container=True,
        label="Research projects",
        icon="project",
        href=f"{PREFIX}/projects",
        target="page:projects",
        count=len(visible),
        children=children,
        open=True,
    )


def _experiments_node(
    session: Session, totals: queries.Totals, project_ids: Collection[UUID] | None
) -> Node:
    children = [
        Node(
            key=f"status:{status}",
            label=status.capitalize(),
            icon="status",
            href=f"{PREFIX}/runs?status={status}",
            target=f"status:{status}",
            count=totals.runs_by_status.get(status, 0),
            note="runs",
            status=status,
        )
        for status in queries.RUN_STATUSES
    ]
    recent = queries.recent_runs(session, project_ids, limit=8)
    children.append(
        Node(
            key="recent-runs",
            label="Most recent",
            icon="recent",
            children=[
                Node(
                    key=f"run:{run.id}",
                    label=f"{run.kind.replace('_', ' ')} · {str(run.id)[:8]}",
                    icon="run",
                    href=f"{PREFIX}/runs/{run.id}",
                    target=f"run:{run.id}",
                    status=run.status,
                )
                for run in recent
            ],
        )
    )
    return Node(
        key="experiments",
        container=True,
        label="Experiments",
        icon="experiments",
        href=f"{PREFIX}/runs",
        target="page:runs",
        count=totals.runs,
        children=children,
    )


def _datasets_node(session: Session, by_modality: dict[str, int]) -> Node:
    known = [item.value for item in Modality]
    children: list[Node] = []
    for modality in known:
        count = by_modality.get(modality, 0)
        if not count:
            continue
        found = list(
            session.scalars(
                select(Dataset)
                .where(Dataset.modality == modality)
                .order_by(Dataset.name)
                .options(selectinload(Dataset.versions))
            ).all()
        )
        children.append(
            Node(
                key=f"modality:{modality}",
                label=modality.replace("_", " ").capitalize(),
                icon="modality",
                href=f"{PREFIX}/datasets?modality={modality}",
                target=f"modality:{modality}",
                count=count,
                children=[
                    Node(
                        key=f"dataset:{dataset.slug}",
                        label=dataset.name,
                        icon="dataset",
                        href=f"{PREFIX}/datasets/{dataset.slug}",
                        target=f"dataset:{dataset.slug}",
                        count=len(dataset.versions),
                        note="versions",
                    )
                    for dataset in found
                ],
            )
        )
    return Node(
        key="datasets",
        container=True,
        label="Data observatory",
        icon="datasets",
        href=f"{PREFIX}/datasets",
        target="page:datasets",
        count=sum(by_modality.values()),
        children=children,
        open=True,
    )


def _models_node(session: Session, project_ids: Collection[UUID] | None, total: int) -> Node:
    runs = select(AnalysisRun.id)
    if project_ids is not None:
        runs = runs.where(AnalysisRun.project_id.in_(project_ids))
    models = list(
        session.scalars(
            select(ModelRecord)
            .where(ModelRecord.run_id.in_(runs))
            .order_by(ModelRecord.created_at.desc())
            .limit(40)
        ).all()
    )
    return Node(
        key="models",
        container=True,
        label="Models",
        icon="models",
        href=f"{PREFIX}/models",
        target="page:models",
        count=total,
        children=[
            Node(
                key=f"model:{model.id}",
                label=f"{model.name} · {str(model.run_id)[:8]}",
                icon="model",
                href=f"{PREFIX}/models/{model.id}/card",
                target=f"model:{model.id}",
            )
            for model in models
        ],
    )


def engine_families(runs_by_kind: dict[str, int]) -> list[Node]:
    """With run counts."""
    named = {kind for _, _, kinds in FAMILIES for kind in kinds}
    families = list(FAMILIES) + [
        (kind, kind.replace("_", " ").capitalize(), (kind,))
        for kind in sorted(ENGINES)
        if kind not in named
    ]
    nodes: list[Node] = []
    for key, label, kinds in families:
        present = [kind for kind in kinds if kind in ENGINES]
        if not present:
            continue
        nodes.append(
            Node(
                key=f"family:{key}",
                label=label,
                icon="family",
                count=sum(runs_by_kind.get(kind, 0) for kind in present),
                note="runs",
                children=[
                    Node(
                        key=f"engine:{kind}",
                        label=kind.replace("_", " ").capitalize(),
                        icon="engine",
                        href=f"{PREFIX}/runs?kind={kind}",
                        target=f"engine:{kind}",
                        count=runs_by_kind.get(kind, 0),
                        note="runs",
                    )
                    for kind in present
                ],
            )
        )
    return nodes


def _resources(session: Session, runs_by_kind: dict[str, int], is_admin: bool) -> list[Node]:
    literature = runs_by_kind.get("literature_profile", 0)
    children = [
        Node(
            key="literature",
            label="Literature",
            icon="literature",
            href=f"{PREFIX}/runs?kind=literature_profile",
            target="engine:literature_profile",
            count=literature,
            note="profiles",
        ),
        Node(
            key="knowledge-graph",
            label="Knowledge graph",
            icon="missing",
            target="page:knowledge-graph",
            href=f"{PREFIX}/knowledge-graph",
            note="not in this installation",
            available=False,
        ),
        Node(
            key="engine-reference",
            label="Engine reference",
            icon="page",
            href=f"{PREFIX}/engines",
            target="page:engines",
        ),
        Node(
            key="system",
            label="System",
            icon="page",
            href=f"{PREFIX}/system",
            target="page:system",
        ),
    ]
    if is_admin:
        children.append(
            Node(
                key="keys",
                label="API keys",
                icon="page",
                href=f"{PREFIX}/keys",
                target="page:keys",
            )
        )
    return children


# --- The command palette ----------------------------------------------------------------------


def palette(
    session: Session, project_ids: Collection[UUID] | None, is_admin: bool
) -> list[dict[str, str]]:
    pages = (
        ("Overview", "overview", "overview"),
        ("Data observatory", "datasets", "datasets"),
        ("Experiments", "runs", "runs"),
        ("Models", "models", "models"),
        ("Research projects", "projects", "projects"),
        ("Engine reference", "engines", "engines"),
        ("System", "system", "system"),
        ("Compare runs", "compare", "compare"),
    )
    entries: list[dict[str, str]] = [
        {"kind": "Page", "label": label, "href": f"{PREFIX}/{path}", "target": f"page:{name}"}
        for label, path, name in pages
    ]
    if is_admin:
        entries.append(
            {
                "kind": "Page",
                "label": "API keys",
                "href": f"{PREFIX}/keys",
                "target": "page:keys",
            }
        )
    for dataset in session.scalars(select(Dataset).order_by(Dataset.name)).all():
        entries.append(
            {
                "kind": "Dataset",
                "label": dataset.name,
                "detail": f"{dataset.modality} · {dataset.slug}",
                "href": f"{PREFIX}/datasets/{dataset.slug}",
                "target": f"dataset:{dataset.slug}",
            }
        )
    for project in _projects(session, project_ids):
        entries.append(
            {
                "kind": "Project",
                "label": project.name,
                "href": f"{PREFIX}/runs?project_id={project.id}",
                "target": f"project:{project.id}",
            }
        )
    for run in queries.recent_runs(session, project_ids, limit=40):
        entries.append(
            {
                "kind": "Run",
                "label": f"{run.kind.replace('_', ' ')} · {str(run.id)[:8]}",
                "detail": run.status,
                "href": f"{PREFIX}/runs/{run.id}",
                "target": f"run:{run.id}",
            }
        )
    for model, fitted_by in queries.recent_models(session, project_ids, limit=40):
        entries.append(
            {
                "kind": "Model",
                "label": model.name,
                "detail": fitted_by.replace("_", " "),
                "href": f"{PREFIX}/models/{model.id}",
                "target": f"model:{model.id}",
            }
        )
    for kind in sorted(ENGINES):
        entries.append(
            {
                "kind": "Engine",
                "label": kind.replace("_", " ").capitalize(),
                "href": f"{PREFIX}/runs?kind={kind}",
                "target": f"engine:{kind}",
            }
        )
    return entries


# --- The inspector ----------------------------------------------------------------------------


@dataclass(frozen=True)
class Inspection:
    title: str
    subtitle: str
    kind: str
    groups: Sequence[Group]
    actions: Sequence[tuple[str, str]] = ()


def _moment(value: datetime | None) -> str:
    if value is None:
        return "—"
    if value.tzinfo is None:
        value = value.replace(tzinfo=UTC)
    return value.astimezone(UTC).strftime("%Y-%m-%d %H:%M UTC")


def _size(count: int | None) -> str:
    if count is None:
        return "—"
    size = float(count)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if size < 1024 or unit == "TiB":
            return f"{size:,.0f} {unit}" if unit == "B" else f"{size:,.1f} {unit}"
        size /= 1024
    return f"{size:,.1f} TiB"


def inspect_dataset(dataset: Dataset) -> Inspection:
    newest = dataset.versions[-1] if dataset.versions else None
    identity = [
        Property("Name", dataset.name),
        Property("Identifier", dataset.slug, "code"),
        Property("Modality", str(dataset.modality)),
        Property("Organism", dataset.organism or "not stated"),
        Property("Versions", f"{len(dataset.versions)}"),
        Property("Registered", _moment(dataset.created_at)),
    ]
    groups = [Group("Dataset", identity)]
    if newest is not None:
        measured = [
            Property(key.replace("_", " ").capitalize(), f"{value:,}")
            for key, value in newest.summary.items()
            if isinstance(value, int) and not isinstance(value, bool)
        ]
        groups.append(
            Group(
                f"Version {newest.version}",
                [
                    Property("Created", _moment(newest.created_at)),
                    Property("Files", f"{len(newest.files):,}"),
                    Property("Stored bytes", _size(sum(item.size_bytes for item in newest.files))),
                    Property("Content", f"{newest.content_sha256[:16]}…", "code"),
                    Property("Pipeline", newest.pipeline_version),
                    *measured,
                ],
                note="What the registry measured when this version was promoted.",
            )
        )
        issues = list(newest.issues or [])
        groups.append(
            Group(
                "Validation",
                [Property("Issues", f"{len(issues)}")]
                + [
                    Property(
                        str(issue.get("severity", "note")),
                        str(issue.get("message", issue)),
                    )
                    for issue in issues[:8]
                ],
                note="" if issues else "Validation found nothing to report on this version.",
            )
        )
        manifest = newest.manifest or {}
        source = manifest.get("source", {}) or {}
        access = manifest.get("access", {}) or {}
        groups.append(
            Group(
                "Provenance and terms",
                [
                    Property("Repository", str(source.get("repository", "—"))),
                    Property("Accession", str(source.get("accession") or "—")),
                    Property("Retrieved", str(source.get("retrieved_at") or "—")),
                    Property("Classification", str(access.get("classification", "—"))),
                    Property(
                        "Controlled access",
                        "yes" if access.get("controlled_access") else "no",
                    ),
                    Property("Terms", str(access.get("license_or_terms", "—"))),
                ],
                note="Taken from the manifest the data was registered with.",
            )
        )
    return Inspection(
        title=dataset.name,
        subtitle=f"{dataset.modality} dataset",
        kind="Dataset",
        groups=groups,
        actions=(
            (f"{PREFIX}/datasets/{dataset.slug}", "Open in the workspace"),
            (f"/api/v1/datasets/{dataset.slug}", "This dataset as JSON"),
        ),
    )


def _config_rows(config: Mapping[str, Any], prefix: str = "") -> list[Property]:
    """Includes nested keys, or a run that set `imaging.projection` looks unconfigured."""
    rows: list[Property] = []
    for key, value in sorted(config.items()):
        name = f"{prefix}{key}"
        if isinstance(value, Mapping):
            rows += _config_rows(value, f"{name}.")
        elif isinstance(value, list):
            rows.append(
                Property(
                    name,
                    ", ".join(str(item) for item in value) or "none",
                    help=GLOSSARY.get(key, ""),
                )
            )
        else:
            rows.append(
                Property(
                    name,
                    "not set" if value is None else str(value),
                    help=GLOSSARY.get(key, ""),
                )
            )
    return rows


def inspect_run(run: AnalysisRun, project_name: str) -> Inspection:
    groups = [
        Group(
            "Run",
            [
                Property("Engine", run.kind.replace("_", " ")),
                Property("Status", run.status, "status"),
                Property("Identifier", str(run.id), "code"),
                Property("Project", project_name),
                Property("Dataset", run.dataset_version.dataset.name),
                Property("Version", f"{run.dataset_version.version}"),
            ],
        ),
        Group(
            "Execution",
            [
                Property("Submitted", _moment(run.created_at)),
                Property("Started", _moment(run.started_at)),
                Property("Finished", _moment(run.finished_at)),
                Property("Stage", run.stage or "—"),
            ],
        ),
    ]
    config = _config_rows(run.config or {})
    if config:
        groups.append(
            Group(
                "Configuration",
                config,
                note="Exactly what this run was given. The same configuration on the same "
                "dataset version gives the same answer.",
                open=len(config) <= 8,
            )
        )
    if run.models:
        groups.append(
            Group(
                "Models",
                [
                    Property(
                        model.name,
                        ", ".join(
                            f"{name} {value:.3g}"
                            for name, value in sorted(model.metrics.items())
                            if isinstance(value, int | float)
                        )
                        or "no metrics",
                    )
                    for model in run.models
                ],
            )
        )
    warnings = list((run.result or {}).get("warnings", []) or [])
    if warnings:
        groups.append(Group("Warnings", [Property("•", str(item)) for item in warnings[:10]]))
    if run.status == "failed" and run.error:
        groups.append(
            Group(
                "Failure",
                [
                    Property("Code", str(run.error.get("code", "error"))),
                    Property("Message", str(run.error.get("message", ""))),
                ],
            )
        )
    actions = [(f"{PREFIX}/runs/{run.id}", "Open in the workspace")]
    if run.report_key:
        actions.append((f"{PREFIX}/runs/{run.id}/report", "Read the report"))
        actions.append((f"/api/v1/runs/{run.id}/report", "Report as Markdown"))
    return Inspection(
        title=f"{run.kind.replace('_', ' ').capitalize()} run",
        subtitle=str(run.id),
        kind="Run",
        groups=groups,
        actions=tuple(actions),
    )


def inspect_engine(kind: str, runs: int) -> Inspection:
    engine = ENGINES[kind]
    schema = engine.config_type.model_json_schema().get("properties", {})
    rows = [
        Property(
            name,
            str(field_schema.get("default", "required")),
        )
        for name, field_schema in sorted(schema.items())
    ]
    return Inspection(
        title=kind.replace("_", " ").capitalize(),
        subtitle=f"{engine.modality} engine",
        kind="Engine",
        groups=[
            Group(
                "Engine",
                [
                    Property("Kind", kind, "code"),
                    Property("Modality", str(engine.modality)),
                    Property("Runs here", f"{runs:,}"),
                ],
            ),
            Group("Options and defaults", rows[:18], note="Set in the run's configuration."),
        ],
        actions=((f"{PREFIX}/engines", "The engine reference"),),
    )


# --- The activity panel -----------------------------------------------------------------------


@dataclass(frozen=True)
class Bench:
    results: Sequence[AnalysisRun]
    jobs: Sequence[AnalysisRun]
    ingestion: Sequence[Any]
    activity: Sequence[tuple[Any, str | None]]
    metrics: Sequence[Property]
    validation: Sequence[tuple[str, str, str]]
    counts: dict[str, int]


def bench(
    session: Session,
    project_ids: Collection[UUID] | None,
    stored_bytes: int,
    quota: int,
    rate_limit: int,
) -> Bench:
    """All the tabs in one pass."""
    totals = queries.totals(session, project_ids)
    recent = queries.recent_runs(session, project_ids, limit=12)
    waiting = [run for run in recent if run.status in ("queued", "running")]
    finished = [run for run in recent if run.status in ("succeeded", "failed")]
    validation: list[tuple[str, str, str]] = []
    newest = session.scalars(
        select(DatasetVersion)
        .order_by(DatasetVersion.created_at.desc())
        .options(selectinload(DatasetVersion.dataset))
        .limit(40)
    ).all()
    for version in newest:
        for issue in version.issues or []:
            validation.append(
                (
                    f"{version.dataset.name} v{version.version}",
                    str(issue.get("severity", "note")),
                    str(issue.get("message", issue)),
                )
            )
    metrics = [
        Property("Projects", f"{totals.projects:,}"),
        Property("Datasets", f"{totals.datasets:,}"),
        Property("Dataset versions", f"{totals.dataset_versions:,}"),
        Property("Runs", f"{totals.runs:,}"),
        Property("Models", f"{totals.models:,}"),
        Property("Stored reports", f"{totals.reports:,}"),
        Property("Registered bytes", _size(stored_bytes)),
        Property("Storage ceiling", _size(quota) if quota else "no ceiling"),
        Property(
            "Rate limit",
            f"{rate_limit:,} requests a minute per key" if rate_limit else "not enforced",
        ),
    ]
    return Bench(
        results=finished,
        jobs=waiting,
        ingestion=queries.recent_ingestion_jobs(session, limit=8),
        activity=queries.recent_activity(session, limit=14),
        metrics=metrics,
        validation=validation[:30],
        counts={
            "results": len(finished),
            "jobs": len(waiting),
            "ingestion": len(queries.recent_ingestion_jobs(session, limit=8)),
            "validation": len(validation),
        },
    )
