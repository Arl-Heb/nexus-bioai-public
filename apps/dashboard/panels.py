"""Build each engine's page from its stored result.

Read results with _get: old runs may be missing keys, and one missing key shouldn't kill the page.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from math import isfinite
from typing import Any

from apps.dashboard import charts
from apps.dashboard.charts import Chart


@dataclass(frozen=True)
class Tile:
    """One number and its label."""

    label: str
    value: str
    detail: str = ""
    status: str = ""


@dataclass(frozen=True)
class Table:
    title: str
    columns: Sequence[str]
    rows: Sequence[Sequence[str]]
    note: str = ""


@dataclass(frozen=True)
class Section:
    title: str
    text: str = ""
    tiles: Sequence[Tile] = ()
    figures: Sequence[Chart] = ()
    tables: Sequence[Table] = ()
    items: Sequence[str] = field(default_factory=list)


def _get(data: Any, *path: str | int, default: Any = None) -> Any:  # noqa: ANN401
    """Default instead of raising."""
    for key in path:
        if isinstance(key, int):
            if not isinstance(data, Sequence) or isinstance(data, str) or len(data) <= key:
                return default
            data = data[key]
            continue
        if not isinstance(data, Mapping) or key not in data:
            return default
        data = data[key]
    return default if data is None else data


def _number(value: Any, digits: int = 3) -> str:  # noqa: ANN401
    """A score of exactly 1 should read 1.000, not 1."""
    if value is None or isinstance(value, bool):
        return "n/a"
    if isinstance(value, int):
        return f"{value:,}"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not isfinite(number):
        return "n/a"
    return f"{number:,.{digits}f}"


def _count(value: Any) -> str:  # noqa: ANN401
    try:
        return f"{int(value):,}"
    except (TypeError, ValueError):
        return "n/a"


_METRIC_LABELS = {
    "r2": "R\u00b2",
    "rmse": "RMSE",
    "mae": "MAE",
    "auroc": "AUROC",
    "auprc": "AUPRC",
    "accuracy": "accuracy",
    "pearson": "Pearson r",
    "spearman": "Spearman rho",
}


def _metric_label(name: object) -> str:
    """For people, not the code's name."""
    text = str(name or "").strip()
    if not text:
        return ""
    return _METRIC_LABELS.get(text.lower(), text.replace("_", " "))


def _rows(data: object) -> list[Mapping[str, Any]]:
    """Skips anything that isn't a dict."""
    if not isinstance(data, Sequence) or isinstance(data, str):
        return []
    return [item for item in data if isinstance(item, Mapping)]


def _notes(result: Mapping[str, Any]) -> list[Section]:
    sections = []
    warnings = [str(item) for item in result.get("warnings") or []]
    limitations = [str(item) for item in result.get("limitations") or []]
    methods = [str(item) for item in result.get("methods") or []]
    if warnings:
        sections.append(
            Section("Warnings", "The engine raised these about this run itself.", items=warnings)
        )
    if methods:
        sections.append(Section("Methods", items=methods))
    if limitations:
        sections.append(
            Section(
                "Limitations",
                "Carried from the engine's own report. They apply to every figure above.",
                items=limitations,
            )
        )
    return sections


# --- Biomarker discovery -------------------------------------------------------------------


def _calibration(
    metrics: Mapping[str, Any], name: str
) -> list[tuple[str, list[tuple[float, float]]]]:
    points = [
        (
            float(_get(bin_, "mean_predicted", default=0.0)),
            float(_get(bin_, "observed_fraction", default=0.0)),
        )
        for bin_ in _rows(metrics.get("calibration"))
    ]
    return [(name, points)] if points else []


def _biomarker_sections(result: Mapping[str, Any]) -> list[Section]:
    quality = _get(result, "quality", default={})
    differential = _get(result, "differential", default={})
    models = _rows(result.get("models"))
    primary_name = str(_get(result, "primary_model", default=""))
    primary = next(
        (m for m in models if m.get("name") == primary_name), models[0] if models else {}
    )
    held_out = _get(primary, "held_out", default={})

    tiles = [
        Tile(
            "Held-out AUROC",
            _number(_get(held_out, "auroc")),
            f"{primary_name or 'primary model'}, "
            f"against 0.500 for a model that always predicts the training prevalence",
        ),
        Tile(
            "Samples",
            _count(_get(quality, "sample_count")),
            f"from {_count(_get(quality, 'subject_count'))} subjects",
        ),
        Tile(
            "Features tested",
            _count(_get(differential, "tested_features") or _get(quality, "feature_count")),
            f"{_count(_get(differential, 'significant_features'))} below the false discovery "
            f"rate of {_number(_get(differential, 'false_discovery_rate'), 2)}",
        ),
        Tile(
            "Balanced accuracy",
            _number(_get(held_out, "balanced_accuracy")),
            "at the 0.5 threshold, which rarely travels to another cohort",
        ),
    ]
    aggregation = _get(result, "gene_aggregation")
    measured_on = (
        f"The matrix was collapsed onto gene symbols ({aggregation}) before anything was fitted, "
        "which is what lets another platform be compared with it. "
        if aggregation
        else ""
    )
    sections = [
        Section(
            "What this run found",
            f"{measured_on}Candidates for follow-up, not validated biomarkers. Everything below "
            "is measured on samples the models never saw during fitting.",
            tiles=tiles,
        )
    ]

    model_scores = [
        (
            str(_get(model, "name", default="?")),
            float(_get(model, "held_out", "auroc", default=0.0)),
        )
        for model in models
    ]
    figures: list[Chart] = []
    if model_scores:
        figures.append(
            charts.bar_chart(
                "Held-out AUROC by model",
                model_scores,
                reference=("no features", float(_get(result, "baseline", "auroc", default=0.5))),
                note="One colour: the bar's length is the measurement, so colouring each bar by "
                "its own value would repeat it.",
                label_column="Model",
                value_column="AUROC",
            )
        )
    features = _rows(differential.get("features"))
    volcano = [
        (float(_get(f, "log2_fold_change", default=0.0)), -charts_log10(_get(f, "q_value")))
        for f in features
        if _get(f, "log2_fold_change") is not None and _get(f, "q_value")
    ]
    if volcano:
        rate = float(_get(differential, "false_discovery_rate", default=0.05))
        # Big runs only keep the top features (decision 104), so say what the plot is missing.
        withheld = int(_get(differential, "features_in_table_only", default=0) or 0)
        drawn = (
            f"These are the {len(volcano):,} most significant of "
            f"{_count(_get(differential, 'tested_features'))} tested features; the other "
            f"{withheld:,} are in the table linked at the top of this page, so the usual cloud "
            "of unchanged features is missing from this view. "
            if withheld
            else ""
        )
        figures.append(
            charts.scatter_chart(
                "Difference against confidence, feature by feature",
                [("features", volcano)],
                x_label="log2 fold change",
                y_label="-log10 q",
                vertical_reference=0.0,
                horizontal_reference=(f"q = {rate}", -charts_log10(rate)),
                note=f"{drawn}Each point is one feature. The dashed line is the false discovery "
                "rate this run used; points above it are the features it counted as significant.",
            )
        )
    pca_coordinates = _get(result, "pca", "coordinates", default=[])
    sample_ids = [str(item) for item in _get(result, "pca", "sample_ids", default=[])]
    classes = {str(_get(s, "sample_id")): "" for s in _rows(_get(quality, "samples"))}
    groups: dict[str, list[tuple[float, float]]] = {}
    label_by_sample = _sample_classes(result)
    for index, point in enumerate(pca_coordinates or []):
        if not isinstance(point, Sequence) or len(point) < 2:
            continue
        name = sample_ids[index] if index < len(sample_ids) else ""
        label = label_by_sample.get(name, "sample")
        groups.setdefault(label, []).append((float(point[0]), float(point[1])))
    if groups:
        ratio = _get(result, "pca", "explained_variance_ratio", default=[0, 0])
        figures.append(
            charts.scatter_chart(
                "Samples in their first two principal components",
                sorted(groups.items()),
                x_label=f"PC1 ({float(ratio[0] or 0):.1%} of variance)",
                y_label=f"PC2 ({float(ratio[1] if len(ratio) > 1 else 0 or 0):.1%})",
                note="Groups differ by marker shape as well as colour. Separation here is a "
                "property of the whole matrix, not evidence that the models work.",
            )
        )
        classes.clear()
    folds = [
        float(value) for value in _get(primary, "cross_validation", "auroc_by_fold", default=[])
    ]
    if folds:
        figures.append(
            charts.column_chart(
                "Cross-validated AUROC by fold, primary model",
                [(f"fold {index + 1}", value) for index, value in enumerate(folds)],
                digits=3,
                reference=("chance", 0.5),
                note="Spread between folds is the honest measure of how stable the score is.",
                label_column="Fold",
                value_column="AUROC",
            )
        )
    calibration = _calibration(held_out, primary_name or "model")
    if calibration:
        figures.append(
            charts.line_chart(
                "Calibration of the primary model",
                calibration,
                x_label="mean predicted probability",
                y_label="observed share positive",
                diagonal=True,
                note="A model can rank samples well and still sit far from this diagonal, which "
                "is what makes a fixed threshold travel badly.",
            )
        )
    sections.append(Section("Figures", figures=figures))

    candidates = _rows(result.get("candidates"))[:20]
    if candidates:
        sections.append(
            Section(
                "Candidates",
                "Ranked by the engine. Each one still needs an independent cohort.",
                tables=[
                    Table(
                        "Top candidates",
                        (
                            "Feature",
                            "log2 fold change",
                            "Hedges' g",
                            "q",
                            "Selected in folds",
                            "Permutation importance",
                        ),
                        [
                            [
                                str(_get(item, "feature_id", default="")),
                                _number(_get(item, "log2_fold_change")),
                                _number(_get(item, "hedges_g")),
                                _number(_get(item, "q_value")),
                                f"{float(_get(item, 'selection_frequency', default=0)):.0%}",
                                _number(_get(item, "permutation_importance")),
                            ]
                            for item in candidates
                        ],
                    )
                ],
            )
        )
    return sections + _notes(result)


def _sample_classes(result: Mapping[str, Any]) -> dict[str, str]:
    """Only training or held-out; results don't store a label per sample."""
    split = _get(result, "split", default={})
    labels: dict[str, str] = {}
    for name in _get(split, "training_samples", default=[]) or []:
        labels[str(name)] = "training"
    for name in _get(split, "test_samples", default=[]) or []:
        labels[str(name)] = "held out"
    return labels


def charts_log10(value: Any) -> float:  # noqa: ANN401
    """Floored, so a p of zero still plots."""
    from math import log10

    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    return log10(max(number, 1e-300))


# --- External validation -------------------------------------------------------------------


def _external_sections(result: Mapping[str, Any]) -> list[Section]:
    external = _get(result, "external", default={})
    internal = float(_get(result, "internal_auroc", default=0.0))
    tiles = [
        Tile(
            "AUROC here",
            _number(_get(external, "auroc")),
            f"against {_number(internal)} on the cohort it was fitted on",
        ),
        Tile(
            "Balanced accuracy",
            _number(_get(external, "balanced_accuracy")),
            "at the model's own threshold",
        ),
        Tile(
            "Samples",
            _count(_get(external, "sample_count")),
            f"{_count(_get(result, 'shared_subjects'))} subjects shared with training",
        ),
        Tile(
            "Features shifted",
            _count(len(_get(result, "shifted_features", default=[]))),
            f"{_count(len(_get(result, 'absent_selected_features', default=[])))} selected "
            "features absent",
        ),
    ]
    figures = [
        charts.bar_chart(
            "The same model, two cohorts",
            [
                ("fitted cohort, held out", internal),
                ("this cohort", float(_get(external, "auroc", default=0.0))),
            ],
            reference=("chance", 0.5),
            label_column="Cohort",
            value_column="AUROC",
            note="Ranking and thresholding are separate questions: read this beside the balanced "
            "accuracy, which is what a fixed cut-off decides.",
        )
    ]
    metrics = [
        ("AUROC", "auroc"),
        ("AUPRC", "auprc"),
        ("Accuracy", "accuracy"),
        ("Balanced accuracy", "balanced_accuracy"),
        ("Recall", "recall"),
        ("Specificity", "specificity"),
    ]
    figures.append(
        charts.bar_chart(
            "Performance on this cohort",
            [(name, float(_get(external, key, default=0.0))) for name, key in metrics],
            label_column="Measure",
            value_column="Value",
        )
    )
    calibration = _calibration(external, "this cohort")
    if calibration:
        figures.append(
            charts.line_chart(
                "Calibration on this cohort",
                calibration,
                x_label="mean predicted probability",
                y_label="observed share positive",
                diagonal=True,
            )
        )
    sections = [
        Section(
            "Validation on an independent cohort",
            f"Model `{_get(result, 'model_name', default='')}` fitted on "
            f"`{_get(result, 'training_dataset', default='')}`, applied unchanged. "
            "Labels read as "
            f"{_get(result, 'labels_read_as', default='the columns the model was fitted on')}.",
            tiles=tiles,
        ),
        Section("Figures", figures=figures),
    ]
    subgroups = _rows(result.get("subgroups"))
    if subgroups:
        sections.append(_subgroup_table(subgroups))
    return sections + _notes(result)


def _subgroup_table(subgroups: Sequence[Mapping[str, Any]]) -> Section:
    return Section(
        "Subgroups",
        "Small groups, so differences between them are often chance.",
        tables=[
            Table(
                "Performance by subgroup",
                ("Subgroup", "Samples", "Positive", "AUROC", "Accuracy", "Recall", "Specificity"),
                [
                    [
                        f"{_get(item, 'column', default='')} = {_get(item, 'value', default='')}",
                        _count(_get(item, "sample_count")),
                        _count(_get(item, "positive_count")),
                        _number(_get(item, "auroc")),
                        _number(_get(item, "accuracy")),
                        _number(_get(item, "recall")),
                        _number(_get(item, "specificity")),
                    ]
                    for item in subgroups
                ],
            )
        ],
    )


# --- Microbiome ------------------------------------------------------------------------------


def _microbiome_sections(result: Mapping[str, Any]) -> list[Section]:
    separation = _get(result, "separation", default={})
    tiles = [
        Tile(
            "PERMANOVA p",
            _number(_get(separation, "p_value")),
            f"{_count(_get(separation, 'permutations'))} permutations of whole "
            f"{_get(result, 'analysis_unit', default='sample')}s",
        ),
        Tile(
            "Variance explained",
            f"{float(_get(separation, 'r_squared', default=0)):.1%}",
            "of the Bray-Curtis dissimilarity, by the grouping",
        ),
        Tile(
            "Samples",
            _count(_get(result, "sample_count")),
            f"{_count(_get(result, 'subject_count'))} subjects, "
            f"{_count(_get(result, 'excluded_samples'))} left out",
        ),
        Tile(
            "Taxa tested",
            _count(_get(result, "tested_taxa")),
            f"of {_count(_get(result, 'taxon_count'))} in the table",
        ),
    ]
    coordinates = _get(result, "ordination", "coordinates", default={}) or {}
    diversity = _rows(result.get("diversity"))
    group_of = {
        str(_get(item, "sample_id")): str(_get(item, "group", default="")) for item in diversity
    }
    groups: dict[str, list[tuple[float, float]]] = {}
    for sample, point in coordinates.items():
        if isinstance(point, Sequence) and len(point) >= 2:
            groups.setdefault(group_of.get(str(sample), "sample"), []).append(
                (float(point[0]), float(point[1]))
            )
    figures = []
    if groups:
        explained = _get(result, "ordination", "explained_fraction", default=[0, 0])
        figures.append(
            charts.scatter_chart(
                "Communities in their first two principal coordinates",
                sorted(groups.items()),
                x_label=f"PCo1 ({float(explained[0] or 0):.1%})",
                y_label=f"PCo2 ({float(explained[1] if len(explained) > 1 else 0 or 0):.1%})",
                note="Bray-Curtis dissimilarity. Groups differ by marker shape as well as colour.",
            )
        )
    comparisons = _rows(result.get("diversity_comparisons"))
    if comparisons:
        figures.append(
            charts.diverging_bar_chart(
                "Alpha diversity, first group against second",
                [
                    (
                        _metric_label(_get(item, "metric")),
                        float(_get(item, "difference", default=0.0)),
                    )
                    for item in comparisons
                ],
                digits=3,
                label_column="Metric",
                value_column="Difference",
                positive_label="higher in the first group",
                negative_label="higher in the second group",
                note="Difference of the rarefied means. The direction is in the table as words, "
                "not only in the colour.",
            )
        )
    differences = sorted(
        _rows(result.get("differences")),
        key=lambda item: abs(float(_get(item, "effect_size", default=0.0))),
        reverse=True,
    )[:15]
    if differences:
        figures.append(
            charts.diverging_bar_chart(
                "Taxa that differ most between the groups",
                [
                    (
                        str(_get(item, "taxon_id", default="")),
                        float(_get(item, "difference", default=0.0)),
                    )
                    for item in differences
                ],
                digits=2,
                label_column="Taxon",
                value_column="log2 difference",
                positive_label="higher in the first group",
                negative_label="higher in the second group",
                note="Centred log-ratio values: these are proportions, so a taxon can rise here "
                "because another fell.",
            )
        )
    grouping_tables = []
    factors = _rows(result.get("factors"))
    if factors:
        grouping_tables.append(
            Table(
                "What each further grouping adds",
                ("Grouping", "Levels", "pseudo-F", "p", "Share", "Interaction p"),
                [
                    [
                        str(_get(item, "column", default="")),
                        _count(_get(item, "levels")),
                        _number(_get(item, "pseudo_f")),
                        _number(_get(item, "p_value")),
                        _number(_get(item, "r_squared")),
                        _number(_get(item, "interaction_p_value")),
                    ]
                    for item in factors
                ],
            )
        )
    crossed = _rows(result.get("crossed_factors"))
    if crossed:
        grouping_tables.append(
            Table(
                "Two factors against each other",
                ("Pair", "Combinations", "Smallest", "pseudo-F", "p", "Share"),
                [
                    [
                        f"{_get(item, 'first', default='')} x {_get(item, 'second', default='')}",
                        f"{_count(_get(item, 'filled_cells'))} of {_count(_get(item, 'cells'))}",
                        _count(_get(item, "smallest_cell")),
                        _number(_get(item, "pseudo_f")),
                        _number(_get(item, "p_value")),
                        _number(_get(item, "r_squared")),
                    ]
                    for item in crossed
                ],
            )
        )
    drawn = _get(result, "taxon_test") == "monte_carlo"
    sections = [
        Section("What this run found", tiles=tiles),
        Section("Figures", figures=figures),
        *([Section("Other groupings", tables=grouping_tables)] if grouping_tables else []),
        Section(
            "Differential abundance",
            tables=[
                Table(
                    "Taxa by effect size",
                    (
                        "Taxon",
                        "Prevalence",
                        "log2 difference",
                        *(("Separation", "Spread over draws") if drawn else ()),
                        "Hedges' g",
                        "p",
                        "q",
                    ),
                    [
                        [
                            str(_get(item, "taxon_id", default="")),
                            f"{float(_get(item, 'prevalence', default=0)):.0%}",
                            _number(_get(item, "difference")),
                            *((_number(_get(item, "draw_spread")),) if drawn else ()),
                            _number(_get(item, "effect_size")),
                            _number(_get(item, "p_value")),
                            _number(_get(item, "q_value")),
                        ]
                        for item in differences
                    ],
                    note=(
                        "The p-value is the median over "
                        f"{_count(_get(result, 'monte_carlo_draws'))} compositions drawn from "
                        "each sample's own counts. The separation is how far apart the groups "
                        "sit in the samples' own spread, which does not grow with the cohort as "
                        "a p-value does, and the spread is how much the difference moved "
                        "between those draws."
                    )
                    if drawn
                    else "",
                )
            ],
        ),
    ]
    return sections + _notes(result)


# --- Compounds ---------------------------------------------------------------------------------


def _compound_sections(result: Mapping[str, Any]) -> list[Section]:
    descriptors = _rows(result.get("descriptors"))
    standardisation = _get(result, "standardisation", default={})
    tiles = [
        Tile(
            "Compounds",
            _count(_get(result, "compound_count")),
            f"{_count(len(_get(result, 'scaffolds', default=[])))} Bemis-Murcko scaffolds",
        ),
        Tile(
            "Pass Lipinski",
            _count(_get(result, "lipinski_passing")),
            f"{_count(_get(result, 'alerted_compounds'))} carry an interference alert",
        ),
        Tile(
            "Similarity clusters",
            _count(len(_get(result, "clusters", default=[]))),
            f"by {_get(result, 'clustering', default='butina')} over "
            f"{_count(_get(result, 'compared_pairs'))} pairs",
        ),
        Tile(
            "Standardised",
            "yes" if _get(standardisation, "applied") else "no",
            f"{_count(_get(standardisation, 'changed'))} structures changed",
        ),
    ]
    figures = []
    if descriptors:
        figures.append(
            charts.histogram(
                "Molecular weight",
                [float(_get(item, "molecular_weight", default=0.0)) for item in descriptors],
                bins=18,
                unit="Da",
                note="Computed from the structure as drawn. Nothing here was measured.",
            )
        )
        figures.append(
            charts.scatter_chart(
                "Lipophilicity against size",
                [
                    (
                        "compounds",
                        [
                            (
                                float(_get(item, "molecular_weight", default=0.0)),
                                float(_get(item, "log_p", default=0.0)),
                            )
                            for item in descriptors
                        ],
                    )
                ],
                x_label="molecular weight (Da)",
                y_label="estimated logP",
                horizontal_reference=("Lipinski logP 5", 5.0),
                vertical_reference=500.0,
                note="logP is a Wildman-Crippen estimate, not a measurement. The lines are "
                "Lipinski's thresholds.",
            )
        )
    scaffolds = _rows(result.get("scaffolds"))[:12]
    if scaffolds:
        figures.append(
            charts.bar_chart(
                "Largest scaffold groups",
                [
                    (
                        str(_get(item, "scaffold", default=""))[:40],
                        float(_get(item, "compound_count", default=0)),
                    )
                    for item in scaffolds
                ],
                digits=0,
                label_column="Scaffold",
                value_column="Compounds",
            )
        )
    properties = _rows(result.get("properties"))
    sections = [
        Section("What this run found", tiles=tiles),
        Section("Figures", figures=figures),
    ]
    if properties:
        sections.append(
            Section(
                "Property ranges",
                tables=[
                    Table(
                        "Descriptors across the set",
                        ("Property", "Mean", "Lowest", "Highest"),
                        [
                            [
                                str(_get(item, "name", default="")).replace("_", " "),
                                _number(_get(item, "mean")),
                                _number(_get(item, "minimum")),
                                _number(_get(item, "maximum")),
                            ]
                            for item in properties
                        ],
                    )
                ],
            )
        )
    if descriptors:
        sections.append(
            Section(
                "Compounds",
                tables=[
                    Table(
                        "Descriptors, first 50 compounds",
                        (
                            "Compound",
                            "SMILES",
                            "Weight",
                            "logP",
                            "TPSA",
                            "QED",
                            "Lipinski violations",
                            "Alerts",
                        ),
                        [
                            [
                                str(_get(item, "compound_id", default="")),
                                str(_get(item, "canonical_smiles", default="")),
                                _number(_get(item, "molecular_weight"), 1),
                                _number(_get(item, "log_p"), 2),
                                _number(_get(item, "polar_surface_area"), 1),
                                _number(_get(item, "drug_likeness"), 2),
                                _count(_get(item, "lipinski_violations")),
                                ", ".join(
                                    str(a) for a in _get(item, "interference_alerts", default=[])
                                )
                                or "none",
                            ]
                            for item in descriptors[:50]
                        ],
                    )
                ],
            )
        )
    return sections + _notes(result)


def _activity_sections(result: Mapping[str, Any]) -> list[Section]:
    performance = _get(result, "performance", default={})
    domain = _get(result, "domain", default={})
    found = bool(performance.get("beats_baseline")) and bool(performance.get("beats_shuffled"))
    metric = _metric_label(_get(performance, "metric")) or "score"
    tiles = [
        Tile(
            f"Mean {metric}",
            _number(_get(performance, "mean")),
            f"over {_count(len(_get(result, 'folds', default=[])))} folds split by scaffold",
            status="good" if found else "warning",
        ),
        Tile(
            "No-feature baseline",
            _number(_get(performance, "baseline")),
            "the same metric for a model that uses no structure at all",
        ),
        Tile(
            "Shuffled labels",
            _number(_get(performance, "shuffled_mean")),
            "the whole evaluation repeated with the labels shuffled",
        ),
        Tile(
            "Inside the domain",
            _count(_get(domain, "inside_count")),
            f"{_count(_get(domain, 'outside_count'))} held-out compounds outside it",
        ),
    ]
    folds = _rows(result.get("folds"))
    figures = []
    if folds:
        figures.append(
            charts.column_chart(
                f"{metric} by scaffold-split fold",
                [
                    (
                        f"fold {_get(item, 'fold', default=i + 1)}",
                        float(_get(item, "score", default=0.0)),
                    )
                    for i, item in enumerate(folds)
                ],
                digits=2,
                reference=("no features", float(_get(performance, "baseline", default=0.0))),
                label_column="Fold",
                value_column=metric,
                note="Each fold is a series of compounds the model had not seen, so the spread is "
                "the spread of transfer between chemistries.",
            )
        )
    inside = int(_get(domain, "inside_count", default=0) or 0)
    outside = int(_get(domain, "outside_count", default=0) or 0)
    if inside + outside:
        figures.append(
            charts.meter(
                "Applicability domain",
                inside / (inside + outside),
                f"held-out compounds with a training neighbour at Tanimoto "
                f"{_number(_get(domain, 'threshold'), 2)} or above",
                note="A prediction for a compound outside the domain is extrapolation, whatever "
                "the score above says.",
            )
        )
    features = _rows(result.get("top_features"))[:12]
    if features:
        figures.append(
            charts.bar_chart(
                "Permutation importance of the strongest features",
                [
                    (
                        str(_get(item, "name", default="")),
                        float(_get(item, "importance", default=0.0)),
                    )
                    for item in features
                ],
                label_column="Feature",
                value_column="Importance",
            )
        )
    verdict = (
        "This run beats both of its controls, so it found signal."
        if found
        else "This run does not beat both controls, so it has not shown signal."
    )
    sections = [
        Section(
            "What this run found",
            f"{verdict} Folds are split by Bemis-Murcko scaffold, so each score describes "
            "transfer to a series the model has not seen.",
            tiles=tiles,
        ),
        Section("Figures", figures=figures),
    ]
    return sections + _notes(result)


def _activity_validation_sections(result: Mapping[str, Any]) -> list[Section]:
    domain = _get(result, "domain", default={})
    tiles = [
        Tile(
            "Score here",
            _number(_get(result, "external_score")),
            f"{_metric_label(_get(result, 'metric'))}, against "
            f"{_number(_get(result, 'internal_score'))} on the training set",
        ),
        Tile(
            "Compounds",
            _count(_get(result, "compound_count")),
            f"{_count(_get(result, 'scaffold_count'))} scaffolds, "
            f"{_count(_get(result, 'shared_scaffolds'))} shared with training",
        ),
        Tile(
            "Inside the domain",
            _count(_get(domain, "inside_count")),
            f"{_count(_get(domain, 'outside_count'))} outside",
        ),
    ]
    figures = [
        charts.bar_chart(
            "The same model, two compound sets",
            [
                ("training set, held out", float(_get(result, "internal_score", default=0.0))),
                ("this set", float(_get(result, "external_score", default=0.0))),
            ],
            label_column="Set",
            value_column=_metric_label(_get(result, "metric")) or "Score",
        )
    ]
    extra = _get(result, "extra_metrics", default={}) or {}
    if extra:
        figures.append(
            charts.bar_chart(
                "Other measures on this set",
                [(name, float(value)) for name, value in extra.items()],
                label_column="Measure",
                value_column="Value",
            )
        )
    return [
        Section("Validation on an independent compound set", tiles=tiles),
        Section("Figures", figures=figures),
        *_notes(result),
    ]


# --- Imaging ------------------------------------------------------------------------------------


def _imaging_sections(result: Mapping[str, Any]) -> list[Section]:
    images = _rows(result.get("images"))
    tiles = [
        Tile(
            "Images",
            _count(_get(result, "image_count")),
            f"projection: {_get(result, 'projection', default='single_plane')}",
        ),
        Tile(
            "Objects segmented",
            _count(_get(result, "object_count")),
            f"{_count(_get(result, 'scaled_images'))} images have a stated pixel size",
        ),
        Tile("First group", _count(_get(result, "first_group_images")), "images"),
        Tile("Second group", _count(_get(result, "second_group_images")), "images"),
    ]
    figures = []
    grouped: dict[str, list[tuple[float, float]]] = {}
    for index, image in enumerate(images):
        grouped.setdefault(str(_get(image, "group", default="all images")), []).append(
            (float(index + 1), float(_get(image, "object_count", default=0)))
        )
    if images:
        figures.append(
            charts.column_chart(
                "Objects per image",
                [
                    (
                        str(_get(image, "image", default=""))[-12:],
                        float(_get(image, "object_count", default=0)),
                    )
                    for image in images
                ],
                label_column="Image",
                value_column="Objects",
                label_every=max(1, len(images) // 10),
                note="Counts are of what the threshold and watershed split found, not of anything "
                "a person labelled.",
            )
        )
        figures.append(
            charts.scatter_chart(
                "Focus against signal to noise, by image",
                sorted(
                    {
                        group: [
                            (
                                float(_get(image, "focus", default=0.0)),
                                float(_get(image, "signal_to_noise", default=0.0)),
                            )
                            for image in images
                            if str(_get(image, "group", default="all images")) == group
                        ]
                        for group in grouped
                    }.items()
                ),
                x_label="focus (variance of Laplacian)",
                y_label="signal to noise",
                note="Quality first: an out-of-focus image gives object counts that mean nothing.",
            )
        )
    comparisons = _rows(result.get("comparisons"))
    if comparisons:
        figures.append(
            charts.diverging_bar_chart(
                "Measures compared between the two groups",
                [
                    (
                        str(_get(item, "measure", default="")).replace("_", " "),
                        float(_get(item, "difference", default=0.0)),
                    )
                    for item in comparisons
                ],
                digits=2,
                label_column="Measure",
                value_column="Difference",
                positive_label="higher in the first group",
                negative_label="higher in the second group",
            )
        )
    sections = [Section("What this run found", tiles=tiles), Section("Figures", figures=figures)]
    field = _get(result, "flat_field")
    if field:
        stated = result.get("illumination_unevenness")
        uneven = [float(value) for value in stated] if isinstance(stated, list) else []
        sections.append(
            Section(
                "Illumination",
                tables=[
                    Table(
                        "The field every image was divided by",
                        ("What", "Value"),
                        [
                            ["Flat field", str(field)],
                            ["Dark field", str(_get(result, "dark_field") or "none")],
                            [
                                "Unevenness across the field",
                                ", ".join(f"{value:.0%}" for value in uneven) or "not measured",
                            ],
                            [
                                "Pixels pushed above the top of the range",
                                _count(_get(result, "illumination_clipped_pixels", default=0)),
                            ],
                        ],
                    )
                ],
            )
        )
    if comparisons:
        sections.append(
            Section(
                "Group comparison",
                tables=[
                    Table(
                        "Welch test per measure, Benjamini-Hochberg adjusted",
                        ("Measure", "First group", "Second group", "Difference", "p", "q"),
                        [
                            [
                                str(_get(item, "measure", default="")).replace("_", " "),
                                _number(_get(item, "first_mean")),
                                _number(_get(item, "second_mean")),
                                _number(_get(item, "difference")),
                                _number(_get(item, "p_value")),
                                _number(_get(item, "q_value")),
                            ]
                            for item in comparisons
                        ],
                    )
                ],
            )
        )
    if images:
        sections.append(
            Section(
                "Images",
                tables=[
                    Table(
                        "Per image",
                        (
                            "Image",
                            "Group",
                            "Objects",
                            "Covered",
                            "Mean area",
                            "Focus",
                            "SNR",
                            "Saturated",
                        ),
                        [
                            [
                                str(_get(image, "image", default="")),
                                str(_get(image, "group", default="")) or "n/a",
                                _count(_get(image, "object_count")),
                                f"{float(_get(image, 'covered_fraction', default=0)):.1%}",
                                _number(
                                    _get(image, "mean_area_um2") or _get(image, "mean_area"), 1
                                ),
                                _number(_get(image, "focus"), 4),
                                _number(_get(image, "signal_to_noise"), 1),
                                f"{float(_get(image, 'saturated_fraction', default=0)):.2%}",
                            ]
                            for image in images[:60]
                        ],
                    )
                ],
            )
        )
    return sections + _notes(result)


# --- Proteins and structures ----------------------------------------------------------------


def _protein_sections(result: Mapping[str, Any]) -> list[Section]:
    descriptors = _rows(result.get("descriptors"))
    hits = _rows(result.get("hits"))
    clusters = _get(result, "clusters", default=[]) or []
    tiles = [
        Tile(
            "Sequences",
            _count(_get(result, "sequence_count")),
            f"{_count(_get(result, 'compared_pairs'))} pairs compared",
        ),
        Tile("Families", _count(len(clusters)), "groups of two or more linked sequences"),
        Tile("Reported alignments", _count(len(hits)), "below the E-value threshold"),
    ]
    figures = []
    if descriptors:
        figures.append(
            charts.histogram(
                "Sequence length",
                [float(_get(item, "length", default=0)) for item in descriptors],
                bins=16,
                unit="residues",
            )
        )
        figures.append(
            charts.scatter_chart(
                "Hydropathy against isoelectric point",
                [
                    (
                        "sequences",
                        [
                            (
                                float(_get(item, "isoelectric_point", default=0.0) or 0.0),
                                float(_get(item, "gravy", default=0.0) or 0.0),
                            )
                            for item in descriptors
                            if _get(item, "isoelectric_point") is not None
                        ],
                    )
                ],
                x_label="isoelectric point",
                y_label="GRAVY",
                note="Computed from sequence alone, with no structure and nothing measured.",
            )
        )
    if hits:
        figures.append(
            charts.histogram(
                "Identity of the reported alignments",
                [float(_get(item, "identity", default=0.0)) for item in hits],
                bins=12,
                digits=2,
            )
        )
    sections = [Section("What this run found", tiles=tiles), Section("Figures", figures=figures)]
    if hits:
        sections.append(
            Section(
                "Alignments",
                tables=[
                    Table(
                        "Strongest local alignments",
                        (
                            "Sequence A",
                            "Sequence B",
                            "Identity",
                            "Coverage A",
                            "Coverage B",
                            "Bit score",
                            "E value",
                        ),
                        [
                            [
                                str(_get(item, "sequence_a", default="")),
                                str(_get(item, "sequence_b", default="")),
                                f"{float(_get(item, 'identity', default=0)):.1%}",
                                f"{float(_get(item, 'coverage_a', default=0)):.0%}",
                                f"{float(_get(item, 'coverage_b', default=0)):.0%}",
                                _number(_get(item, "bit_score"), 1),
                                _number(_get(item, "e_value")),
                            ]
                            for item in sorted(
                                hits, key=lambda h: float(_get(h, "e_value", default=1.0))
                            )[:40]
                        ],
                    )
                ],
            )
        )
    if clusters:
        sections.append(
            Section(
                "Families",
                items=[
                    ", ".join(str(member) for member in group)
                    if isinstance(group, Sequence) and not isinstance(group, str)
                    else str(group)
                    for group in clusters
                ],
            )
        )
    return sections + _notes(result)


def _search_sections(result: Mapping[str, Any]) -> list[Section]:
    hits = _rows(result.get("hits"))
    reference = _get(result, "reference", default={})
    tiles = [
        Tile(
            "Queries",
            _count(_get(result, "query_count")),
            f"{_count(_get(result, 'matched_queries'))} matched something",
        ),
        Tile(
            "Hits",
            _count(len(hits)),
            f"with {_get(result, 'tool', default='')} {_get(result, 'tool_version', default='')}",
        ),
        Tile(
            "Reference",
            str(_get(reference, "dataset_id", default="")),
            f"version {_get(reference, 'version', default='')}, "
            f"{_count(_get(reference, 'sequence_count'))} sequences",
        ),
    ]
    per_query: dict[str, int] = {}
    for hit in hits:
        per_query[str(_get(hit, "query", default=""))] = (
            per_query.get(str(_get(hit, "query", default="")), 0) + 1
        )
    figures = []
    if per_query:
        figures.append(
            charts.bar_chart(
                "Hits per query",
                sorted(
                    ((name, float(count)) for name, count in per_query.items()),
                    key=lambda item: -item[1],
                )[:20],
                digits=0,
                label_column="Query",
                value_column="Hits",
            )
        )
    sections = [Section("What this run found", tiles=tiles), Section("Figures", figures=figures)]
    if hits:
        sections.append(
            Section(
                "Hits",
                tables=[
                    Table(
                        "Best hits",
                        ("Query", "Target", "Identity", "Query coverage", "Bit score", "E value"),
                        [
                            [
                                str(_get(item, "query", default="")),
                                str(_get(item, "target", default="")),
                                "n/a"
                                if _get(item, "identity") is None
                                else f"{float(_get(item, 'identity', default=0)):.1%}",
                                f"{float(_get(item, 'query_coverage', default=0)):.0%}",
                                _number(_get(item, "bit_score"), 1),
                                _number(_get(item, "e_value")),
                            ]
                            for item in sorted(
                                hits, key=lambda h: float(_get(h, "e_value", default=1.0))
                            )[:40]
                        ],
                    )
                ],
            )
        )
    return sections + _notes(result)


def _structure_sections(result: Mapping[str, Any]) -> list[Section]:
    chains = _rows(result.get("chains"))
    pairs = _rows(result.get("pairs"))
    tiles = [
        Tile(
            "Chains",
            _count(_get(result, "chain_count")),
            f"{_count(_get(result, 'compared_pairs'))} pairs compared",
        ),
        Tile(
            "Folds",
            _count(len(_get(result, "clusters", default=[]))),
            "groups within the RMSD threshold",
        ),
        Tile("Superposed pairs", _count(len(pairs)), "with enough paired residues"),
    ]
    figures = []
    if pairs:
        figures.append(
            charts.bar_chart(
                "RMSD of each superposed pair",
                [
                    (
                        f"{_get(item, 'first', default='')} vs {_get(item, 'second', default='')}",
                        float(_get(item, "rmsd", default=0.0)),
                    )
                    for item in pairs[:15]
                ],
                unit=" Å",
                digits=2,
                label_column="Pair",
                value_column="RMSD",
                note=(
                    "Alpha carbons only, paired by shape: the pairing is searched for and scored, "
                    "so unrelated sequences with the same fold are still matched."
                    if str(_get(result, "pairing", default="sequence")) == "structure"
                    else "Alpha carbons only, paired by sequence alignment: a pair with the same "
                    "fold and unrelated sequences is paired wrongly and reads as a large RMSD."
                ),
            )
        )
        figures.append(
            charts.scatter_chart(
                "RMSD against sequence identity",
                [
                    (
                        "pairs",
                        [
                            (
                                float(_get(item, "sequence_identity", default=0.0)),
                                float(_get(item, "rmsd", default=0.0)),
                            )
                            for item in pairs
                        ],
                    )
                ],
                x_label="sequence identity",
                y_label="RMSD (Å)",
                point_labels=[
                    f"{_get(item, 'first', default='')}/{_get(item, 'second', default='')}"
                    for item in pairs
                ][:12],
            )
        )
    sections = [Section("What this run found", tiles=tiles), Section("Figures", figures=figures)]
    if chains:
        sections.append(
            Section(
                "Chains",
                tables=[
                    Table(
                        "Each chain",
                        ("Chain", "Residues", "Radius of gyration", "End to end", "Helix fraction"),
                        [
                            [
                                str(_get(item, "name", default="")),
                                _count(_get(item, "length")),
                                _number(_get(item, "radius_of_gyration"), 1),
                                _number(_get(item, "end_to_end_distance"), 1),
                                "n/a"
                                if _get(item, "helix_fraction") is None
                                else f"{float(_get(item, 'helix_fraction', default=0)):.0%}",
                            ]
                            for item in chains
                        ],
                    )
                ],
            )
        )
    if pairs:
        sections.append(
            Section(
                "Pairs",
                tables=[
                    Table(
                        "Every superposed pair",
                        (
                            "First",
                            "Second",
                            "Aligned residues",
                            "Coverage",
                            "Identity",
                            "RMSD (Å)",
                            "TM-score",
                            "Same fold",
                        ),
                        [
                            [
                                str(_get(item, "first", default="")),
                                str(_get(item, "second", default="")),
                                _count(_get(item, "aligned_residues")),
                                f"{float(_get(item, 'coverage', default=0)):.0%}",
                                f"{float(_get(item, 'sequence_identity', default=0)):.1%}",
                                _number(_get(item, "rmsd"), 2),
                                _number(_get(item, "tm_score"), 3)
                                if _get(item, "tm_score") is not None
                                else "not measured",
                                "yes" if _get(item, "same_fold") else "no",
                            ]
                            for item in pairs
                        ],
                    )
                ],
            )
        )
    return sections + _notes(result)


# --- Literature ------------------------------------------------------------------------------


def _literature_sections(result: Mapping[str, Any]) -> list[Section]:
    tiles = [
        Tile(
            "Records",
            _count(_get(result, "record_count")),
            f"{_count(_get(result, 'with_abstract'))} with an abstract",
        ),
        Tile(
            "Years covered",
            f"{_get(result, 'earliest_year', default='')} to "
            f"{_get(result, 'latest_year', default='')}",
            f"split at {_get(result, 'split_year', default='')} for the term comparison",
        ),
        Tile(
            "Co-authorship groups",
            _count(_get(result, "coauthor_group_count")),
            f"largest has {_count(_get(result, 'largest_coauthor_group'))} authors",
        ),
        Tile(
            "Probable duplicates",
            _count(len(_get(result, "duplicates", default=[]))),
            "groups of records that look like the same paper",
        ),
    ]
    per_year = _rows(result.get("per_year"))
    figures = []
    if per_year:
        figures.append(
            charts.column_chart(
                "Records per year",
                [
                    (
                        str(_get(item, "year", default="")),
                        float(_get(item, "record_count", default=0)),
                    )
                    for item in per_year
                ],
                label_column="Year",
                value_column="Records",
                label_every=max(1, len(per_year) // 12),
                note="PubMed returns the newest records first, so a broad query without a date "
                "range makes recent years look larger than they are.",
            )
        )
    journals = _rows(result.get("journals"))[:15]
    if journals:
        figures.append(
            charts.bar_chart(
                "Journals by record count",
                [
                    (
                        str(_get(item, "name", default=""))[:46],
                        float(_get(item, "record_count", default=0)),
                    )
                    for item in journals
                ],
                digits=0,
                label_column="Journal",
                value_column="Records",
            )
        )
    rising = _rows(result.get("rising_terms"))[:15]
    if rising:
        figures.append(
            charts.diverging_bar_chart(
                "Terms whose share moved most between the two halves",
                [
                    (str(_get(item, "term", default="")), float(_get(item, "change", default=0.0)))
                    for item in rising
                ],
                digits=1,
                label_column="Term",
                value_column="Change in share (points)",
                positive_label="more common recently",
                negative_label="less common recently",
                note="A count of words in titles and abstracts. Nothing here reads the papers.",
            )
        )
    sections = [
        Section("What this corpus contains", tiles=tiles),
        Section("Figures", figures=figures),
    ]
    authors = _rows(result.get("authors"))[:25]
    if authors:
        sections.append(
            Section(
                "Authors",
                tables=[
                    Table(
                        "Most frequent authors",
                        ("Author", "Records", "First year", "Last year"),
                        [
                            [
                                str(_get(item, "name", default="")),
                                _count(_get(item, "record_count")),
                                str(_get(item, "first_year", default="")),
                                str(_get(item, "last_year", default="")),
                            ]
                            for item in authors
                        ],
                    )
                ],
            )
        )
    duplicates = _rows(result.get("duplicates"))
    if duplicates:
        sections.append(
            Section(
                "Probable duplicates",
                items=[
                    f"{_get(item, 'reason', default='')}: "
                    f"{', '.join(str(record) for record in _get(item, 'records', default=[]))}"
                    for item in duplicates
                ],
            )
        )
    return sections + _notes(result)


# --- Dispatch ------------------------------------------------------------------------------------


def _generic_sections(result: Mapping[str, Any]) -> list[Section]:
    """For kinds without a page of their own."""
    tiles = [
        Tile(key.replace("_", " ").capitalize(), _number(value))
        for key, value in result.items()
        if isinstance(value, int | float) and not isinstance(value, bool)
    ][:8]
    counts = [
        (key.replace("_", " "), float(len(value)))
        for key, value in result.items()
        if isinstance(value, list) and value
    ]
    figures = (
        [
            charts.bar_chart(
                "Entries per section of the result",
                counts,
                digits=0,
                label_column="Section",
                value_column="Entries",
            )
        ]
        if counts
        else []
    )
    return [
        Section(
            "Result",
            "This dashboard has no purpose-built page for this kind of run yet, so here are its "
            "numbers and the written report.",
            tiles=tiles,
            figures=figures,
        ),
        *_notes(result),
    ]


def _survival_sections(result: Mapping[str, Any]) -> list[Section]:
    unit = str(_get(result, "time_unit", default="") or "")
    suffix = f" {unit}" if unit else ""
    overall = _get(result, "overall", default={}) or {}
    found = sum(1 for item in _rows(result.get("features")) if (_get(item, "q_value") or 1) < 0.05)
    median = _get(overall, "median_survival")
    tiles = [
        Tile(
            "Samples",
            _count(_get(result, "sample_count")),
            f"{_count(_get(result, 'event_count'))} had the event, "
            f"{_count(_get(result, 'censored_count'))} still event-free",
        ),
        Tile(
            "Median survival",
            f"{float(median):.3g}{suffix}" if median is not None else "not reached",
            "where the estimate falls to a half"
            if median is not None
            else "the estimate never falls to a half in this follow-up",
        ),
        Tile(
            "Median time observed",
            f"{float(_get(result, 'median_follow_up', default=0.0)):.3g}{suffix}",
            "how long the study watched",
        ),
        Tile(
            "Features tested",
            _count(_get(result, "tested_features")),
            f"{found} pass a 5% false discovery rate",
        ),
    ]
    check = _get(result, "assumption") or {}
    if check:
        moved = [
            term
            for term in _rows(check.get("terms"))
            if (_get(term, "p_value", default=1.0)) < 0.05
        ]
        tiles.append(
            Tile(
                "Ratios held still",
                "no" if moved else "nothing says otherwise",
                f"{_get(moved[0], 'name', default='')} moved (p "
                f"{_number(_get(moved[0], 'p_value'))})"
                if moved
                else f"Schoenfeld test over all terms, p {_number(check.get('global_p_value'))}",
                status="warn" if moved else "",
            )
        )
    comparison = _get(result, "comparison") or {}
    if comparison:
        tiles.insert(
            1,
            Tile(
                "Log-rank p",
                _number(_get(comparison, "p_value")),
                f"chi-squared {float(_get(comparison, 'statistic', default=0.0)):.3g} on "
                f"{_get(comparison, 'degrees', default=0)} degrees of freedom",
            ),
        )

    drawn = _rows(result.get("curves")) or ([overall] if overall else [])
    series: list[tuple[str, list[tuple[float, float]]]] = []
    for curve in drawn:
        # Two points per step: along, then down. A sloped line would be wrong here.
        points: list[tuple[float, float]] = [(0.0, 1.0)]
        height = 1.0
        for step in _rows(curve.get("steps")):
            at = float(_get(step, "time", default=0.0))
            points.append((at, height))
            height = float(_get(step, "survival", default=height))
            points.append((at, height))
        last = [float(_get(stop, "time", default=0.0)) for stop in _rows(curve.get("censored"))]
        if last and max(last) > points[-1][0]:
            points.append((max(last), height))
        series.append((str(_get(curve, "name", default="all samples")), points))
    figures = []
    if series:
        figures.append(
            charts.line_chart(
                "Event-free over time",
                series,
                x_label=f"Time{suffix or " (the study's own unit)"}",
                y_label="Fraction still event-free",
                digits=2,
                note="Kaplan-Meier. A step down is an event; a flat run is time in which "
                "nobody had one. The line runs to the last observation, not the last event.",
            )
        )
    passing = [
        item
        for item in _rows(result.get("features"))
        if (_get(item, "hazard_ratio") or 0) and not _get(item, "separated")
    ][:15]
    if passing:
        figures.append(
            charts.bar_chart(
                "Strongest features, as hazard ratio per doubling",
                [
                    (
                        str(_get(item, "name", default="")),
                        float(_get(item, "hazard_ratio", default=1.0)),
                    )
                    for item in passing
                ],
                digits=2,
                label_column="Feature",
                value_column="Hazard ratio",
                note="Above 1 means events arrived sooner as the feature rose. Each is fitted "
                "on its own, so none is adjusted for the covariates.",
            )
        )
    sections = [
        Section("Time to the event", tiles=tiles),
        Section("Figures", figures=figures),
    ]
    if drawn and len(drawn) > 1:
        sections.append(
            Section(
                "Each group",
                tables=[
                    Table(
                        "Groups compared",
                        ("Group", "Samples", "Events", f"Median survival{suffix}"),
                        [
                            [
                                str(_get(curve, "name", default="")),
                                _count(_get(curve, "samples")),
                                _count(_get(curve, "events")),
                                f"{float(_get(curve, 'median_survival')):.3g}"
                                if _get(curve, "median_survival") is not None
                                else "not reached",
                            ]
                            for curve in drawn
                        ],
                    )
                ],
            )
        )
    if check and _rows(check.get("terms")):
        sections.append(
            Section(
                "Did the effects hold still?",
                "A proportional hazards model says one ratio describes the whole follow-up. "
                "This is the check of it, by scaled Schoenfeld residuals. A negative "
                "correlation means the effect faded as time passed.",
                tables=[
                    Table(
                        f"Over all terms together: p {_number(check.get('global_p_value'))}",
                        ("Term", "Correlation with time", "Chi-squared", "p"),
                        [
                            [
                                str(_get(term, "name", default="")),
                                _number(_get(term, "correlation")),
                                _number(_get(term, "statistic")),
                                _number(_get(term, "p_value")),
                            ]
                            for term in _rows(check.get("terms"))
                        ],
                    )
                ],
            )
        )
    risks = _get(result, "competing_risks") or {}
    if risks and _rows(risks.get("causes")):
        sections.append(
            Section(
                "What happened first",
                "More than one kind of event can happen here, and only the first one does. "
                "Someone who had a competing event is not censored, so these are cumulative "
                "incidences: the share who actually had each event. They and the event-free "
                "share add to one, which one minus a survival curve does not.",
                tables=[
                    Table(
                        "Cumulative incidence by the end of the follow-up",
                        ("What happened", "People", "Share by the end"),
                        [
                            *(
                                [
                                    str(_get(cause, "cause", default="")),
                                    _count(_get(cause, "events")),
                                    _number(_get(cause, "final")),
                                ]
                                for cause in _rows(risks.get("causes"))
                            ),
                            ["none of them", "", _number(risks.get("event_free"))],
                        ],
                    )
                ],
            )
        )
    split = _get(result, "period_hazards") or {}
    if split and _rows(split.get("periods")):
        suffix_unit = f" ({unit})" if unit else ""
        sections.append(
            Section(
                "The ratio in each stretch of the follow-up",
                "Where one hazard ratio did not describe the whole follow-up, the follow-up is "
                "cut and each stretch gets its own. Nobody is counted twice. The periods "
                f"differ with p {_number(split.get('difference_p_value'))}.",
                tables=[
                    Table(
                        "Periods",
                        (f"From{suffix_unit}", "To", "Events", "Hazard ratio", "95% interval"),
                        [
                            [
                                _number(_get(period, "start")),
                                _number(_get(period, "end")),
                                _count(_get(period, "events")),
                                _number(_get(period, "hazard_ratio")),
                                f"{_number(_get(period, 'lower'), 2)} to "
                                f"{_number(_get(period, 'upper'), 2)}"
                                if _get(period, "lower") is not None
                                else "",
                            ]
                            for period in _rows(split.get("periods"))
                        ],
                        note="Breaks chosen by looking at this data and tested on it again "
                        "would make that p-value optimistic.",
                    )
                ],
            )
        )
    weighted = result.get("subdistribution")
    if isinstance(weighted, Mapping) and _rows(weighted.get("effects")):
        sections.append(
            Section(
                "The risk of the event itself",
                tables=[
                    Table(
                        "Fine and Gray, with the other events competing",
                        ("Term", "Hazard ratio", "95% interval", "p"),
                        [
                            [
                                str(_get(item, "name", default="")),
                                _number(_get(item, "hazard_ratio")),
                                f"{_number(_get(item, 'lower'))} to {_number(_get(item, 'upper'))}"
                                if _get(item, "lower") is not None
                                else "",
                                _number(_get(item, "p_value")),
                            ]
                            for item in _rows(weighted.get("effects"))
                        ],
                        note="These describe the chance of the event happening at all, not its "
                        "rate among people who have not yet had anything. A covariate can raise "
                        "one and lower the other.",
                    )
                ],
            )
        )
    varying = result.get("time_varying")
    if isinstance(varying, Mapping) and _rows(varying.get("effects")):
        sections.append(
            Section(
                "Covariates that changed",
                tables=[
                    Table(
                        "Each value at risk only from the moment it was measured",
                        ("Term", "Hazard ratio", "95% interval", "p"),
                        [
                            [
                                str(_get(item, "name", default="")),
                                _number(_get(item, "hazard_ratio")),
                                f"{_number(_get(item, 'lower'))} to {_number(_get(item, 'upper'))}"
                                if _get(item, "lower") is not None
                                else "",
                                _number(_get(item, "p_value")),
                            ]
                            for item in _rows(varying.get("effects"))
                        ],
                        note=f"{_count(_get(varying, 'people', default=0))} people became "
                        f"{_count(_get(varying, 'rows', default=0))} rows, carrying "
                        f"{_count(_get(varying, 'events', default=0))} events. A value is held "
                        "at what it was until the next measurement.",
                    )
                ],
            )
        )
    effects = [*_rows(result.get("covariate_effects")), *_rows(result.get("features"))[:20]]
    if effects:
        sections.append(
            Section(
                "Hazard ratios",
                tables=[
                    Table(
                        "Terms, strongest first",
                        ("Term", "Hazard ratio", "95% interval", "p", "q"),
                        [
                            [
                                str(_get(item, "name", default="")),
                                f"{float(_get(item, 'hazard_ratio')):.3f}"
                                if _get(item, "hazard_ratio") is not None
                                else "not estimable",
                                f"{float(_get(item, 'lower')):.2f} to "
                                f"{float(_get(item, 'upper')):.2f}"
                                if _get(item, "lower") is not None
                                and _get(item, "upper") is not None
                                else "",
                                _number(_get(item, "p_value")),
                                _number(_get(item, "q_value")) if _get(item, "q_value") else "",
                            ]
                            for item in sorted(
                                effects, key=lambda item: _get(item, "p_value", default=1.0)
                            )
                        ],
                        note="A hazard ratio is not a probability and not a prognosis.",
                    )
                ],
            )
        )
    return sections + _notes(result)


_BY_KIND = {
    "biomarker_discovery": _biomarker_sections,
    "biomarker_external_validation": _external_sections,
    "microbiome_profile": _microbiome_sections,
    "compound_profile": _compound_sections,
    "compound_activity": _activity_sections,
    "compound_activity_validation": _activity_validation_sections,
    "image_morphometry": _imaging_sections,
    "protein_sequence_analysis": _protein_sections,
    "protein_database_search": _search_sections,
    "protein_structure_comparison": _structure_sections,
    "literature_profile": _literature_sections,
    "survival_analysis": _survival_sections,
}


def sections_for(kind: str, result: Mapping[str, Any]) -> list[Section]:
    if not result:
        return []
    builder = _BY_KIND.get(kind, _generic_sections)
    return builder(result)
