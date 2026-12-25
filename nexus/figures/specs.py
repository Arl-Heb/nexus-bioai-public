"""Vega-Lite figures, built from a stored result.

They take plain dicts, so old results still draw. Every figure needs a title, units, tooltips and
the sample count.
"""

import base64
import math
import textwrap
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from nexus import chem
from nexus.figures import palette

SCHEMA = "https://vega.github.io/schema/vega-lite/v6.json"
# Colours come from nexus/figures/palette.py.
ACCENT = palette.ACCENT
CONTRAST = palette.CONTRAST
MUTED = palette.MUTED
ALERT = palette.ALERT
GUIDE = palette.GUIDE
INK = palette.INK
# Names on a volcano, at most. More than this and the plot is a word cloud.
_LABELS = 12
# A network with more nodes than this cannot carry a name on each one without overlapping.
_LABELLED_NODES = 30
# Fewer nodes than this and a network is not worth drawing.
_NETWORK_NODES = 6
# Lipinski's limits on the two properties this figure draws.
_LIPINSKI_WEIGHT = 500
_LIPINSKI_LOGP = 5


# Named rather than reused by reference: in a layered figure the selection belongs to one layer,
# and Vega refuses two signals of one name, which is what a shared "view" param produced.
def _zoom(name: str) -> list[dict[str, Any]]:
    return [
        {"name": name, "select": {"type": "interval", "encodings": ["x", "y"]}, "bind": "scales"}
    ]


# Vega fits a quantitative domain to the data, which puts the longest bar or rule on the frame
# line, where it reads as one that ran off the edge.
def _roomy(*columns: Sequence[float], margin: float = 0.05) -> list[float]:
    seen = [float(value) for column in columns for value in column]
    low, high = min(seen), max(seen)
    room = (high - low) * margin or 1.0
    return [low - room, high + room]


# A diagonal reference line stands for "these two agree", and it only reads that way at 45
# degrees, which needs a panel as tall as it is wide.
_SQUARE = 420


def _square(spec: dict[str, Any]) -> None:
    spec["width"] = _SQUARE
    spec["height"] = _SQUARE


# A map whose two axes are in the same units (an ordination, an MDS placement, a projection)
# tells the reader to judge distance, and a panel that stretches one axis to fill the page makes
# that reading wrong. These give the panel the data's own shape instead of the container's.
_MAP_WIDTH = 640
_MAP_SHORTEST = 200
_MAP_TALLEST = 520
_MAP_MARGIN = 0.06


def _isometric(
    spec: dict[str, Any], values: Sequence[Mapping[str, Any]], across: str, up: str
) -> None:
    horizontal = [float(row[across]) for row in values]
    vertical = [float(row[up]) for row in values]
    wide = (max(horizontal) - min(horizontal)) * (1 + 2 * _MAP_MARGIN)
    high = (max(vertical) - min(vertical)) * (1 + 2 * _MAP_MARGIN)
    if wide <= 0 or high <= 0:
        return
    tall = _MAP_WIDTH * high / wide
    if tall < _MAP_SHORTEST:
        # A flat cloud would be a letterbox, so show more of the short axis rather than squash it.
        tall = _MAP_SHORTEST
        high = wide * _MAP_SHORTEST / _MAP_WIDTH
    elif tall > _MAP_TALLEST:
        tall = _MAP_TALLEST
        wide = high * _MAP_WIDTH / _MAP_TALLEST
    spec["width"] = _MAP_WIDTH
    spec["height"] = round(tall)
    for field, axis, span in ((across, "x", wide), (up, "y", high)):
        middle = (max(row[field] for row in values) + min(row[field] for row in values)) / 2
        spec["encoding"][axis]["scale"] = {"domain": [middle - span / 2, middle + span / 2]}


# Vega-Lite draws a legend entry for every name in a scale's domain, whether or not anything in
# the picture uses it. A colour for a state that did not happen reads as a state nobody noticed.
def _shown(
    domain: Sequence[str],
    colours: Sequence[str],
    values: Collection[Mapping[str, Any]],
    field: str,
) -> dict[str, list[str]]:
    present = {str(row[field]) for row in values if row.get(field) is not None}
    kept = [pair for pair in zip(domain, colours, strict=True) if pair[0] in present]
    if not kept:
        kept = list(zip(domain, colours, strict=True))
    return {"domain": [name for name, _ in kept], "range": [colour for _, colour in kept]}


@dataclass(frozen=True)
class Figure:
    key: str
    title: str
    spec: dict[str, Any]
    note: str = ""

    def __post_init__(self) -> None:
        # Vega-Lite uses this as the figure's accessible name.
        self.spec.setdefault("description", self.description)

    def renamed(self, key: str) -> "Figure":
        """Same figure, new key. For archives where two runs would clash."""
        return Figure(key=key, title=self.title, spec=self.spec, note=self.note)

    @property
    def description(self) -> str:
        """The figure in words, for screen readers. Built from the same numbers it draws."""
        title = self.spec.get("title")
        parts = [self.title.rstrip(".") + "."]
        if isinstance(title, Mapping):
            subtitle = title.get("subtitle")
            if isinstance(subtitle, list):
                parts.append(" ".join(subtitle))
            elif isinstance(subtitle, str):
                parts.append(subtitle)
        shape = _shape_of(self.spec)
        if shape:
            parts.append(shape)
        if self.note:
            parts.append(self.note)
        return " ".join(part.strip() for part in parts if part.strip())


def _shape_of(spec: Mapping[str, Any]) -> str:
    """How many points, and over what range."""
    from nexus.figures.export import largest_dataset, rows_of

    rows = rows_of(spec)
    drawn = largest_dataset(spec)
    if not rows:
        return ""
    sentences = [f"The figure draws {drawn} {'point' if drawn == 1 else 'points'}."]
    for axis, field in _axes_of(spec):
        numbers = [row[field] for row in rows if isinstance(row.get(field), int | float)]
        if len(numbers) > 1 and min(numbers) < max(numbers):
            sentences.append(f"{axis} ({field}) runs {min(numbers):.3g} to {max(numbers):.3g}.")
    return " ".join(sentences)


def _axes_of(spec: Mapping[str, Any]) -> list[tuple[str, str]]:
    """The x and y fields, from the figure or its first layer that has them."""
    nodes: list[Mapping[str, Any]] = [spec]
    found: list[tuple[str, str]] = []
    while nodes and not found:
        children: list[Mapping[str, Any]] = []
        for node in nodes:
            encoding = node.get("encoding")
            if isinstance(encoding, Mapping):
                for axis in ("x", "y"):
                    channel = encoding.get(axis)
                    if isinstance(channel, Mapping) and isinstance(channel.get("field"), str):
                        found.append((axis.upper(), channel["field"]))
            for key in ("layer", "hconcat", "vconcat", "concat"):
                children.extend(child for child in node.get(key, []) if isinstance(child, Mapping))
        nodes = children
    return found


def _eigenvalue_note(negative: float, noun: str) -> str:
    """What the flat picture cannot hold. Nothing negative is worth saying plainly."""
    if negative <= 0:
        return f"No eigenvalue is negative, so the page holds the {noun} as they are."
    return (
        f"{negative:.1%} of the eigenvalue total is negative, which is the part of the "
        f"{noun} this flat picture cannot hold."
    )


def _base(title: str, subtitle: str, values: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {
        "$schema": SCHEMA,
        # Wrapped here: Vega-Lite does not wrap a subtitle, and an unwrapped one runs off the
        # side of the figure, taking the method with it.
        "title": {"text": title, "subtitle": textwrap.wrap(subtitle, 110), "anchor": "start"},
        "width": "container",
        "height": 320,
        "data": {"values": list(values)},
    }


def roc_curve(metrics: Mapping[str, Any], name: str) -> Figure | None:
    """With the chance line and the operating point."""
    points = metrics.get("roc_curve") or []
    if len(points) < 2:
        return None
    values = [
        {
            "False positive rate": point["false_positive_rate"],
            "Recall": point["recall"],
            "Threshold": point["threshold"],
        }
        for point in points
    ]
    operating = min(
        values, key=lambda point: abs(point["Threshold"] - metrics.get("threshold", 0.5))
    )
    interval = metrics.get("auroc_ci95")
    spread = (
        f" (95% CI {interval['low']:.3f} to {interval['high']:.3f})"
        if isinstance(interval, Mapping)
        else ""
    )
    spec = _base(
        f"ROC curve: {name}",
        f"AUROC {metrics['auroc']:.3f}{spread} over {metrics['sample_count']} samples. "
        f"{metrics.get('distinct_thresholds', len(points))} thresholds, drawn at {len(points)} "
        "points.",
        values,
    )
    spec["layer"] = [
        {
            "mark": {"type": "line", "color": GUIDE, "strokeDash": [4, 4]},
            "data": {"values": [{"x": 0.0, "y": 0.0}, {"x": 1.0, "y": 1.0}]},
            "encoding": {
                "x": {"field": "x", "type": "quantitative"},
                "y": {"field": "y", "type": "quantitative"},
            },
        },
        {
            "mark": {"type": "line", "color": ACCENT, "interpolate": "step-after"},
            "params": _zoom("roc_zoom"),
            "encoding": {
                "tooltip": [
                    {"field": "Threshold", "type": "quantitative", "format": ".3f"},
                    {"field": "Recall", "type": "quantitative", "format": ".3f"},
                    {"field": "False positive rate", "type": "quantitative", "format": ".3f"},
                ]
            },
        },
        {
            "mark": {"type": "point", "color": CONTRAST, "size": 90, "filled": True},
            "data": {"values": [operating]},
            "encoding": {
                "tooltip": [
                    {
                        "field": "Threshold",
                        "type": "quantitative",
                        "format": ".3f",
                        "title": "Threshold in use",
                    }
                ]
            },
        },
    ]
    spec["encoding"] = {
        "x": {
            "field": "False positive rate",
            "type": "quantitative",
            "scale": {"domain": [0, 1]},
            "title": "False positive rate (1 - specificity)",
        },
        "y": {
            "field": "Recall",
            "type": "quantitative",
            "scale": {"domain": [0, 1]},
            "title": "Recall (true positive rate)",
        },
    }
    _square(spec)
    return Figure(
        key="roc_curve",
        title=spec["title"]["text"],
        spec=spec,
        note=(
            "The dashed line is chance. The filled point is the threshold the reported accuracy, "
            "precision, recall and specificity were measured at."
        ),
    )


def precision_recall_curve(metrics: Mapping[str, Any], name: str) -> Figure | None:
    """With prevalence as the line to beat."""
    points = metrics.get("precision_recall_curve") or []
    if len(points) < 2:
        return None
    values = [
        {
            "Recall": point["recall"],
            "Precision": point["precision"],
            "Threshold": point["threshold"],
        }
        for point in points
    ]
    prevalence = metrics["prevalence"]
    spec = _base(
        f"Precision against recall: {name}",
        f"AUPRC {metrics['auprc']:.3f} over {metrics['sample_count']} samples. A model that "
        f"guesses at random sits at the prevalence, {prevalence:.3f}.",
        values,
    )
    spec["layer"] = [
        {
            "data": {
                "values": [
                    {"at": 0.0, "level": prevalence},
                    {"at": 1.0, "level": prevalence},
                ]
            },
            "mark": {"type": "line", "color": GUIDE, "strokeDash": [4, 4]},
            "encoding": {
                "x": {"field": "at", "type": "quantitative"},
                "y": {"field": "level", "type": "quantitative"},
            },
        },
        {
            "mark": {"type": "line", "color": ACCENT},
            "params": _zoom("pr_zoom"),
            "encoding": {
                "tooltip": [
                    {"field": "Threshold", "type": "quantitative", "format": ".3f"},
                    {"field": "Precision", "type": "quantitative", "format": ".3f"},
                    {"field": "Recall", "type": "quantitative", "format": ".3f"},
                ]
            },
        },
    ]
    spec["encoding"] = {
        "x": {
            "field": "Recall",
            "type": "quantitative",
            "scale": {"domain": [0, 1]},
            "title": "Recall",
        },
        "y": {
            "field": "Precision",
            "type": "quantitative",
            "scale": {"domain": [0, 1]},
            "title": "Precision",
        },
    }
    # Square, as the ROC curve beside it is: two 0-to-1 pictures of the same model drawn at
    # different shapes read as two different kinds of thing.
    _square(spec)
    return Figure(
        key="precision_recall_curve",
        title=spec["title"]["text"],
        spec=spec,
        note="Precision depends on how many positives the cohort holds; recall does not.",
    )


def calibration(metrics: Mapping[str, Any], name: str) -> Figure | None:
    """Predicted probability against the share that turned out positive."""
    bins = metrics.get("calibration") or []
    if len(bins) < 2:
        return None
    values = [
        {"Predicted": point["mean_predicted"], "Observed": point["observed_fraction"]}
        for point in bins
    ]
    spec = _base(
        f"Calibration: {name}",
        f"Brier score {metrics['brier_score']:.3f} over {metrics['sample_count']} samples, in "
        f"{len(bins)} bins of equal size. A perfectly calibrated model lies on the diagonal.",
        values,
    )
    spec["layer"] = [
        {
            "mark": {"type": "line", "color": GUIDE, "strokeDash": [4, 4]},
            "data": {"values": [{"x": 0.0, "y": 0.0}, {"x": 1.0, "y": 1.0}]},
            "encoding": {
                "x": {"field": "x", "type": "quantitative"},
                "y": {"field": "y", "type": "quantitative"},
            },
        },
        {
            "mark": {"type": "line", "color": ACCENT, "point": {"filled": True, "size": 70}},
            "encoding": {
                "tooltip": [
                    {"field": "Predicted", "type": "quantitative", "format": ".3f"},
                    {"field": "Observed", "type": "quantitative", "format": ".3f"},
                ]
            },
        },
    ]
    spec["encoding"] = {
        "x": {
            "field": "Predicted",
            "type": "quantitative",
            "scale": {"domain": [0, 1]},
            "title": "Mean predicted probability",
        },
        "y": {
            "field": "Observed",
            "type": "quantitative",
            "scale": {"domain": [0, 1]},
            "title": "Share that were positive",
        },
    }
    _square(spec)
    return Figure(
        key="calibration",
        title=spec["title"]["text"],
        spec=spec,
        note=(
            "A model can order samples well and still be badly calibrated, which is why this "
            "figure sits beside the ROC curve rather than instead of it."
        ),
    )


def volcano(
    differential: Mapping[str, Any], labelled: Sequence[str] = (), limit: int = 5000
) -> Figure | None:
    features = [
        feature
        for feature in differential.get("features") or []
        if feature.get("log2_fold_change") is not None and feature.get("q_value") is not None
    ]
    if len(features) < 2:
        return None
    # Sorted by p-value already, so the head is the part a reader looks at.
    shown, left_out = features[:limit], max(0, len(features) - limit)
    rate = differential["false_discovery_rate"]
    # Labelling every selected feature crowds the middle of the plot with names of features that
    # are not significant. The names earn their place by q-value, and only the first few do.
    wanted = {
        feature["feature_id"]
        for feature in shown
        if feature["feature_id"] in set(labelled) and feature["q_value"] <= rate
    }
    ranked = sorted(
        wanted, key=lambda name: next(f["q_value"] for f in shown if f["feature_id"] == name)
    )[:_LABELS]
    wanted = set(ranked)
    # Two features with nearly the same q sit nearly on top of each other, and so did their
    # names. Alternating above and below by rank pulls neighbours apart.
    below = {name for position, name in enumerate(ranked) if position % 2}
    values = [
        {
            "Feature": feature["feature_id"],
            "log2 fold change": feature["log2_fold_change"],
            "Significance": -math.log10(max(feature["q_value"], 1e-300)),
            "q-value": feature["q_value"],
            "Significant": "q <= " + f"{rate:g}" if feature["q_value"] <= rate else f"q > {rate:g}",
            "Label": feature["feature_id"] if feature["feature_id"] in wanted else "",
            "Under": feature["feature_id"] in below,
        }
        for feature in shown
    ]
    subtitle = (
        f"{differential['significant_features']} of {differential['tested_features']} tested "
        f"features differ at a false discovery rate of {rate:g}. {differential['method']}"
        + (
            f", adjusted for {', '.join(differential['adjusted_for'])}"
            if differential.get("adjusted_for")
            else ""
        )
        + "."
    )
    if left_out:
        subtitle += f" The {left_out} least significant features are not drawn."
    spec = _base(
        f"Volcano: {differential['positive_units']} against {differential['negative_units']} units",
        subtitle,
        values,
    )
    spec["layer"] = [
        {
            # Needs its own data. Sharing the volcano's draws the line once per feature.
            "data": {"values": [{"level": -math.log10(rate)}]},
            # Across the whole panel, not just the span of the data: the threshold holds
            # everywhere, and a line that stops reads as one that only applies where it is drawn.
            "mark": {"type": "rule", "color": GUIDE, "strokeDash": [4, 4]},
            "encoding": {
                "x": {"value": 0},
                "x2": {"value": "width"},
                "y": {"field": "level", "type": "quantitative"},
            },
        },
        {
            "mark": {"type": "circle", "size": 40, "opacity": 0.7},
            "params": _zoom("volcano_zoom"),
            "encoding": {
                "color": {
                    "field": "Significant",
                    "type": "nominal",
                    # Name the domain, or the first colour goes to whatever value happens to be
                    # there.
                    "scale": {
                        "domain": [f"q <= {rate:g}", f"q > {rate:g}"],
                        "range": [ACCENT, MUTED],
                    },
                    "legend": {"title": None},
                },
                "tooltip": [
                    {"field": "Feature", "type": "nominal"},
                    {"field": "log2 fold change", "type": "quantitative", "format": ".3f"},
                    {"field": "q-value", "type": "quantitative", "format": ".3g"},
                ],
            },
        },
        {
            # Keeps names inside the frame. Has to go on the mark; it's ignored in the encoding.
            "mark": {
                "type": "text",
                "dy": {"expr": "datum.Under ? 14 : -9"},
                "fontSize": 10,
                "clip": False,
                "align": {"expr": "datum['log2 fold change'] > 0 ? 'right' : 'left'"},
                "dx": {"expr": "datum['log2 fold change'] > 0 ? -4 : 4"},
            },
            "transform": [{"filter": "datum.Label !== ''"}],
            "encoding": {"text": {"field": "Label", "type": "nominal"}},
        },
    ]
    spec["encoding"] = {
        "x": {
            "field": "log2 fold change",
            "type": "quantitative",
            "scale": {"nice": True, "padding": 30},
            "title": "log2 fold change (positive class over negative)",
        },
        "y": {
            "field": "Significance",
            "type": "quantitative",
            "title": "-log10 q-value",
        },
    }
    return Figure(
        key="volcano",
        title=spec["title"]["text"],
        spec=spec,
        note=(
            "The dashed line is the false discovery rate the run used. A large fold change with a "
            "large q-value is noise in a small group, not a finding."
        ),
    )


def projection(pca: Mapping[str, Any], colour_by: str = "groups") -> Figure | None:
    """First two principal components, coloured by class or batch."""
    coordinates = pca.get("coordinates") or []
    labels = pca.get(colour_by) or []
    if len(coordinates) < 3 or len(coordinates[0]) < 2:
        return None
    ratio = pca.get("explained_variance_ratio") or [0.0, 0.0]
    naming = {"groups": "Class", "batches": "Batch"}[colour_by]
    values = [
        {
            "PC1": point[0],
            "PC2": point[1],
            "Sample": str(name),
            naming: str(labels[index]) if index < len(labels) else "not stated",
        }
        for index, (name, point) in enumerate(zip(pca["sample_ids"], coordinates, strict=False))
    ]
    spec = _base(
        f"Samples projected onto their first two components, by {naming.lower()}",
        f"{len(values)} samples. PC1 holds {ratio[0]:.1%} of the variance, PC2 {ratio[1]:.1%}. "
        "The projection is unsupervised: no label took part in it.",
        values,
    )
    spec["mark"] = {"type": "circle", "size": 90, "opacity": 0.8}
    spec["encoding"] = {
        "x": {"field": "PC1", "type": "quantitative", "title": f"PC1 ({ratio[0]:.1%})"},
        "y": {"field": "PC2", "type": "quantitative", "title": f"PC2 ({ratio[1]:.1%})"},
        "color": {
            "field": naming,
            "type": "nominal",
            "scale": _named(values, naming),
        },
        "tooltip": [
            {"field": "Sample", "type": "nominal"},
            {"field": naming, "type": "nominal"},
            {"field": "PC1", "type": "quantitative", "format": ".3f"},
            {"field": "PC2", "type": "quantitative", "format": ".3f"},
        ],
    }
    _isometric(spec, values, "PC1", "PC2")
    spec["params"] = [
        *_zoom("projection_zoom"),
        {"name": "pick", "select": {"type": "point", "fields": [naming]}, "bind": "legend"},
    ]
    return Figure(
        key=f"projection_by_{colour_by}",
        title=spec["title"]["text"],
        spec=spec,
        note=(
            "Click the legend to isolate one group. Two components of many: samples far apart "
            "here are genuinely different, but samples close together need not be alike."
        ),
    )


def heatmap(block: Mapping[str, Any]) -> Figure | None:
    """Selected features by sample, standardised."""
    features, samples = block.get("features") or [], block.get("sample_ids") or []
    if not features or not samples:
        return None
    groups = block.get("groups") or []
    values = [
        {
            "Feature": feature,
            "Sample": sample,
            "Value": block["values"][row][column],
            "Class": groups[column] if column < len(groups) else "not stated",
        }
        for row, feature in enumerate(features)
        for column, sample in enumerate(samples)
    ]
    # One extreme sample would otherwise take the whole colour range and leave the rest white.
    magnitudes = sorted(abs(point["Value"]) for point in values)
    extreme = round(magnitudes[int(0.98 * (len(magnitudes) - 1))], 1) or 1.0
    beyond = sum(1 for size in magnitudes if size > extreme)
    spec = _base(
        f"{len(features)} features across {len(samples)} samples",
        f"{block['scale'].capitalize()}. Rows and columns are ordered by how they cluster, not "
        f"alphabetically. Samples: {block['source']}."
        + (
            f" {beyond} of {len(values)} values lie beyond \u00b1{extreme:g} and are drawn at the "
            "end of the colour range."
            if beyond
            else ""
        ),
        values,
    )
    sample_axis = {
        "field": "Sample",
        "type": "nominal",
        "sort": list(samples),
        "axis": {"labels": len(samples) <= 40, "title": "Sample", "ticks": False},
    }
    heat = {
        "mark": {"type": "rect"},
        "height": max(200, 14 * len(features)),
        "width": "container",
        "encoding": {
            "x": sample_axis,
            "y": {
                "field": "Feature",
                "type": "nominal",
                "sort": list(features),
                "axis": {"title": "Feature", "ticks": False},
            },
            "color": {
                "field": "Value",
                "type": "quantitative",
                "scale": {
                    "scheme": "redblue",
                    "reverse": True,
                    "domain": [-extreme, extreme],
                    "clamp": True,
                },
                "legend": {"title": "SD from mean"},
            },
            "tooltip": [
                {"field": "Feature", "type": "nominal"},
                {"field": "Sample", "type": "nominal"},
                {"field": "Class", "type": "nominal"},
                {"field": "Value", "type": "quantitative", "format": ".2f"},
            ],
        },
    }
    strip = {
        # The class of each column, above the block: without it the picture shows that the
        # samples fall into two groups but not which group is which.
        "data": {
            "values": [
                {"Sample": sample, "Class": groups[column] if column < len(groups) else "?"}
                for column, sample in enumerate(samples)
            ]
        },
        "mark": {"type": "rect"},
        "height": 14,
        "width": "container",
        "encoding": {
            "x": {**sample_axis, "axis": None},
            "color": {
                "field": "Class",
                "type": "nominal",
                "scale": {"range": [ACCENT, CONTRAST, MUTED]},
                "legend": {"title": "Class"},
            },
            "tooltip": [
                {"field": "Sample", "type": "nominal"},
                {"field": "Class", "type": "nominal"},
            ],
        },
    }
    spec.pop("height", None)
    spec.pop("width", None)
    spec["vconcat"] = [strip, heat]
    spec["spacing"] = 4
    spec["resolve"] = {"scale": {"color": "independent"}}
    return Figure(
        key="heatmap",
        title=spec["title"]["text"],
        spec=spec,
        note=(
            "Each feature is standardised across the samples shown, so a colour compares a sample "
            "with the other samples of that feature, never one feature with another."
        ),
    )


def ordination(result: Mapping[str, Any]) -> Figure | None:
    places = (result.get("ordination") or {}).get("coordinates") or {}
    if len(places) < 3:
        return None
    ordination_result = result["ordination"]
    group_of = {sample["sample_id"]: sample["group"] for sample in result.get("diversity") or []}
    values = [
        {
            "Axis 1": point[0],
            "Axis 2": point[1] if len(point) > 1 else 0.0,
            "Sample": sample,
            "Group": group_of.get(sample, "not stated"),
        }
        for sample, point in places.items()
    ]
    shares = ordination_result.get("explained_fraction") or [0.0, 0.0]
    separation = result.get("separation") or {}
    measured = (
        f" {separation['test']}: pseudo-F {separation['pseudo_f']:.2f}, "
        f"R2 {separation['r_squared']:.3f}, p {separation['p_value']:.3f} over "
        f"{separation['permutations']} permutations."
        if separation
        else ""
    )
    negative = ordination_result.get("negative_eigenvalue_fraction", 0.0)
    spec = _base(
        f"{ordination_result['method']} of {len(values)} samples",
        f"Axis 1 holds {shares[0]:.1%} of the variation, axis 2 "
        f"{shares[1] if len(shares) > 1 else 0:.1%}.{measured} "
        + _eigenvalue_note(negative, "dissimilarity"),
        values,
    )
    spec["mark"] = {"type": "circle", "size": 90, "opacity": 0.8}
    spec["encoding"] = {
        "x": {"field": "Axis 1", "type": "quantitative", "title": f"Axis 1 ({shares[0]:.1%})"},
        "y": {
            "field": "Axis 2",
            "type": "quantitative",
            "title": f"Axis 2 ({shares[1] if len(shares) > 1 else 0:.1%})",
        },
        "color": {
            "field": "Group",
            "type": "nominal",
            "scale": _named(values, "Group"),
        },
        "tooltip": [
            {"field": "Sample", "type": "nominal"},
            {"field": "Group", "type": "nominal"},
            {"field": "Axis 1", "type": "quantitative", "format": ".3f"},
            {"field": "Axis 2", "type": "quantitative", "format": ".3f"},
        ],
    }
    _isometric(spec, values, "Axis 1", "Axis 2")
    spec["params"] = [
        *_zoom("ordination_zoom"),
        {"name": "group", "select": {"type": "point", "fields": ["Group"]}, "bind": "legend"},
    ]
    return Figure(
        key="ordination",
        title=spec["title"]["text"],
        spec=spec,
        note=(
            "Distance on the page stands for dissimilarity between communities. Groups that "
            "overlap here are not separated by the test either."
        ),
    )


def sampling_fraction(result: Mapping[str, Any]) -> Figure | None:
    """What the bias-corrected test took off each sample before it compared anything."""
    fractions = result.get("sampling_fraction_by_sample") or {}
    if len(fractions) < 4:
        return None
    group_of = {sample["sample_id"]: sample["group"] for sample in result.get("diversity") or []}
    seen: dict[str, int] = {}
    values = []
    for name, value in fractions.items():
        group = group_of.get(str(name), "all samples")
        # Spread within the group, not across the cohort: offsetting by the sample's own name
        # would push one group to the left of its band and the other to the right.
        seen[group] = seen.get(group, 0) + 1
        values.append(
            {
                "Sample": str(name),
                "Group": group,
                "Fraction": float(value),
                "Place": f"{seen[group]:03d}",
            }
        )
    spread = result.get("sampling_fraction_spread")
    measured = f" The widest gap between two of them is {float(spread):.2f}." if spread else ""
    spec = _base(
        "Sampling fraction removed per sample",
        f"{len(values)} samples, in log2.{measured} A sample sits where its log counts sat "
        "against the cohort's, so the number is a scale and not an abundance. If one group's "
        "fractions sit apart from another's, the test has taken a whole group's scale off, "
        "which only holds if most taxa in it did not change.",
        values,
    )
    spec["layer"] = [
        {
            "mark": {"type": "point", "filled": True, "size": 60, "opacity": 0.7},
            "encoding": {
                "xOffset": {"field": "Place", "type": "nominal"},
                "tooltip": [
                    {"field": "Sample", "type": "nominal"},
                    {"field": "Group", "type": "nominal"},
                    {"field": "Fraction", "type": "quantitative", "format": ".2f"},
                ],
            },
        },
        {
            "mark": {"type": "tick", "thickness": 3, "size": 46},
            "encoding": {
                "y": {"field": "Fraction", "type": "quantitative", "aggregate": "median"},
                "color": {"value": "#333333"},
            },
        },
        {
            # Zero is where a sample sat exactly at the cohort's middle. It needs its own x,
            # or the band scale draws it inside one group's column and it disappears.
            "mark": {"type": "rule", "strokeDash": [4, 4], "opacity": 0.5},
            "encoding": {
                "y": {"datum": 0},
                "x": {"value": 0},
                "x2": {"value": "width"},
                "color": {"value": "#888888"},
            },
        },
    ]
    spec["encoding"] = {
        "x": {"field": "Group", "type": "nominal", "title": None, "axis": {"labelAngle": 0}},
        "y": {
            "field": "Fraction",
            "type": "quantitative",
            "scale": {"zero": False},
            "title": "Sampling fraction (log2)",
        },
        "color": {"field": "Group", "type": "nominal", "legend": None},
    }
    return Figure(
        key="sampling_fraction",
        title=spec["title"]["text"],
        spec=spec,
        note=(
            "The median of each group is marked. The dashed line is the cohort's middle, not "
            "a measurement."
        ),
    )


# A colour scale with no domain hands colours out in whatever order the rows arrive in, so one
# group can be teal in one figure of a report and amber in the next.
def _named(values: Sequence[Mapping[str, Any]], field: str) -> dict[str, Any]:
    names = sorted(
        {str(row[field]) for row in values if row.get(field) is not None}, key=_cluster_order
    )
    return {"domain": names, "range": list(_range_for(names))[: len(names)]}


# Result fields are named in code, and "observed_taxa" read straight into a figure's title.
def _said(name: str) -> str:
    return name.replace("_", " ").capitalize()


def diversity(result: Mapping[str, Any], metric: str = "shannon") -> Figure | None:
    samples = result.get("diversity") or []
    if len(samples) < 4 or metric not in (samples[0] if samples else {}):
        return None
    seen: dict[str, int] = {}
    values = []
    for sample in samples:
        # Spread within the group. Offsetting by the sample's own name shares one scale across
        # the cohort, which pushes the first group to the left of its band and the last to the
        # right, and the group's mean then looks off-centre against its own points.
        seen[sample["group"]] = seen.get(sample["group"], 0) + 1
        values.append(
            {
                "Group": sample["group"],
                "Value": sample[metric],
                "Sample": sample["sample_id"],
                "Place": f"{seen[sample['group']]:04d}",
            }
        )
    comparison = next(
        (item for item in result.get("diversity_comparisons") or [] if item["metric"] == metric),
        None,
    )
    # A result stored before a field existed does not carry it, and these figures are drawn
    # from the stored result, so anything the schema gives a default is read with one here too.
    # Seven microbiome runs from December 22nd and 23rd have no `test` key at all.
    measured = (
        f" {comparison.get('test', 'Welch t-test')}: p {comparison['p_value']:.3f}, one value per "
        f"{comparison.get('unit', 'sample')}."
        if comparison
        else ""
    )
    spec = _base(
        f"{_said(metric)} diversity by group",
        f"{len(values)} samples.{measured} Every sample is drawn, not only the summary, because "
        "a difference in means over a handful of samples is worth seeing in full.",
        values,
    )
    spec["layer"] = [
        {
            "mark": {"type": "point", "filled": True, "size": 60, "opacity": 0.7},
            "encoding": {
                "xOffset": {"field": "Place", "type": "nominal"},
                "tooltip": [
                    {"field": "Sample", "type": "nominal"},
                    {"field": "Group", "type": "nominal"},
                    {"field": "Value", "type": "quantitative", "format": ".3f"},
                ],
            },
        },
        {
            # The colour is set in the encoding, not on the mark: a mark colour loses to the
            # group colour inherited from the top level, and the mean would be invisible.
            "mark": {"type": "tick", "thickness": 3, "size": 46},
            "encoding": {
                "y": {"field": "Value", "type": "quantitative", "aggregate": "mean"},
                "color": {"value": "#333333"},
            },
        },
    ]
    spec["encoding"] = {
        "x": {"field": "Group", "type": "nominal", "title": None, "axis": {"labelAngle": 0}},
        "y": {
            "field": "Value",
            "type": "quantitative",
            # Padding: a point sits on its value, so the highest and lowest samples were drawn
            # half outside the frame.
            "scale": {"zero": False, "padding": 12},
            "title": f"{_said(metric)} index",
        },
        "color": {
            "field": "Group",
            "type": "nominal",
            "scale": _named(values, "Group"),
            "legend": None,
        },
    }
    return Figure(
        key=f"diversity_{metric}",
        title=spec["title"]["text"],
        spec=spec,
        note=(
            "The black tick is the group's mean. Rarefaction makes these values depend on the "
            "seed the run used."
        ),
    )


def group_spread(result: Mapping[str, Any]) -> Figure | None:
    """Every sample's distance to the centre it was tested against, which is what PERMDISP's
    p-value is an average of.
    """
    spread = result.get("dispersion") or {}
    samples = list(spread.get("samples") or [])
    if len(samples) < 6:
        return None
    seen: dict[str, int] = {}
    values = []
    for sample in samples:
        seen[sample["group"]] = seen.get(sample["group"], 0) + 1
        values.append(
            {
                "Group": sample["group"],
                "Distance": sample["distance"],
                "Sample": sample["sample_id"],
                "Level": sample.get("level") or "all samples",
                "Place": f"{seen[sample['group']]:04d}",
            }
        )
    held = list(spread.get("adjusted_for") or [])
    cells = bool(spread.get("cell_centres"))
    centre = "its own group and covariate level" if held and cells else "its own group"
    spec = _base(
        "How far each sample sits from its group's centre",
        f"{len(values)} samples, each one's distance to the centre of {centre} in the ordination "
        f"space. {spread.get('test', 'PERMDISP')}: p {float(spread.get('p_value', 1.0)):.3f}. A "
        "group spread wide here can separate from another without any taxon differing in the "
        "same direction across its samples.",
        values,
    )
    tooltip = [
        {"field": "Sample", "type": "nominal"},
        {"field": "Group", "type": "nominal"},
        {"field": "Distance", "type": "quantitative", "format": ".3f"},
    ]
    if held:
        tooltip.insert(2, {"field": "Level", "type": "nominal", "title": ", ".join(held)})
    spec["layer"] = [
        {
            "mark": {"type": "point", "filled": True, "size": 60, "opacity": 0.7},
            "encoding": {
                "xOffset": {"field": "Place", "type": "nominal"},
                "tooltip": tooltip,
            },
        },
        {
            "mark": {"type": "tick", "thickness": 3, "size": 46},
            "encoding": {
                "y": {"field": "Distance", "type": "quantitative", "aggregate": "mean"},
                "color": {"value": "#333333"},
            },
        },
    ]
    # Coloured by the covariate where one is held still, because the question the colour answers
    # is whether one level sits further out than the other; by group otherwise, which the x axis
    # already says, so that legend is dropped.
    colour: dict[str, Any] = (
        {
            "field": "Level",
            "type": "nominal",
            "title": ", ".join(held),
            "scale": {"range": [ACCENT, CONTRAST, MUTED]},
        }
        if held
        else {
            "field": "Group",
            "type": "nominal",
            "scale": {"range": [ACCENT, CONTRAST, MUTED]},
            "legend": None,
        }
    )
    spec["encoding"] = {
        "x": {"field": "Group", "type": "nominal", "title": None, "axis": {"labelAngle": 0}},
        "y": {
            "field": "Distance",
            "type": "quantitative",
            "scale": {"zero": False},
            "title": "Distance to its centre",
        },
        "color": colour,
    }
    return Figure(
        key="group_spread",
        title=spec["title"]["text"],
        spec=spec,
        note=(
            "The black tick is the group's mean, which is the number the report quotes. The "
            "distances come from the real axes of the ordination; a cohort whose dissimilarity "
            "sits partly on imaginary axes has some of its spread left out of this picture."
            + (
                " The labels were drawn within the covariate, so a level sitting further out "
                "than the other does not by itself make the groups differ."
                if held
                else ""
            )
        ),
    )


def differential_taxa(result: Mapping[str, Any], limit: int = 25) -> Figure | None:
    taxa = [taxon for taxon in result.get("differences") or [] if taxon.get("q_value") is not None][
        :limit
    ]
    if not taxa:
        return None
    groups = result.get("groups") or []
    naming = f"{groups[0]} over {groups[1]}" if len(groups) >= 2 else "first group over second"
    rate = 0.05
    values = [
        {
            "Taxon": taxon["taxon_id"],
            "Difference": taxon["difference"],
            "q-value": taxon["q_value"],
            "Prevalence": taxon["prevalence"],
            "Effect size": taxon["effect_size"],
            "Status": "reported in blank controls"
            if taxon.get("reported_contaminant")
            else ("q <= 0.05" if taxon["q_value"] <= rate else "q > 0.05"),
        }
        for taxon in taxa
    ]
    spec = _base(
        f"Taxa that differ most: {naming}",
        f"The {len(values)} smallest q-values of "
        f"{len(result.get('differences') or [])} taxa tested. Centred log-ratio values, so a "
        "difference is a ratio of ratios and not a change in abundance.",
        values,
    )
    spec["height"] = max(200, 18 * len(values))
    spec["mark"] = {"type": "bar"}
    spec["encoding"] = {
        "y": {
            "field": "Taxon",
            "type": "nominal",
            "sort": {"field": "Difference", "order": "descending"},
            "title": None,
        },
        "x": {
            "field": "Difference",
            "type": "quantitative",
            # Bars run both ways from zero, so neither end is anchored and the longest one lands
            # on the frame.
            "scale": {"domain": _roomy([row["Difference"] for row in values])},
            "title": f"Difference in centred log-ratio ({naming})",
        },
        "color": {
            "field": "Status",
            "type": "nominal",
            "scale": _shown(
                ["q <= 0.05", "q > 0.05", "reported in blank controls"],
                [ACCENT, MUTED, CONTRAST],
                values,
                "Status",
            ),
            "legend": {"title": None},
        },
        "tooltip": [
            {"field": "Taxon", "type": "nominal"},
            {"field": "Difference", "type": "quantitative", "format": ".3f"},
            {"field": "q-value", "type": "quantitative", "format": ".3g"},
            {"field": "Effect size", "type": "quantitative", "format": ".2f"},
            {"field": "Prevalence", "type": "quantitative", "format": ".2f"},
        ],
    }
    return Figure(
        key="differential_taxa",
        title=spec["title"]["text"],
        spec=spec,
        note=(
            "A taxon reported in blank controls elsewhere is marked. That is not a judgement "
            "about this study, only a reason to look closer."
        ),
    )


def property_space(result: Mapping[str, Any]) -> Figure | None:
    """Weight against logP, with the Lipinski box."""
    compounds = result.get("descriptors") or []
    if len(compounds) < 2:
        return None
    values = [
        {
            "Compound": compound["compound_id"],
            "Molecular weight": compound["molecular_weight"],
            "logP": compound["log_p"],
            "Drug likeness": compound["drug_likeness"],
            "Rule of five": "passes"
            if compound["lipinski_violations"] == 0
            else f"{compound['lipinski_violations']} violations",
        }
        for compound in compounds
    ]
    heaviest = max(point["Molecular weight"] for point in values)
    greasiest = max(point["logP"] for point in values)
    # Drawing the limits around data that comes nowhere near them squashes every point into one
    # corner. The limits are then stated in words instead, which says the same thing.
    near = heaviest > 0.8 * _LIPINSKI_WEIGHT or greasiest > 0.8 * _LIPINSKI_LOGP
    spec = _base(
        f"Molecular weight against logP, {len(values)} compounds",
        f"{result.get('lipinski_passing', 0)} compounds break no rule of five. logP is the "
        "Wildman-Crippen estimate, computed from the structure, not a measurement. "
        + (
            "The dashed lines are the rule of five's limits on these two properties."
            if near
            else f"No compound comes near the rule's limits of {_LIPINSKI_WEIGHT:g} daltons and "
            f"logP {_LIPINSKI_LOGP:g}, so they are not drawn: the heaviest here is "
            f"{heaviest:.0f} daltons."
        ),
        values,
    )
    limits = [
        {
            "data": {
                "values": [
                    {"x": 0.0, "y": float(_LIPINSKI_LOGP)},
                    {"x": float(_LIPINSKI_WEIGHT), "y": float(_LIPINSKI_LOGP)},
                ]
            },
            "mark": {"type": "line", "color": GUIDE, "strokeDash": [4, 4]},
            "encoding": {
                "x": {"field": "x", "type": "quantitative"},
                "y": {"field": "y", "type": "quantitative"},
            },
        },
        {
            "data": {
                "values": [
                    {"x": float(_LIPINSKI_WEIGHT), "y": float(-_LIPINSKI_LOGP)},
                    {"x": float(_LIPINSKI_WEIGHT), "y": float(_LIPINSKI_LOGP)},
                ]
            },
            "mark": {"type": "line", "color": GUIDE, "strokeDash": [4, 4]},
            "encoding": {
                "x": {"field": "x", "type": "quantitative"},
                "y": {"field": "y", "type": "quantitative"},
            },
        },
    ]
    spec["layer"] = [
        *(limits if near else []),
        {
            "mark": {"type": "circle", "size": 70, "opacity": 0.75},
            "params": _zoom("property_zoom"),
            "encoding": {
                "color": {
                    "field": "Rule of five",
                    "type": "nominal",
                    "scale": _shown(
                        ["passes", "1 violations", "2 violations", "3 violations"],
                        [ACCENT, CONTRAST, ALERT, MUTED],
                        values,
                        "Rule of five",
                    ),
                    "legend": {"title": "Rule of five"},
                },
                "tooltip": [
                    {"field": "Compound", "type": "nominal"},
                    {"field": "Molecular weight", "type": "quantitative", "format": ".1f"},
                    {"field": "logP", "type": "quantitative", "format": ".2f"},
                    {"field": "Drug likeness", "type": "quantitative", "format": ".2f"},
                ],
            },
        },
    ]
    spec["encoding"] = {
        "x": {
            "field": "Molecular weight",
            "type": "quantitative",
            "scale": {"zero": False},
            "title": "Molecular weight (daltons)",
        },
        "y": {
            "field": "logP",
            "type": "quantitative",
            "scale": {"zero": False},
            "title": "logP (estimated)",
        },
    }
    return Figure(
        key="property_space",
        title=spec["title"]["text"],
        spec=spec,
        note=(
            "The rule of five describes oral drugs that reached the market. A compound outside "
            "the box is not a bad compound, only an unusual one for that route."
        ),
    )


def publication_trend(result: Mapping[str, Any]) -> Figure | None:
    """Records per year, with the split year marked."""
    years = result.get("per_year") or []
    if len(years) < 2:
        return None
    values = [{"Year": item["year"], "Records": item["record_count"]} for item in years]
    split = result.get("split_year")
    spec = _base(
        f"{result['record_count']} records by year",
        f"{result['earliest_year']} to {result['latest_year']}, "
        f"{result.get('with_abstract', 0)} with an abstract. A corpus fetched newest first is "
        "cut off at its oldest end, so a fall in early years can be the search rather than the "
        "field.",
        values,
    )
    spec["layer"] = [
        {
            "mark": {"type": "bar", "color": ACCENT},
            "encoding": {
                "tooltip": [
                    {"field": "Year", "type": "quantitative", "format": "d"},
                    {"field": "Records", "type": "quantitative", "format": "d"},
                ]
            },
        }
    ]
    if split is not None:
        spec["layer"].append(
            {
                "data": {
                    "values": [
                        {"at": split, "level": 0},
                        {"at": split, "level": max(point["Records"] for point in values)},
                    ]
                },
                "mark": {"type": "line", "color": CONTRAST, "strokeDash": [4, 4]},
                "encoding": {
                    "x": {"field": "at", "type": "quantitative"},
                    "y": {"field": "level", "type": "quantitative"},
                },
            }
        )
    spec["encoding"] = {
        "x": {"field": "Year", "type": "quantitative", "axis": {"format": "d"}, "title": "Year"},
        "y": {"field": "Records", "type": "quantitative", "title": "Records"},
    }
    return Figure(
        key="publication_trend",
        title=spec["title"]["text"],
        spec=spec,
        note=(
            "The dashed line is the year the corpus was split at, which is where the earlier and "
            "recent shares of each term are measured from."
        ),
    )


def figures_for(kind: str, result: Mapping[str, Any]) -> list[Figure]:
    """Every figure this result has the numbers for."""
    built: list[Figure | None] = []
    if kind == "survival_analysis":
        built += [
            survival_curves(result),
            competing_risks(result),
            hazard_ratios(result),
            hazard_over_time(result),
        ]
    if kind == "biomarker_discovery":
        primary = next(
            (
                model
                for model in result.get("models") or []
                if model["name"] == result.get("primary_model")
            ),
            None,
        )
        if primary is not None:
            name = primary["name"]
            labelled = [feature["feature_id"] for feature in primary.get("features") or []]
            built += [
                roc_curve(primary["held_out"], name),
                precision_recall_curve(primary["held_out"], name),
                calibration(primary["held_out"], name),
                confusion_matrix(primary["held_out"], name),
                feature_importance(result),
                subgroup_performance(result),
                volcano(result["differential"], labelled),
            ]
        built += [
            projection(result.get("pca") or {}),
            projection(result.get("pca") or {}, "batches"),
        ]
        if result.get("expression_block"):
            built.append(heatmap(result["expression_block"]))
            built.append(feature_distributions(result))
        built.append(group_balance(result.get("quality") or {}))
        built.append(sample_quality(result.get("quality") or {}))
    elif kind == "external_validation":
        name = result.get("model_name", "the model")
        built += [
            roc_curve(result.get("external") or {}, name),
            precision_recall_curve(result.get("external") or {}, name),
            calibration(result.get("external") or {}, name),
        ]
    elif kind == "microbiome_profile":
        built += [
            ordination(result),
            community_composition(result),
            diversity(result, "shannon"),
            diversity(result, "observed_taxa"),
            differential_taxa(result),
            group_spread(result),
            sampling_fraction(result),
            contamination_screen(result),
            taxon_shares(result),
        ]
    elif kind == "compound_profile":
        built += [
            property_space(result),
            similarity_map(result),
            cluster_tree(result),
            distance_map(result),
            scaffold_pictures(result),
            scaffold_shares(result),
        ]
    elif kind == "literature_profile":
        built += [publication_trend(result), term_network(result), journal_shares(result)]
    elif kind == "image_morphometry":
        built += [
            object_sizes(result),
            image_quality(result),
            measure_differences(result),
            field_position(result),
            illumination_field(result),
            object_tracks(result),
            object_growth(result),
        ]
    elif kind == "protein_sequence_analysis":
        built += [
            sequence_lengths(result),
            composition(result),
            sequence_map(result),
            distance_map(result),
        ]
    elif kind == "protein_structure_comparison":
        built.append(distance_map(result))
    elif kind == "compound_activity":
        built += [
            activity_fit(result),
            fold_scores(result),
            substitution_effects(result),
            substitution_pictures(result),
        ]
    elif kind == "compound_activity_validation":
        built.append(
            activity_fit(result, "Measured against predicted, on an independent compound set")
        )
    return [figure for figure in built if figure is not None]


def object_sizes(result: Mapping[str, Any], limit: int = 5000) -> Figure | None:
    """In micrometres where the scale is known."""
    objects = result.get("objects") or []
    if len(objects) < 2:
        return None
    group_of = {image["image"]: image.get("group") for image in result.get("images") or []}
    scaled = all(item.get("area_um2") is not None for item in objects)
    field = "area_um2" if scaled else "area"
    unit = "square micrometres" if scaled else "pixels"
    # Thinned, not truncated: the objects arrive image by image, so the first few thousand are
    # the first few images, which in a grouped study can be one group's images alone.
    step = max(-(-len(objects) // limit), 1)
    shown = objects[::step]
    values = [
        {
            "Area": item[field],
            "Group": group_of.get(item["image"]) or "all images",
            "Image": item["image"],
        }
        for item in shown
    ]
    counted = result.get("object_count") or len(objects)
    spec = _base(
        f"Object area over {counted} objects",
        f"Measured in {unit}."
        + (
            ""
            if scaled
            else " No physical scale is known for these images, so areas cannot be compared with "
            "another dataset's."
        )
        + (
            f" {len(values)} of them are drawn, taken evenly across the set."
            if len(values) < counted
            else ""
        ),
        values,
    )
    named = sorted({str(row["Group"]) for row in values})
    spec["mark"] = {"type": "bar", "opacity": 0.75}
    spec["encoding"] = {
        "x": {
            "field": "Area",
            "type": "quantitative",
            "bin": {"maxbins": 40},
            "title": f"Area ({unit})",
        },
        "y": {
            "aggregate": "count",
            "type": "quantitative",
            "title": "Objects",
            "axis": {"tickMinStep": 1},
        },
        "color": {
            "field": "Group",
            "type": "nominal",
            # Named and sorted, so a group keeps its colour between this figure and the next.
            "scale": {"domain": named, "range": list(_range_for(named))[: len(named)]},
        },
        "tooltip": [
            {"field": "Group", "type": "nominal"},
            {"aggregate": "count", "type": "quantitative", "title": "Objects"},
        ],
    }
    if len(named) > 1:
        # A row each rather than one stack. Stacked, the upper group's bars start wherever the
        # lower group's end, so its shape is the sum of two distributions and not its own; and
        # xOffset cannot help, because a binned axis is not a band scale. The rows share both
        # scales, so the two distributions are read off the same ruler.
        spec["spec"] = {
            # A width of its own: a facet child set to the container is laid out by Vega as it
            # pleases, and "columns" below is then ignored.
            "width": 340,
            "height": 170,
            "mark": spec.pop("mark"),
            "encoding": spec.pop("encoding"),
        }
        spec.pop("width", None)
        spec.pop("height", None)
        spec["facet"] = {"field": "Group", "type": "nominal", "columns": 2, "title": None}
    return Figure(
        key="object_sizes",
        title=spec["title"]["text"],
        spec=spec,
        note=(
            "Objects touching the border are left out by default, so the largest objects are "
            "under-counted: an object that runs off the frame is never measured."
            + (
                " Each group's bars start at zero, so the heights are counts of that group and "
                "not of the two together."
                if len(named) > 1
                else ""
            )
        ),
    )


_TRACKED_IMAGE_LIMIT = 40
# Objects drawn against their position in the field, at most. More than this and the cloud is
# ink rather than a measurement; the rest are thinned out evenly and the figure says so.
_FIELD_POINTS = 3_000
# The width a path drawing is given, in points; the height follows the image's own shape.
_TRACK_FRAME = 420


def _straight_line(across: Sequence[float], up: Sequence[float]) -> tuple[float, float, float]:
    """Slope, intercept and Pearson's r. By hand, to keep numpy out of this module."""
    count = len(across)
    mean_x = sum(across) / count
    mean_y = sum(up) / count
    spread_x = sum((value - mean_x) ** 2 for value in across)
    spread_y = sum((value - mean_y) ** 2 for value in up)
    together = sum((x - mean_x) * (y - mean_y) for x, y in zip(across, up, strict=True))
    slope = together / spread_x if spread_x > 0 else 0.0
    correlation = (
        together / math.sqrt(spread_x * spread_y) if spread_x > 0 and spread_y > 0 else 0.0
    )
    return slope, mean_y - slope * mean_x, correlation


def field_position(result: Mapping[str, Any], limit: int = _FIELD_POINTS) -> Figure | None:
    """Brightness against distance from the middle of the frame. A slope means you need a flat
    field.
    """
    objects = result.get("objects") or []
    shapes = {
        image.get("image"): (float(image.get("width") or 0), float(image.get("height") or 0))
        for image in result.get("images") or []
    }
    points: list[tuple[float, float, str]] = []
    for item in objects:
        width, height = shapes.get(item.get("image"), (0.0, 0.0))
        if width <= 0 or height <= 0:
            continue
        across = float(item["centroid_column"]) - width / 2
        down = float(item["centroid_row"]) - height / 2
        half_diagonal = math.hypot(width, height) / 2
        points.append(
            (math.hypot(across, down) / half_diagonal, float(item["mean_intensity"]), item["image"])
        )
    if len(points) < 3 or len({round(point[0], 6) for point in points}) < 2:
        # Objects that all sit at one distance from the middle say nothing about the field.
        return None
    # Thinned evenly rather than truncated: the objects arrive image by image, so the first
    # few thousand would be the first few images and not a sample of the field.
    step = max(len(points) // limit, 1)
    drawn = points[::step]
    away = [point[0] for point in drawn]
    bright = [point[1] for point in drawn]
    slope, intercept, correlation = _straight_line(away, bright)
    # A correlation alone misleads here: once a field is corrected the residual spread is
    # tiny and still correlates, so the figure states the size of the slope as well.
    level = sum(bright) / len(bright) or 1.0
    values = [
        {"Distance from centre": round(distance, 4), "Intensity": intensity, "Image": image}
        for distance, intensity, image in drawn
    ]
    fitted = [
        {
            "Distance from centre": edge,
            "Intensity": intercept + slope * edge,
            "Fit": "least squares",
        }
        for edge in (min(away), max(away))
    ]
    corrected = result.get("flat_field")
    spec = _base(
        "Object brightness against position in the field",
        f"Each of {len(drawn)} objects at its distance from the middle of its own frame, as a "
        "share of the half-diagonal, against its mean intensity. "
        + (
            f"These intensities are after division by the flat field {corrected}."
            if corrected
            else "No flat field was applied, so a slope here is the illumination as well as the "
            "sample."
        )
        + f" Between the object nearest the middle and the one furthest out the fitted line "
        f"changes by {slope * (max(away) - min(away)) / level:+.1%} of the mean intensity, "
        f"which is {level:.3f} (correlation {correlation:+.2f})."
        + (f" Thinned to every {step}th object of {len(points)}." if step > 1 else ""),
        values,
    )
    spec["layer"] = [
        {
            "mark": {"type": "point", "filled": True, "size": 22, "opacity": 0.45},
            # A layered specification may declare the zoom on one layer only: two layers with
            # the same parameter name are two signals of that name, which Vega refuses.
            "params": [{"name": "zoom", "select": "interval", "bind": "scales"}],
            "encoding": {
                "color": {"value": ACCENT},
                "tooltip": [
                    {"field": "Image", "type": "nominal"},
                    {"field": "Distance from centre", "type": "quantitative", "format": ".2f"},
                    {"field": "Intensity", "type": "quantitative", "format": ".3f"},
                ],
            },
        },
        {
            "data": {"values": fitted},
            "mark": {"type": "line", "strokeWidth": 2, "strokeDash": [6, 3]},
            "encoding": {"color": {"value": CONTRAST}, "tooltip": None},
        },
    ]
    spec["encoding"] = {
        "x": {
            "field": "Distance from centre",
            "type": "quantitative",
            "title": "Distance from the middle of the frame (share of the half-diagonal)",
            "scale": {"domain": [0, 1]},
        },
        "y": {
            "field": "Intensity",
            "type": "quantitative",
            "title": "Mean intensity inside the object",
            # Kept at zero on purpose. Cropped to the cloud, a drift of a couple of per cent
            # fills the panel and reads as a broken instrument. The size is in the subtitle.
            "scale": {"zero": True},
        },
    }
    return Figure(
        key="field_position",
        title="Brightness against position in the field",
        spec=spec,
        note=(
            "A slope means the same object reads differently depending on where in the frame it "
            "sat, which a measured flat field divides out. A flat cloud is what a corrected run, "
            "or an evenly lit instrument, looks like. The axis starts at zero, so a cloud that "
            "looks flat here can still hold the drift the subtitle gives in per cent."
        ),
    )


def illumination_field(result: Mapping[str, Any]) -> Figure | None:
    """The measured gain, as block averages."""
    grid = result.get("illumination_profile") or []
    if not grid or not grid[0]:
        return None
    values = [
        {
            "Column block": column,
            "Row block": row,
            "Gain": float(cell),
        }
        for row, band in enumerate(grid)
        for column, cell in enumerate(band)
    ]
    gains = [value["Gain"] for value in values]
    channel = result.get("illumination_profile_channel")
    spread = (max(gains) - min(gains)) / (sum(gains) / len(gains))
    spec = _base(
        "Illumination across the field",
        f"The gain measured from the flat field {result.get('flat_field')}, averaged into "
        f"{len(grid)} by {len(grid[0])} blocks and normalised to a mean of one"
        + (f", for channel {channel}" if channel is not None else "")
        + f". It spans {spread:.0%} of its own mean between the dimmest and brightest block. "
        "Every image was divided by the full field, not by these blocks.",
        values,
    )
    spec["mark"] = {"type": "rect", "tooltip": True}
    spec["encoding"] = {
        "x": {"field": "Column block", "type": "ordinal", "title": "Column", "axis": None},
        "y": {"field": "Row block", "type": "ordinal", "title": "Row", "axis": None},
        "color": {
            "field": "Gain",
            "type": "quantitative",
            "scale": {"range": [INK, ACCENT, CONTRAST], "domain": [min(gains), 1.0, max(gains)]},
            "legend": {"title": "Gain (1 = mean)"},
        },
        "tooltip": [
            {"field": "Row block", "type": "ordinal"},
            {"field": "Column block", "type": "ordinal"},
            {"field": "Gain", "type": "quantitative", "format": ".3f"},
        ],
    }
    spec["width"] = {"step": 14}
    spec["height"] = {"step": 14}
    # Without this the bottom row of blocks sits flush against the edge of the drawing, which
    # reads as a row cut off rather than as the edge of the field.
    spec["padding"] = {"left": 5, "top": 5, "right": 5, "bottom": 12}
    return Figure(
        key="illumination_field",
        title="Illumination across the field",
        spec=spec,
        note=(
            "A gain above one is a part of the field the instrument lit brightly, which the "
            "correction divides down. The blocks are averages of the measured field; the field "
            "is in the dataset."
        ),
    )


def object_growth(result: Mapping[str, Any], limit: int = _TRACKED_IMAGE_LIMIT) -> Figure | None:
    """Each tracked object's area against the frames it was seen in, with its own fitted rate.

    The summary is one number per object and a test over those numbers; this is the only way to
    see whether a rate is a steady change, a jump between two frames, or one strange moment.
    """
    growth = result.get("growth")
    tracks = [
        track
        for track in result.get("tracks") or []
        if track.get("areas")
        and track.get("seen_in")
        and track.get("area_per_frame_px") is not None
    ]
    if growth is None or len(tracks) < 2:
        return None
    drawn = tracks[:limit]
    scaled = all(track.get("mean_step_um") is not None for track in drawn)
    values = [
        {
            "Frame": frame,
            "Area": area,
            "Track": f"{track['image']} #{track['identifier']}",
            "Rate": track["area_per_frame_px"],
            "Image": track["image"],
        }
        for track in drawn
        for frame, area in zip(track["seen_in"], track["areas"], strict=True)
    ]
    rate = float(growth["median_area_per_frame_px"])
    direction = "grew" if rate > 0 else "shrank"
    others = len(tracks) - len(drawn)
    spec = _base(
        f"Area over the frames, for {len(drawn)} objects",
        f"One line per object, coloured by the rate fitted to that line alone. The median object "
        f"{direction} by {abs(rate):.2f} pixels of area a frame, and over the "
        f"{growth['tracks']} objects long enough to fit, that rate differs from nothing with "
        f"p = {float(growth['p_value']):.3g}. A line that steps rather than slopes is a "
        "segmentation that changed its mind, not an object that changed size."
        + (f" {others} shorter tracks are not drawn." if others > 0 else "")
        + (
            " A pixel size is known, but the areas are drawn in pixels, as the rate is."
            if scaled
            else ""
        ),
        values,
    )
    rates = [float(track["area_per_frame_px"]) for track in drawn]
    furthest = max(abs(value) for value in rates) or 1.0
    # Only diverge where the objects actually go both ways; a legend showing a colour nothing
    # here has says there are shrinking objects when there are none.
    if min(rates) >= 0:
        colours, domain = [MUTED, ACCENT], [0.0, furthest]
    elif max(rates) <= 0:
        colours, domain = [CONTRAST, MUTED], [-furthest, 0.0]
    else:
        colours, domain = [CONTRAST, MUTED, ACCENT], [-furthest, 0.0, furthest]
    spec["layer"] = [
        {
            "mark": {"type": "line", "strokeWidth": 1.5, "opacity": 0.8, "point": False},
            "encoding": {
                "color": {
                    "field": "Rate",
                    "type": "quantitative",
                    "scale": {"range": colours, "domain": domain},
                    "legend": {"title": "Pixels a frame"},
                },
                "detail": {"field": "Track", "type": "nominal"},
                "order": {"field": "Frame", "type": "quantitative"},
            },
        },
        {
            "mark": {"type": "point", "filled": True, "size": 14, "opacity": 0.45},
            "encoding": {
                "color": {
                    "field": "Rate",
                    "type": "quantitative",
                    "scale": {"range": colours, "domain": domain},
                    "legend": None,
                },
            },
        },
    ]
    spec["encoding"] = {
        "x": {
            "field": "Frame",
            "type": "quantitative",
            "title": "Frame",
            "scale": {"zero": False},
            # Frames are counted, so halves on the axis would be moments that do not exist.
            "axis": {"tickMinStep": 1, "format": "d"},
        },
        "y": {
            "field": "Area",
            "type": "quantitative",
            "title": "Area (pixels)",
            "scale": {"zero": False},
        },
        "tooltip": [
            {"field": "Track", "type": "nominal"},
            {"field": "Frame", "type": "quantitative"},
            {"field": "Area", "type": "quantitative", "format": ".0f"},
            {"field": "Rate", "type": "quantitative", "format": ".2f", "title": "Pixels a frame"},
        ],
    }
    return Figure(
        key="object_growth",
        title=spec["title"]["text"],
        spec=spec,
        note=(
            "The rate is fitted to each object's own areas, so an object followed through few "
            "frames carries as much weight in the test as one followed through many."
        ),
    )


def object_tracks(result: Mapping[str, Any], limit: int = _TRACKED_IMAGE_LIMIT) -> Figure | None:
    """Paths in the image's own coordinates, for the image with the most tracks."""
    tracks = result.get("tracks") or []
    if not tracks:
        return None
    counts: dict[str, int] = {}
    for track in tracks:
        counts[track["image"]] = counts.get(track["image"], 0) + 1
    chosen = max(counts, key=lambda name: counts[name])
    drawn = [track for track in tracks if track["image"] == chosen][:limit]
    if not drawn:
        return None
    values = [
        {
            "Column": column,
            "Row": row,
            "Track": str(track["identifier"]),
            "Frame": track["first_frame"] + step,
            "Straightness": track["straightness"],
            "Frames": track["frames"],
        }
        for track in drawn
        for step, (row, column) in enumerate(zip(track["rows"], track["columns"], strict=True))
    ]
    others = len(counts) - 1
    shape = next(
        (image for image in result.get("images") or [] if image.get("image") == chosen), None
    )
    width = float(shape["width"]) if shape else 0.0
    height = float(shape["height"]) if shape else 0.0
    spec = _base(
        f"Paths of {len(drawn)} objects in {chosen}",
        "Each line is one object followed from frame to frame, drawn in the coordinates of the "
        "image. A link was refused beyond the run's maximum step, so a path that stops is an "
        "object that left the frame or was missed in a frame, not one that stood still."
        + (f" {others} other time series in this dataset are not drawn." if others > 0 else ""),
        values,
    )
    spec["layer"] = [
        {
            "mark": {"type": "line", "strokeWidth": 1.5, "opacity": 0.85},
            "encoding": {
                "color": {
                    "field": "Straightness",
                    "type": "quantitative",
                    "scale": {"range": [MUTED, ACCENT], "domain": [0, 1]},
                    "legend": {"title": "Straightness"},
                },
                "detail": {"field": "Track", "type": "nominal"},
                "order": {"field": "Frame", "type": "quantitative"},
            },
        },
        {
            "mark": {"type": "point", "filled": True, "size": 18},
            "transform": [{"filter": "datum.Frame == datum.Frame"}],
            "encoding": {
                "color": {
                    "field": "Straightness",
                    "type": "quantitative",
                    "scale": {"range": [MUTED, ACCENT], "domain": [0, 1]},
                    "legend": None,
                },
                "opacity": {"value": 0.5},
            },
        },
    ]
    if width > 0 and height > 0:
        # Keep the image's shape, or the paths get stretched.
        spec["width"] = _TRACK_FRAME
        spec["height"] = _TRACK_FRAME * height / width
    spec["encoding"] = {
        "x": {
            "field": "Column",
            "type": "quantitative",
            "title": "Column (pixels)",
            "scale": {"domain": [0, width]} if width > 0 else {"zero": False},
        },
        "y": {
            "field": "Row",
            "type": "quantitative",
            "title": "Row (pixels)",
            "scale": {"domain": [0, height], "reverse": True} if height > 0 else {"reverse": True},
        },
        "tooltip": [
            {"field": "Track", "type": "nominal"},
            {"field": "Frame", "type": "quantitative"},
            {"field": "Frames", "type": "quantitative", "title": "Frames followed"},
            {"field": "Straightness", "type": "quantitative", "format": ".2f"},
        ],
    }
    return Figure(
        key="object_tracks",
        title=spec["title"]["text"],
        spec=spec,
        note=(
            "Objects that merge or split are not followed through it, and a gap in a track is "
            "never closed, so a long path is evidence and a short one is not."
        ),
    )


def image_quality(result: Mapping[str, Any]) -> Figure | None:
    """Focus against signal-to-noise, to spot bad images."""
    images = result.get("images") or []
    if len(images) < 2:
        return None
    values = [
        {
            "Image": image["image"],
            "Focus": image["focus"],
            "Signal to noise": image["signal_to_noise"],
            "Saturated": image["saturated_fraction"],
            "Objects": image["object_count"],
            "Group": image.get("group") or "all images",
        }
        for image in images
    ]
    spec = _base(
        f"Image quality over {len(values)} images",
        "Focus is the variance of the Laplacian; signal to noise compares what is inside objects "
        "with what is outside. Neither has an absolute scale, so they say which images of this "
        "set are worse, not whether any is good.",
        values,
    )
    named = sorted({str(row["Group"]) for row in values})
    spec["mark"] = {"type": "circle", "size": 90, "opacity": 0.8}
    spec["encoding"] = {
        "x": {
            "field": "Focus",
            "type": "quantitative",
            # A log scale nices its domain out to whole powers of ten, which put a set whose
            # focus runs 0.0023 to 0.0026 inside a panel spanning 0.001 to 0.01, with the
            # differences between images squashed to nothing. The figure is about those
            # differences, so the domain holds the data and the padding is in pixels.
            "scale": {"zero": False, "type": "log", "nice": False, "padding": 14},
            "title": "Focus (variance of the Laplacian, log scale)",
        },
        "y": {
            "field": "Signal to noise",
            "type": "quantitative",
            "scale": {"zero": False, "padding": 14},
            "title": "Signal to noise",
        },
        "color": {
            "field": "Group",
            "type": "nominal",
            "scale": {"domain": named, "range": list(_range_for(named))[: len(named)]},
        },
        "size": {"field": "Objects", "type": "quantitative", "title": "Objects"},
        "tooltip": [
            {"field": "Image", "type": "nominal"},
            {"field": "Group", "type": "nominal"},
            {"field": "Focus", "type": "quantitative", "format": ".1f"},
            {"field": "Signal to noise", "type": "quantitative", "format": ".2f"},
            {"field": "Saturated", "type": "quantitative", "format": ".3f"},
            {"field": "Objects", "type": "quantitative", "format": "d"},
        ],
    }
    spec["params"] = _zoom("quality_zoom")
    return Figure(
        key="image_quality",
        title=spec["title"]["text"],
        spec=spec,
        note="An image far to the left is out of focus, and its objects are worth looking at.",
    )


def measure_differences(result: Mapping[str, Any]) -> Figure | None:
    comparisons = result.get("comparisons") or []
    if not comparisons:
        return None
    values = [
        {
            "Measure": item["measure"].replace("_", " "),
            "Relative difference": (
                (item["second_mean"] - item["first_mean"]) / abs(item["first_mean"])
                if item["first_mean"]
                else 0.0
            ),
            "First mean": item["first_mean"],
            "Second mean": item["second_mean"],
            "q-value": item["q_value"],
            "Status": (
                "not tested"
                if item["q_value"] is None
                else "q <= 0.05"
                if item["q_value"] <= 0.05
                else "q > 0.05"
            ),
        }
        for item in comparisons
    ]
    untested = sum(1 for item in values if item["Status"] == "not tested")
    spec = _base(
        f"{len(values)} measures compared between the groups",
        f"{result.get('first_group_images', 0)} images against "
        f"{result.get('second_group_images', 0)}. Welch's t-test over images with "
        "Benjamini-Hochberg correction. The bar is the change relative to the first group's "
        "mean, so measures in different units sit on one axis."
        + (
            f" {untested} could not be tested, because neither group varied or too few images "
            "carried the measure; their bars are drawn in grey without a q-value."
            if untested
            else ""
        ),
        values,
    )
    spec["height"] = max(180, 22 * len(values))
    spec["mark"] = {"type": "bar"}
    spec["encoding"] = {
        "y": {
            "field": "Measure",
            "type": "nominal",
            "sort": {"field": "Relative difference", "order": "descending"},
            "title": None,
        },
        "x": {
            "field": "Relative difference",
            "type": "quantitative",
            "axis": {"format": "%"},
            "title": "Change relative to the first group's mean",
        },
        "color": {
            "field": "Status",
            "type": "nominal",
            "scale": {
                "domain": ["q <= 0.05", "q > 0.05", "not tested"],
                "range": [ACCENT, MUTED, GUIDE],
            },
            "legend": {"title": None},
        },
        "tooltip": [
            {"field": "Measure", "type": "nominal"},
            {"field": "First mean", "type": "quantitative", "format": ".4g"},
            {"field": "Second mean", "type": "quantitative", "format": ".4g"},
            {"field": "q-value", "type": "quantitative", "format": ".3g"},
        ],
    }
    return Figure(
        key="measure_differences",
        title=spec["title"]["text"],
        spec=spec,
        note=(
            "One image is one observation, so a set of ten images is a sample of ten however "
            "many objects it holds. The measures drawn here are correlated with one another, "
            "which the correction does not know."
        ),
    )


def sequence_lengths(result: Mapping[str, Any]) -> Figure | None:
    sequences = result.get("descriptors") or []
    if len(sequences) < 2:
        return None
    values = [{"Sequence": item["identifier"], "Length": item["length"]} for item in sequences]
    lengths = sorted(point["Length"] for point in values)
    if lengths[0] == lengths[-1]:
        # One bin spanning the panel is a solid block of colour, not a distribution. A set where
        # every sequence is the same length has nothing here to read, and the lengths are in the
        # run's own table either way.
        return None
    middle = lengths[len(lengths) // 2]
    spec = _base(
        f"Length of {len(values)} sequences",
        f"From {lengths[0]} to {lengths[-1]} residues, median {middle}. A local alignment "
        "between sequences of very different length scores well on a short shared stretch, so a "
        "wide spread here is a reason to read the coverage column beside each hit.",
        values,
    )
    spec["mark"] = {"type": "bar", "color": ACCENT}
    spec["encoding"] = {
        "x": {
            "field": "Length",
            "type": "quantitative",
            "bin": {"maxbins": 30},
            "title": "Length (residues)",
        },
        # Whole sequences: without this the axis offers 0.5 and 1.5.
        "y": {
            "aggregate": "count",
            "type": "quantitative",
            "title": "Sequences",
            "axis": {"tickMinStep": 1},
        },
        "tooltip": [{"aggregate": "count", "type": "quantitative", "title": "Sequences"}],
    }
    return Figure(
        key="sequence_lengths",
        title=spec["title"]["text"],
        spec=spec,
        note="",
    )


def composition(result: Mapping[str, Any], limit: int = 60) -> Figure | None:
    sequences = (result.get("descriptors") or [])[:limit]
    if len(sequences) < 2:
        return None
    residues = sorted({residue for item in sequences for residue in item["composition"]})
    values = [
        {
            "Sequence": item["identifier"],
            "Residue": residue,
            "Share": item["composition"].get(residue, 0.0),
        }
        for item in sequences
        for residue in residues
    ]
    total = len(result.get("descriptors") or [])
    spec = _base(
        f"Residue composition of {len(sequences)} sequences",
        "Share of each sequence's residues."
        + (f" The first {limit} of {total} sequences are drawn." if total > len(sequences) else "")
        + " A sequence of one colour throughout is a low-complexity region, which inflates every "
        "similarity score it takes part in.",
        values,
    )
    spec["height"] = max(180, 14 * len(sequences))
    spec["mark"] = {"type": "rect"}
    spec["encoding"] = {
        "x": {"field": "Residue", "type": "nominal", "title": "Residue"},
        "y": {
            "field": "Sequence",
            "type": "nominal",
            "title": None,
            "axis": {"labels": len(sequences) <= 40},
        },
        "color": {
            "field": "Share",
            "type": "quantitative",
            "scale": {"scheme": "viridis"},
            "legend": {"title": "Share", "format": ".0%"},
        },
        "tooltip": [
            {"field": "Sequence", "type": "nominal"},
            {"field": "Residue", "type": "nominal"},
            {"field": "Share", "type": "quantitative", "format": ".1%"},
        ],
    }
    return Figure(
        key="composition",
        title=spec["title"]["text"],
        spec=spec,
        note="",
    )


# A dendrogram of more leaves than this is a smear: the arms are thinner than a pixel.
_TREE_LEAVES = 300
# Above this many leaves the names cannot be written beside them without overlapping.
_TREE_LABELS = 45


def cluster_tree(result: Mapping[str, Any]) -> Figure | None:
    """Dendrogram, with the cut drawn as a line."""
    merges = result.get("merges") or []
    if len(merges) < 2:
        return None
    children: dict[str, tuple[str, str]] = {}
    height_of: dict[str, float] = {}
    size_of: dict[str, int] = {}
    for index, merge in enumerate(merges):
        node = f"@{index}"
        children[node] = (merge["left"], merge["right"])
        height_of[node] = float(merge["distance"])
        size_of[node] = int(merge["size"])
    # A forest, not one tree: a cut can leave several roots, and a root is a node that is
    # nobody's child.
    inside = {child for pair in children.values() for child in pair}
    roots = [node for node in children if node not in inside]
    leaves: list[str] = []
    position: dict[str, float] = {}
    # A stack, not recursion: big trees go deeper than Python allows.
    for root in roots:
        stack: list[tuple[str, bool]] = [(root, False)]
        while stack:
            node, seen = stack.pop()
            if node not in children:
                position[node] = float(len(leaves))
                leaves.append(node)
            elif seen:
                position[node] = sum(position[child] for child in children[node]) / 2.0
            else:
                left, right = children[node]
                stack.extend([(node, True), (right, False), (left, False)])
    if not leaves or len(leaves) > _TREE_LEAVES:
        return None

    rows: list[dict[str, Any]] = []
    for node, (left, right) in children.items():
        distance = height_of[node]
        rows.append(
            {
                "kind": "join",
                "Distance": distance,
                "y": position[left],
                "y2": position[right],
                "Compounds": size_of[node],
                "Similarity": 1.0 - distance,
                "Joined": f"{_shorten(left)} and {_shorten(right)}",
            }
        )
        for child in (left, right):
            rows.append(
                {
                    "kind": "arm",
                    "Distance": height_of.get(child, 0.0),
                    "x2": distance,
                    "y": position[child],
                    "Compounds": size_of.get(child, 1),
                    "Similarity": 1.0 - distance,
                    "Joined": f"{_shorten(left)} and {_shorten(right)}",
                }
            )
    in_cluster: dict[str, int] = {}
    for index, members in enumerate(result.get("clusters") or []):
        for member in str(members).split("; "):
            in_cluster[member] = index
    for leaf in leaves:
        rows.append(
            {
                "kind": "leaf",
                "Distance": 0.0,
                "y": position[leaf],
                "Compound": leaf,
                "Cluster": f"{in_cluster[leaf] + 1}" if leaf in in_cluster else "ungrouped",
                "Alone": leaf not in in_cluster
                or len(str((result.get("clusters") or [])[in_cluster[leaf]]).split("; ")) == 1,
            }
        )
    cut = float(result.get("cut_height") or 0.0)
    if cut > 0:
        rows.append({"kind": "cut", "Distance": cut})

    names = [_shorten(leaf) for leaf in leaves]
    spec = _base(
        f"How {len(leaves)} compounds group together",
        "Average-linkage tree over one minus the Tanimoto similarity of the Morgan fingerprints. "
        "The height of a join is how dissimilar the two groups it joins are, averaged over their "
        "members, so a join far to the right is a pair of groups that share little."
        + (
            f" The dashed line is the cut at {cut:.2f}, which is where the reported clusters come"
            " from."
            if cut > 0
            else ""
        )
        + (
            ""
            if len(leaves) <= _TREE_LABELS
            else f" {len(leaves)} compounds is too many to name beside the leaves; the names are "
            "in the tooltip."
        ),
        rows,
    )
    spec["height"] = max(200, 14 * len(leaves))
    axis = {
        "title": None,
        "grid": False,
        "ticks": False,
        "domain": False,
        "values": list(range(len(leaves))),
        # The leaves sit at whole numbers, so the axis can name them from their own position.
        # Vega-Lite has no way to label a quantitative axis from another field.
        "labelExpr": f"{_js_array(names)}[datum.value]",
        "labels": len(leaves) <= _TREE_LABELS,
        # Every leaf is named or none is: Vega thins labels that would collide, and a tree
        # whose axis names one compound in five names nothing a reader can follow.
        "labelOverlap": False,
        "labelFontSize": 10 if len(leaves) > 25 else 11,
    }
    distance_axis = {"title": "Distance (1 - Tanimoto)", "grid": False}
    tooltip = [
        {"field": "Joined", "type": "nominal", "title": "Joins"},
        {"field": "Distance", "type": "quantitative", "format": ".3f"},
        {"field": "Similarity", "type": "quantitative", "format": ".3f"},
        {"field": "Compounds", "type": "quantitative"},
    ]
    spec["layer"] = [
        {
            "transform": [{"filter": "datum.kind == 'arm'"}],
            "mark": {"type": "rule", "color": GUIDE, "strokeWidth": 1},
            # The zoom lives on this layer alone: Vega refuses two signals of one name, and a
            # layered figure would otherwise declare the same selection once per layer.
            "params": _zoom("tree"),
            "encoding": {
                "x": {"field": "Distance", "type": "quantitative", "axis": distance_axis},
                "x2": {"field": "x2"},
                "y": {"field": "y", "type": "quantitative", "axis": axis},
                "tooltip": tooltip,
            },
        },
        {
            "transform": [{"filter": "datum.kind == 'join'"}],
            "mark": {"type": "rule", "color": GUIDE, "strokeWidth": 1},
            "encoding": {
                "x": {"field": "Distance", "type": "quantitative"},
                # Same axis on every layer, or Vega-Lite drops the labels when it merges them.
                "y": {"field": "y", "type": "quantitative", "axis": axis},
                "y2": {"field": "y2"},
                "tooltip": tooltip,
            },
        },
        {
            "transform": [{"filter": "datum.kind == 'leaf'"}],
            # Outlined: a compound on its own is drawn in the pale grey, and a filled pale
            # point on white is a point the reader cannot find at all.
            "mark": {
                "type": "point",
                "filled": True,
                "size": 36,
                "stroke": INK,
                "strokeWidth": 0.6,
            },
            "encoding": {
                "x": {"field": "Distance", "type": "quantitative"},
                "y": {"field": "y", "type": "quantitative", "axis": axis},
                "color": {
                    "field": "Alone",
                    "type": "nominal",
                    "scale": {"domain": [False, True], "range": [ACCENT, MUTED]},
                    "legend": {
                        "title": "Compound",
                        "labelExpr": "datum.label == 'true' ? 'on its own' : 'in a cluster'",
                    },
                },
                "tooltip": [
                    {"field": "Compound", "type": "nominal"},
                    {"field": "Cluster", "type": "nominal"},
                ],
            },
        },
    ]
    if cut > 0:
        spec["layer"].append(
            {
                "transform": [{"filter": "datum.kind == 'cut'"}],
                "mark": {"type": "rule", "color": CONTRAST, "strokeDash": [4, 3]},
                "encoding": {
                    "x": {"field": "Distance", "type": "quantitative"},
                    "y": None,
                    "color": None,
                    "tooltip": [
                        {
                            "field": "Distance",
                            "type": "quantitative",
                            "format": ".3f",
                            "title": "Cut at",
                        }
                    ],
                },
            }
        )
    return Figure(
        key="cluster_tree",
        title=spec["title"]["text"],
        spec=spec,
        note="One minus the Tanimoto similarity is a distance, not a measurement of anything "
        "physical: two compounds a tenth apart in it are not a tenth apart in any property.",
    )


def _js_array(names: Sequence[str]) -> str:
    """Names as a Vega expression literal, with unsafe characters removed."""
    return (
        "[" + ",".join("'" + name.replace("\\", "").replace("'", "") + "'" for name in names) + "]"
    )


def _shorten(name: str, limit: int = 28) -> str:
    return name if len(name) <= limit else name[: limit - 1] + "\u2026"


def _network(
    title: str,
    subtitle: str,
    key: str,
    note: str,
    edges: Sequence[tuple[str, str, float]],
    group_of: Mapping[str, str],
    weight_name: str,
    group_name: str = "Group",
    seed: int = 0,
    labelled: bool = False,
) -> Figure | None:
    from nexus.figures.layout import MAX_NODES, spring_layout

    names = sorted({name for first, second, _ in edges for name in (first, second)})
    # Below this a network is a handful of dots with a line or two, which says less than the
    # table it came from. Above it the layout is slow and the picture is a hairball.
    if len(names) < _NETWORK_NODES or len(names) > MAX_NODES:
        return None
    places = spring_layout(names, edges, seed=seed)
    nodes = [
        {
            "Name": name,
            "x": places[name][0],
            "y": places[name][1],
            "Group": group_of.get(name, "no group"),
        }
        for name in names
    ]
    lines = [
        {
            "x": places[first][0],
            "y": places[first][1],
            "x2": places[second][0],
            "y2": places[second][1],
            "First": first,
            "Second": second,
            weight_name: weight,
        }
        for first, second, weight in edges
    ]
    drawn = sorted({str(node["Group"]) for node in nodes}, key=_cluster_order)
    spec = _base(title, subtitle, nodes)
    hidden = {"type": "quantitative", "axis": None, "scale": {"domain": [-0.05, 1.05]}}
    spec["layer"] = [
        {
            "data": {"values": lines},
            "mark": {"type": "rule", "color": GUIDE, "opacity": 0.35},
            "encoding": {
                "x": {"field": "x", **hidden},
                "y": {"field": "y", **hidden},
                "x2": {"field": "x2"},
                "y2": {"field": "y2"},
                "tooltip": [
                    {"field": "First", "type": "nominal"},
                    {"field": "Second", "type": "nominal"},
                    {"field": weight_name, "type": "quantitative", "format": ".3f"},
                ],
            },
        },
        {
            "mark": {"type": "circle", "size": 110, "opacity": 0.9},
            "params": _zoom("network_zoom"),
            "encoding": {
                "x": {"field": "x", **hidden},
                "y": {"field": "y", **hidden},
                "color": {
                    "field": "Group",
                    "type": "nominal",
                    # Measured colours rather than a scheme nobody here has checked: the three
                    # category colours where three are enough, Okabe and Ito's eight otherwise.
                    # Counted over the groups DRAWN, not every group the run found: a picture
                    # holding two of five scaffolds was being given the eight-colour scheme and
                    # came out in colours the rest of the report does not use.
                    "scale": {"domain": drawn, "range": list(_range_for(drawn))[: len(drawn)]},
                    "legend": {"title": group_name} if len(drawn) <= 12 else None,
                },
                "tooltip": [
                    {"field": "Name", "type": "nominal"},
                    {"field": "Group", "type": "nominal"},
                ],
            },
        },
    ]
    if labelled and len(nodes) <= _LABELLED_NODES:
        # A network of terms is unreadable without them: the names are the content, where a
        # network of compound identifiers is better left to the tooltip.
        spec["layer"].append(
            {
                "mark": {"type": "text", "dy": -12, "fontSize": 11, "color": INK},
                "encoding": {
                    "x": {"field": "x", **hidden},
                    "y": {"field": "y", **hidden},
                    "text": {"field": "Name", "type": "nominal"},
                },
            }
        )
    return Figure(key=key, title=title, spec=spec, note=note)


def _range_for(groups: Collection[str]) -> Sequence[str]:
    """One colour per group, repeating past eight."""
    if len(groups) <= len(palette.CATEGORIES):
        return palette.CATEGORIES
    repeats = -(-len(groups) // len(palette.MANY))
    return list(palette.MANY) * repeats


def similarity_map(result: Mapping[str, Any], threshold: float = 0.0) -> Figure | None:
    """Compounds linked to similar ones, coloured by scaffold."""
    pairs = [
        (pair["first"], pair["second"], float(pair["tanimoto"]))
        for pair in result.get("neighbours") or []
        if pair["tanimoto"] >= threshold
    ]
    if not pairs:
        return None
    scaffold_of = {
        member: f"scaffold {position + 1}"
        for position, group in enumerate(result.get("scaffolds") or [])
        for member in group.get("members", [])
    }
    linked = {name for first, second, _ in pairs for name in (first, second)}
    alone = result.get("compound_count", len(linked)) - len(linked)
    return _network(
        title=f"{len(linked)} compounds and the {len(pairs)} pairs that resemble each other",
        subtitle=(
            "A line joins two compounds whose Morgan fingerprints agree above the run's "
            "threshold; a heavier line pulled them closer together. Colour is the "
            "Bemis-Murcko scaffold."
            + (
                f" {alone} compounds resemble nothing else at that threshold and are not drawn."
                if alone > 0
                else ""
            )
        ),
        key="similarity_map",
        note=(
            "The arrangement is a spring layout, so distance on the page is the compromise the "
            "springs settled on, not a Tanimoto distance. Which compounds are joined is exact; "
            "how far apart they look is not."
        ),
        edges=pairs,
        group_of=scaffold_of,
        weight_name="Tanimoto",
        group_name="Scaffold",
    )


def sequence_map(result: Mapping[str, Any]) -> Figure | None:
    """Sequences linked to their hits, coloured by cluster."""
    pairs = [
        (hit["sequence_a"], hit["sequence_b"], float(hit["identity"]))
        for hit in result.get("hits") or []
    ]
    if not pairs:
        return None
    cluster_of = {
        member: f"cluster {position + 1}"
        for position, cluster in enumerate(result.get("clusters") or [])
        for member in cluster
    }
    linked = {name for first, second, _ in pairs for name in (first, second)}
    alone = result.get("sequence_count", len(linked)) - len(linked)
    return _network(
        title=f"{len(linked)} sequences and the {len(pairs)} pairs that align",
        subtitle=(
            "A line joins two sequences whose local alignment passed the run's E-value; a "
            "heavier line is a higher identity. Colour is the cluster the run reported."
            + (f" {alone} sequences match nothing else and are not drawn." if alone > 0 else "")
        ),
        key="sequence_map",
        note=(
            "A spring layout: which sequences are joined is exact, how far apart they look is "
            "not. A local alignment can join two sequences over a short stretch, so read the "
            "coverage beside a hit before believing a line."
        ),
        edges=pairs,
        group_of=cluster_of,
        weight_name="Identity",
        group_name="Cluster",
    )


def group_balance(quality: Mapping[str, Any]) -> Figure | None:
    """How the two groups are spread across the batches."""
    counts = quality.get("group_batch_counts") or []
    if not counts:
        return None
    batches = {str(item["batch"]) for item in counts}
    if len(batches) < 2:
        return None
    groups = sorted({str(item["group"]) for item in counts})
    per_batch = dict.fromkeys(batches, 0)
    for item in counts:
        per_batch[str(item["batch"])] += int(item["samples"])
    values = [
        {
            "Batch": str(item["batch"]),
            "Group": str(item["group"]),
            "Samples": int(item["samples"]),
            "Share of the batch": int(item["samples"]) / per_batch[str(item["batch"])],
        }
        for item in counts
    ]
    tallest = max(per_batch.values())
    association = quality.get("batch_label_association")
    measured = (
        f"Cramér's V between batch and group is {float(association):.2f}, where 0 is no "
        "association and 1 means the batch tells you the group."
        if association is not None
        else "No association was measured."
    )
    spec = _base(
        f"The two groups across {len(batches)} batches",
        f"Samples in each batch, split by group. {measured} A batch holding one group only "
        "cannot be told apart from the difference the run is looking for.",
        values,
    )
    spec["mark"] = {"type": "bar"}
    # A handful of batches across the container width draws slabs. One step each instead,
    # with a gap, or the bars read as a histogram rather than as separate batches.
    spec["width"] = {"step": 56}
    spec["height"] = 240
    spec["config"] = {"scale": {"bandPaddingInner": 0.15}}
    spec["encoding"] = {
        "x": {"field": "Batch", "type": "nominal", "axis": {"labelAngle": 0}},
        "y": {
            "field": "Samples",
            "type": "quantitative",
            "axis": {"tickMinStep": 1, "format": "d"},
            # A whole-number step nices the top of the scale to the tallest bar exactly, which
            # draws it flush against the frame and reads as a bar cut off. Leave it some air.
            "scale": {"domainMax": tallest + max(1, round(tallest * 0.08))},
        },
        "color": {
            "field": "Group",
            "type": "nominal",
            "scale": _shown(
                groups, [ACCENT, CONTRAST, MUTED, ALERT][: len(groups)], values, "Group"
            ),
            "legend": {"title": None},
        },
        "tooltip": [
            {"field": "Batch", "type": "nominal"},
            {"field": "Group", "type": "nominal"},
            {"field": "Samples", "type": "quantitative"},
            {"field": "Share of the batch", "type": "quantitative", "format": ".0%"},
        ],
    }
    return Figure(
        key="group_balance",
        title="The two groups across the batches",
        spec=spec,
        note=(
            "Bars of the same mixture are a balanced design, where a batch effect pushes both "
            "groups the same way and cancels. Bars of different mixtures are the case the "
            "batch correction exists for, and where it cannot be checked: nothing in the "
            "numbers separates a batch that differs from a group that does."
        ),
    )


def sample_quality(quality: Mapping[str, Any]) -> Figure | None:
    """Depth against missing values, with outliers marked."""
    samples = quality.get("samples") or []
    if len(samples) < 3:
        return None
    values = [
        {
            "Sample": sample["sample_id"],
            "Median expression": sample["median_expression"],
            "Missing": sample["missing_fraction"],
            "Zeros": sample["zero_fraction"],
            "Status": "unusual profile" if sample["outlier"] else "ordinary",
        }
        for sample in samples
    ]
    outliers = sum(1 for point in values if point["Status"] == "unusual profile")
    spec = _base(
        f"Quality of {len(values)} samples",
        f"{quality.get('feature_count', 0)} features, "
        f"{quality.get('missing_fraction', 0):.1%} of all values missing. {outliers} samples "
        "are further from the cohort's centre than the robust threshold allows. An unusual "
        "profile is a reason to look at a sample, not a reason to drop it.",
        values,
    )
    spec["mark"] = {"type": "circle", "size": 90, "opacity": 0.85}
    spec["encoding"] = {
        # Ordered by median. Plotting against missingness gave a flat row of dots on clean data.
        "x": {
            "field": "Sample",
            "type": "nominal",
            "sort": {"field": "Median expression"},
            "axis": {"labels": len(values) <= 30, "title": "Sample, ordered by median"},
        },
        "y": {
            "field": "Median expression",
            "type": "quantitative",
            "scale": {"zero": False},
            "title": "Median expression (log2)",
        },
        "color": {
            "field": "Status",
            "type": "nominal",
            "scale": _shown(["ordinary", "unusual profile"], [ACCENT, CONTRAST], values, "Status"),
            "legend": {"title": None},
        },
        "tooltip": [
            {"field": "Sample", "type": "nominal"},
            {"field": "Median expression", "type": "quantitative", "format": ".2f"},
            {"field": "Missing", "type": "quantitative", "format": ".1%"},
            {"field": "Zeros", "type": "quantitative", "format": ".1%"},
            {"field": "Status", "type": "nominal"},
        ],
    }

    return Figure(
        key="sample_quality",
        title=spec["title"]["text"],
        spec=spec,
        note=(
            "Nothing here was excluded on the strength of this figure: every sample shown went "
            "into the analysis."
        ),
    )


def _domain_label(inside: bool | None) -> str:
    """A distance nobody could measure is not a distant one."""
    if inside is None:
        return "not known"
    return "inside the domain" if inside else "outside it"


def activity_fit(result: Mapping[str, Any], title: str = "") -> Figure | None:
    """Measured against predicted, held-out compounds only."""
    points = [
        point
        for point in result.get("predictions") or []
        if point.get("measured") is not None and point.get("predicted") is not None
    ]
    if len(points) < 5:
        return None
    task = result.get("task", "regression")
    axis = "Probability of active" if task == "classification" else "Predicted activity"
    values = [
        {
            "Compound": point["compound_id"],
            "Measured": point["measured"],
            "Predicted": point["predicted"],
            "Nearest training compound": point.get("nearest_similarity"),
            "Chemistry": _domain_label(point.get("inside_domain")),
        }
        for point in points
    ]
    domain = result.get("domain") or {}
    performance = result.get("performance") or {}
    metric = performance.get("metric") or result.get("metric") or "score"
    score = performance.get("mean", result.get("external_score"))
    inside = sum(1 for point in values if point["Chemistry"] == "inside the domain")
    unknown = sum(1 for point in values if point["Chemistry"] == "not known")
    low = min(min(point["Measured"], point["Predicted"]) for point in values)
    high = max(max(point["Measured"], point["Predicted"]) for point in values)
    subtitle = (
        f"{metric} {score:.3f} over {len(values)} held-out compounds. "
        if isinstance(score, int | float)
        else f"{len(values)} held-out compounds. "
    )
    subtitle += (
        "The model carries no training structures, so whether any of these compounds is "
        "chemistry it has seen could not be worked out. "
        if unknown == len(values)
        else f"{inside} sit inside the model's applicability domain "
        f"(Tanimoto {domain.get('threshold', 0.4):g} to the nearest compound it trained on) and "
        f"{len(values) - inside - unknown} outside it, where a prediction is extrapolation. "
    )
    subtitle += "The dashed line is a perfect prediction."
    spec = _base(title or "Measured against predicted", subtitle, values)
    spec["layer"] = [
        {
            "data": {"values": [{"at": low, "level": low}, {"at": high, "level": high}]},
            "mark": {"type": "line", "color": GUIDE, "strokeDash": [4, 4]},
            "encoding": {
                "x": {"field": "at", "type": "quantitative"},
                "y": {"field": "level", "type": "quantitative"},
            },
        },
        {
            "mark": {"type": "circle", "size": 70, "opacity": 0.75},
            "params": _zoom("activity_zoom"),
            "encoding": {
                "color": {
                    "field": "Chemistry",
                    "type": "nominal",
                    "scale": _shown(
                        ["inside the domain", "outside it", "not known"],
                        [ACCENT, CONTRAST, MUTED],
                        values,
                        "Chemistry",
                    ),
                    "legend": {"title": "Chemistry"},
                },
                "tooltip": [
                    {"field": "Compound", "type": "nominal"},
                    {"field": "Measured", "type": "quantitative", "format": ".3f"},
                    {"field": "Predicted", "type": "quantitative", "format": ".3f"},
                    {
                        "field": "Nearest training compound",
                        "type": "quantitative",
                        "format": ".2f",
                    },
                ],
            },
        },
    ]
    # Both axes carry the same quantity, so they share one domain and a square panel. Without
    # that the line of perfect prediction is drawn at whatever angle the container gives it, and
    # a point's distance from it means different things up and across.
    both = _roomy([low, high])
    spec["encoding"] = {
        "x": {
            "field": "Measured",
            "type": "quantitative",
            "scale": {"domain": both},
            "axis": {"title": f"Measured {result.get('activity_column', 'activity')}"},
        },
        "y": {
            "field": "Predicted",
            "type": "quantitative",
            "scale": {"domain": both},
            "axis": {"title": axis},
        },
    }
    _square(spec)
    return Figure(
        key="activity_fit",
        title=title or "Measured against predicted",
        spec=spec,
        note=(
            "Out-of-fold predictions: each compound was predicted by a model fitted without its "
            "scaffold. A point far from the line is a compound the model gets wrong, not a "
            "measurement error."
        ),
    )


def fold_scores(result: Mapping[str, Any]) -> Figure | None:
    """Each fold beside the baseline and the shuffled score."""
    folds = result.get("folds") or []
    performance = result.get("performance") or {}
    if len(folds) < 2 or not performance:
        return None
    metric = performance.get("metric", "score")
    values: list[dict[str, Any]] = [
        {
            "Fold": f"fold {fold['fold']}",
            "Score": fold["score"],
            "Kind": "this model",
            "Compounds": fold.get("test_compounds"),
            "Scaffolds": fold.get("test_scaffolds"),
        }
        for fold in folds
    ]
    values.append(
        {
            "Fold": "no features",
            "Score": performance.get("baseline"),
            "Kind": "baseline",
            "Compounds": None,
            "Scaffolds": None,
        }
    )
    if performance.get("shuffled_mean") is not None:
        values.append(
            {
                "Fold": "shuffled labels",
                "Score": performance["shuffled_mean"],
                "Kind": "baseline",
                "Compounds": None,
                "Scaffolds": None,
            }
        )
    spread = (
        f"{performance['lowest']:.3f} to {performance['highest']:.3f}"
        if performance.get("lowest") is not None
        else "unknown"
    )
    verdict = (
        "beats both"
        if performance.get("beats_baseline") and performance.get("beats_shuffled")
        else "does not clearly beat both"
    )
    spec = _base(
        f"{metric} over {len(folds)} scaffold-split folds",
        f"Mean {performance.get('mean', float('nan')):.3f}, folds {spread}. The folds are split "
        f"by Bemis-Murcko scaffold, so every test compound has a skeleton the fold never trained "
        f"on. A score means something only against a model with no features and against shuffled "
        f"labels: this one {verdict}.",
        values,
    )
    spec["height"] = 260
    spec["mark"] = {"type": "bar", "cornerRadiusEnd": 2}
    spec["encoding"] = {
        "x": {"field": "Fold", "type": "nominal", "axis": {"labelAngle": 0, "title": None}},
        "y": {"field": "Score", "type": "quantitative", "axis": {"title": metric}},
        "color": {
            "field": "Kind",
            "type": "nominal",
            "scale": {"domain": ["this model", "baseline"], "range": [ACCENT, MUTED]},
            "legend": {"title": None},
        },
        "tooltip": [
            {"field": "Fold", "type": "nominal"},
            {"field": "Score", "type": "quantitative", "format": ".3f"},
            {"field": "Compounds", "type": "quantitative"},
            {"field": "Scaffolds", "type": "quantitative"},
        ],
    }
    return Figure(
        key="fold_scores",
        title=f"{metric} over {len(folds)} scaffold-split folds",
        spec=spec,
        note=(
            "A negative R-squared means the model does worse than predicting the training mean. "
            "The two grey bars are what the score has to beat, not results of their own."
        ),
    )


# The metrics a model stores depend on its engine, so the comparison looks for a headline in
# this order and says which one it drew. Nothing is invented: if none is there, no figure.
_HEADLINE = ("auroc", "r2", "accuracy", "mean")


def run_comparison(comparison: Mapping[str, Any]) -> Figure | None:
    """One bar per model per run. The subtitle names the settings that differ."""
    runs = comparison.get("runs") or []
    if len(runs) < 2:
        return None
    metric, values = _comparison_values(runs)
    if metric is None or len(values) < 2:
        return None
    differences = comparison.get("config_differences") or {}
    changed = ", ".join(sorted(differences)) if differences else "nothing in the configuration"
    same = comparison.get("same_dataset_version")
    subtitle = (
        f"{metric} for every model of {len(runs)} runs. What differs between them: {changed}. "
        + (
            "All of them ran on the same dataset version, so a difference is the configuration's."
            if same
            else "They ran on different dataset versions, so a difference here is not the "
            "configuration's alone."
        )
    )
    spec = _base(f"{metric} across {len(runs)} runs", subtitle, values)
    spec["height"] = 280
    spec["mark"] = {"type": "bar", "cornerRadiusEnd": 2}
    spec["encoding"] = {
        "x": {"field": "Run", "type": "nominal", "axis": {"labelAngle": 0, "title": None}},
        "xOffset": {"field": "Model", "type": "nominal"},
        "y": {"field": "Score", "type": "quantitative", "axis": {"title": metric}},
        "color": {
            "field": "Model",
            "type": "nominal",
            "scale": {"range": list(palette.CATEGORIES)},
            "legend": {"title": "Model"},
        },
        "tooltip": [
            {"field": "Run", "type": "nominal"},
            {"field": "Model", "type": "nominal"},
            {"field": "Score", "type": "quantitative", "format": ".3f"},
        ],
    }
    return Figure(
        key="run_comparison",
        title=f"{metric} across {len(runs)} runs",
        spec=spec,
        note=(
            "Held-out scores from runs that were not designed as a controlled experiment: read a "
            "difference smaller than the spread between folds as no difference at all."
        ),
    )


def _comparison_values(
    runs: Sequence[Mapping[str, Any]],
) -> tuple[str | None, list[dict[str, Any]]]:
    """The first headline metric every model has."""
    reported = [
        set(metrics) for run in runs for metrics in (run.get("models") or {}).values() if metrics
    ]
    if not reported:
        return None, []
    shared = set.intersection(*reported)
    metric = next((name for name in _HEADLINE if name in shared), None)
    if metric is None:
        return None, []
    values = [
        {
            "Run": str(run["run_id"])[:8],
            "Model": name,
            "Score": metrics[metric],
        }
        for run in runs
        for name, metrics in (run.get("models") or {}).items()
        if isinstance(metrics.get(metric), int | float)
    ]
    return metric, values


def term_network(result: Mapping[str, Any]) -> Figure | None:
    links = result.get("term_links") or []
    pairs = [
        (link["first"], link["second"], float(link["strength"]))
        for link in links
        if link.get("first") and link.get("second")
    ]
    if not pairs:
        return None
    rising = {item["term"] for item in result.get("rising_terms") or []}
    joined = {name for first, second, _ in pairs for name in (first, second)}
    heaviest = max(link["record_count"] for link in links)
    return _network(
        title=f"{len(joined)} terms and the {len(pairs)} pairs that appear together",
        subtitle=(
            "A line joins two terms that appear in the same title or abstract; a heavier line "
            "means a larger share of the records holding either term hold both, and the pair "
            f"that co-occurs most does so in {heaviest} records. A pair where one term is a word "
            "of the other is left out, because a phrase always appears with its own words. Two "
            "terms in one abstract is not a relationship between them: it is where a reader's "
            "work starts."
        ),
        key="term_network",
        note=(
            "Only terms the report already lists are drawn, and only pairs above the run's "
            "thresholds. A term that joins nothing is absent, not unimportant."
        ),
        edges=pairs,
        group_of={name: ("rising" if name in rising else "steady") for name in joined},
        weight_name="Shared records",
        group_name="Over the years",
        labelled=True,
    )


def confusion_matrix(metrics: Mapping[str, Any], name: str) -> Figure | None:
    """At the threshold the run chose."""
    counts = metrics.get("confusion_matrix") or {}
    needed = ("true_positive", "false_positive", "true_negative", "false_negative")
    if not all(isinstance(counts.get(field), int) for field in needed):
        return None
    total = sum(int(counts[field]) for field in needed)
    if total == 0:
        return None
    values = [
        {
            "Predicted": predicted,
            "Actual": actual,
            "Samples": int(counts[field]),
            "Share of actual class": _share(int(counts[field]), int(counts[field]) + int(other)),
            "Outcome": outcome,
        }
        for field, other, predicted, actual, outcome in (
            ("true_positive", counts["false_negative"], "positive", "positive", "correct"),
            ("false_negative", counts["true_positive"], "negative", "positive", "missed"),
            ("false_positive", counts["true_negative"], "positive", "negative", "false alarm"),
            ("true_negative", counts["false_positive"], "negative", "negative", "correct"),
        )
    ]
    spec = _base(
        f"At the threshold in use: {name}",
        f"{total} held-out samples at a threshold of {metrics.get('threshold', 0.5):g}. "
        f"Recall {metrics.get('recall', float('nan')):.3f} is the positive row, specificity "
        f"{metrics.get('specificity', float('nan')):.3f} the negative row. Move the threshold "
        "and every number here moves; AUROC does not.",
        values,
    )
    spec["height"] = 260
    spec["layer"] = [
        {
            "mark": {"type": "rect"},
            "encoding": {
                "color": {
                    "field": "Share of actual class",
                    "type": "quantitative",
                    "scale": {"scheme": "teals", "domain": [0, 1]},
                    "legend": {"title": "Share of the actual class"},
                },
                "tooltip": [
                    {"field": "Actual", "type": "nominal"},
                    {"field": "Predicted", "type": "nominal"},
                    {"field": "Samples", "type": "quantitative"},
                    {"field": "Outcome", "type": "nominal"},
                    {
                        "field": "Share of actual class",
                        "type": "quantitative",
                        "format": ".1%",
                    },
                ],
            },
        },
        {
            "mark": {"type": "text", "fontSize": 18, "fontWeight": "bold"},
            "encoding": {
                "text": {"field": "Samples", "type": "quantitative"},
                "color": {
                    "condition": {
                        "test": "datum['Share of actual class'] > 0.5",
                        "value": "#ffffff",
                    },
                    "value": INK,
                },
            },
        },
    ]
    spec["encoding"] = {
        "x": {
            "field": "Predicted",
            "type": "nominal",
            "axis": {"title": "Predicted class", "labelAngle": 0},
        },
        "y": {"field": "Actual", "type": "nominal", "axis": {"title": "Actual class"}},
    }
    return Figure(
        key="confusion_matrix",
        title=f"At the threshold in use: {name}",
        spec=spec,
        note=(
            "Colour is the share of each actual class, so the two rows are comparable when the "
            "classes are different sizes. The counts are the samples themselves."
        ),
    )


def _share(part: int, whole: int) -> float:
    return part / whole if whole else 0.0


def feature_importance(result: Mapping[str, Any], limit: int = 20) -> Figure | None:
    """With how often the folds picked each feature."""
    primary = next(
        (
            model
            for model in result.get("models") or []
            if model.get("name") == result.get("primary_model")
        ),
        None,
    )
    if primary is None:
        return None
    features = primary.get("features") or []
    scored = [item for item in features if item.get("permutation_importance") is not None]
    shown = sorted(scored, key=lambda item: -item["permutation_importance"])[:limit]
    if len(shown) < 2:
        return None
    values = [
        {
            "Feature": item["feature_id"],
            "Permutation importance": item["permutation_importance"],
            "Uncertainty": item.get("permutation_sd"),
            "Selected in folds": item.get("selection_frequency"),
            "Weight in the model": item.get("native_importance"),
        }
        for item in shown
    ]
    spec = _base(
        f"What {primary['name']} leaned on",
        f"The {len(shown)} features with the largest drop in held-out AUROC when their values "
        "are shuffled. An importance says a model used a feature, not that the feature causes "
        "anything, and a feature can be unimportant here only because another carries the same "
        "signal. The bar is the mean drop; the line is one standard deviation of it.",
        values,
    )
    spec["height"] = max(240, 22 * len(shown))  # one row per feature, readable labels
    spec["layer"] = [
        {
            "mark": {"type": "bar", "cornerRadiusEnd": 2, "color": ACCENT},
            "encoding": {
                "tooltip": [
                    {"field": "Feature", "type": "nominal"},
                    {"field": "Permutation importance", "type": "quantitative", "format": ".4f"},
                    {"field": "Uncertainty", "type": "quantitative", "format": ".4f"},
                    {"field": "Selected in folds", "type": "quantitative", "format": ".0%"},
                    {"field": "Weight in the model", "type": "quantitative", "format": ".4f"},
                ]
            },
        },
        {
            "mark": {"type": "rule", "color": INK, "opacity": 0.6},
            "transform": [
                {
                    "calculate": "datum['Permutation importance'] - (datum.Uncertainty || 0)",
                    "as": "low",
                },
                {
                    "calculate": "datum['Permutation importance'] + (datum.Uncertainty || 0)",
                    "as": "high",
                },
            ],
            "encoding": {
                "x": {"field": "low", "type": "quantitative"},
                "x2": {"field": "high"},
            },
        },
    ]
    spec["encoding"] = {
        "x": {
            "field": "Permutation importance",
            "type": "quantitative",
            "axis": {"title": "Mean drop in held-out AUROC when shuffled"},
        },
        "y": {
            "field": "Feature",
            "type": "nominal",
            "sort": [row["Feature"] for row in values],
            "axis": {"title": None},
        },
    }
    return Figure(
        key="feature_importance",
        title=f"What {primary['name']} leaned on",
        spec=spec,
        note=(
            "Permutation importance is measured on the held-out samples, so it says what the "
            "model used to score those samples. Correlated features share credit and can both "
            "look unimportant."
        ),
    )


def subgroup_performance(result: Mapping[str, Any]) -> Figure | None:
    primary = next(
        (
            model
            for model in result.get("models") or []
            if model.get("name") == result.get("primary_model")
        ),
        None,
    )
    if primary is None:
        return None
    subgroups = primary.get("subgroups") or []
    values = [
        {
            "Subgroup": f"{group['column']}: {group['value']}",
            "Column": group["column"],
            "AUROC": group.get("auroc"),
            "Accuracy": group.get("accuracy"),
            "Samples": group.get("sample_count"),
            "Positive samples": group.get("positive_count"),
        }
        for group in subgroups
        if group.get("auroc") is not None
    ]
    if len(values) < 2:
        return None
    smallest = min(int(row["Samples"] or 0) for row in values)
    spec = _base(
        "Held-out performance within each subgroup",
        f"{len(values)} subgroups with enough of both classes to score. The smallest holds "
        f"{smallest} samples, and a score over a handful of samples moves by a lot when one of "
        "them changes. A gap between subgroups is a question to investigate, not a finding.",
        values,
    )
    spec["height"] = max(180, 34 * len(values))
    spec["layer"] = [
        {
            "mark": {"type": "bar", "cornerRadiusEnd": 2, "color": ACCENT, "size": 20},
            "encoding": {
                "tooltip": [
                    {"field": "Subgroup", "type": "nominal"},
                    {"field": "AUROC", "type": "quantitative", "format": ".3f"},
                    {"field": "Accuracy", "type": "quantitative", "format": ".3f"},
                    {"field": "Samples", "type": "quantitative"},
                    {"field": "Positive samples", "type": "quantitative"},
                ]
            },
        },
        {
            "mark": {"type": "rule", "color": INK, "strokeDash": [4, 4], "opacity": 0.7},
            "data": {"values": [{"chance": 0.5}]},
            "encoding": {"x": {"field": "chance", "type": "quantitative"}, "y": None},
        },
    ]
    spec["encoding"] = {
        "x": {
            "field": "AUROC",
            "type": "quantitative",
            "scale": {"domain": [0, 1]},
            "axis": {"title": "AUROC within the subgroup"},
        },
        "y": {
            "field": "Subgroup",
            "type": "nominal",
            "sort": [
                row["Subgroup"] for row in sorted(values, key=lambda row: -(row["AUROC"] or 0))
            ],
            "axis": {"title": None},
        },
    }
    return Figure(
        key="subgroup_performance",
        title="Held-out performance within each subgroup",
        spec=spec,
        note=(
            "The dashed line is chance. Subgroups with fewer than five samples of either class "
            "have no AUROC and are not drawn."
        ),
    )


_COMPOSITION_HEIGHT = 300


def _distinct(count: int) -> list[str]:
    """One colour per band, never repeated."""
    source = palette.CATEGORIES if count <= len(palette.CATEGORIES) else palette.MANY
    if count > len(source):
        raise ValueError(f"no measured palette holds {count} distinct colours")
    return list(source)[:count]


def community_composition(result: Mapping[str, Any]) -> Figure | None:
    block = result.get("composition") or {}
    taxa = list(block.get("taxa") or [])
    samples = list(block.get("samples") or [])
    if not taxa or len(samples) < 2:
        return None
    names = [*taxa, "everything else"]
    values = [
        {
            "Sample": sample["sample_id"],
            "Group": sample["group"],
            "Taxon": name,
            "Share": share,
            "Order": index,
        }
        for sample in samples
        for index, (name, share) in enumerate(zip(names, sample["shares"], strict=False))
    ]
    shown = len(samples)
    total = int(block.get("samples_shown") or shown)
    thinned = (
        f" {shown} of the cohort's {total} samples are drawn, evenly through each group."
        if shown < total
        else ""
    )
    spec = _base(
        "What each sample is made of",
        f"The {len(taxa)} commonest taxa by their mean share of a sample, at "
        f"{block.get('depth', 0)} reads per sample so that the samples are comparable. Everything "
        f"rarer is one band. Samples are ordered within their group by the commonest taxon, which "
        f"is a way of reading the bars, not a result.{thinned}",
        values,
    )
    spec["height"] = _COMPOSITION_HEIGHT
    spec["mark"] = {"type": "bar"}
    spec["encoding"] = {
        "x": {
            "field": "Sample",
            "type": "nominal",
            "sort": [sample["sample_id"] for sample in samples],
            "axis": {"title": "Sample", "labels": False, "ticks": False},
        },
        "y": {
            "field": "Share",
            "type": "quantitative",
            "stack": "normalize",
            "axis": {"title": "Share of the sample", "format": "%"},
        },
        "color": {
            "field": "Taxon",
            "type": "nominal",
            "sort": names,
            "scale": {"domain": names, "range": [*_distinct(len(taxa)), MUTED]},
            "legend": {"title": "Taxon"},
        },
        "order": {"field": "Order", "type": "quantitative"},
        "tooltip": [
            {"field": "Sample", "type": "nominal"},
            {"field": "Group", "type": "nominal"},
            {"field": "Taxon", "type": "nominal"},
            {"field": "Share", "type": "quantitative", "format": ".1%"},
        ],
    }
    spec["encoding"]["column"] = {
        "field": "Group",
        "type": "nominal",
        "header": {"title": None, "labelFontWeight": "bold"},
    }
    # A facet sizes itself from its bars: a shared container width would give every group the
    # whole figure and overflow it.
    spec["width"] = {"step": 7}
    spec["resolve"] = {"scale": {"x": "independent"}}
    return Figure(
        key="community_composition",
        title="What each sample is made of",
        spec=spec,
        note=(
            "A composition is relative: a taxon's share rises when another falls, whatever "
            "happened to either in the sample itself. Shares come from rarefied counts, so a "
            "taxon too rare to be read at this depth is inside the last band."
        ),
    )


def distance_map(result: Mapping[str, Any], limit: int = 3000) -> Figure | None:
    placed = result.get("similarity_map") or {}
    coordinates = placed.get("coordinates") or []
    if len(coordinates) < 3 or len(coordinates[0]) < 2:
        return None
    names = placed.get("names") or []
    labels = placed.get("labels") or []
    naming = placed.get("label_name") or "Group"
    values = [
        {
            "Axis 1": point[0],
            "Axis 2": point[1],
            "Item": str(names[index]) if index < len(names) else str(index),
            naming: str(labels[index]) if index < len(labels) else "not stated",
        }
        for index, point in enumerate(coordinates[:limit])
    ]
    shares = placed.get("explained_fraction") or [0.0, 0.0]
    second = shares[1] if len(shares) > 1 else 0.0
    negative = placed.get("negative_eigenvalue_fraction", 0.0)
    alone = {"No neighbour", "No cluster", "Own fold", "not stated", ""}
    seen = {str(label) for label in labels}
    grouped = sorted(seen - alone, key=_cluster_order)
    leftover = sorted(seen & alone)
    domain = [*grouped, *leftover]
    colours = list(_range_for(grouped))
    if leftover:
        # The muted colour is reserved for the items in no cluster, so no cluster may take it.
        source = [colour for colour in _range_for(grouped) if colour != palette.MUTED]
        if len(source) < len(grouped):
            source = list(palette.MANY) * -(-len(grouped) // len(palette.MANY))
        colours = [*source[: len(grouped)], *([palette.MUTED] * len(leftover))]
    spec = _base(
        f"{len(values)} items placed by how different they are",
        f"{placed.get('distance', 'The distance between two of them')} is the distance. "
        f"{placed.get('method', 'Multidimensional scaling')}. Axis 1 holds {shares[0]:.1%} of "
        f"the variation, axis 2 {second:.1%}. " + _eigenvalue_note(negative, "distances"),
        values,
    )
    spec["mark"] = {"type": "circle", "size": 70, "opacity": 0.75}
    spec["encoding"] = {
        "x": {"field": "Axis 1", "type": "quantitative", "title": f"Axis 1 ({shares[0]:.1%})"},
        "y": {"field": "Axis 2", "type": "quantitative", "title": f"Axis 2 ({second:.1%})"},
        "color": {
            "field": naming,
            "type": "nominal",
            # Named so that the items in no cluster are always the muted colour, whatever
            # order the clusters came in, and never take a colour a cluster needs.
            "scale": {"domain": domain, "range": colours},
            "legend": {"title": naming} if len(domain) <= 12 else None,
        },
        "tooltip": [
            {"field": "Item", "type": "nominal"},
            {"field": naming, "type": "nominal"},
            {"field": "Axis 1", "type": "quantitative", "format": ".3f"},
            {"field": "Axis 2", "type": "quantitative", "format": ".3f"},
        ],
    }
    _isometric(spec, values, "Axis 1", "Axis 2")
    spec["params"] = [
        *_zoom("distance_map_zoom"),
        {"name": "cluster", "select": {"type": "point", "fields": [naming]}, "bind": "legend"},
    ]
    return Figure(
        key="distance_map",
        title=spec["title"]["text"],
        spec=spec,
        note=(
            "The axes have no units and no direction; only the distances between points mean "
            "anything. Items close together here are alike, but the page cannot hold every "
            "distance at once, so two far-apart points are the safer reading."
        ),
    )


def _cluster_order(label: str) -> tuple[int, str]:
    """So Cluster 10 comes after Cluster 9."""
    tail = label.rsplit(" ", 1)[-1]
    return (int(tail), "") if tail.isdigit() else (10**9, label)


def substitution_effects(result: Mapping[str, Any], limit: int = 15) -> Figure | None:
    found = result.get("matched_pairs") or {}
    effects = found.get("substitutions") or []
    if len(effects) < 2:
        return None
    shown = effects[:limit]
    values = [
        {
            "Substitution": f"{item['from_group']} \u2192 {item['to_group']}",
            "Mean change": item["mean_change"],
            "Low": item["mean_change"] - item["sd_change"],
            "High": item["mean_change"] + item["sd_change"],
            "Pairs": item["pairs"],
            "Cores": item["cores"],
            "Agrees": "pairs agree" if item["consistent"] else "pairs disagree",
        }
        for item in shown
    ]
    order = [row["Substitution"] for row in values]
    spec = _base(
        f"What {len(shown)} substitutions did to the measured activity",
        f"Each bar is the mean change over the pairs that make that substitution, and the rule "
        f"is one standard deviation of those changes. {found.get('compared', 0)} comparisons over "
        f"{found.get('cores', 0)} cores. These are differences between measured values, not "
        "predictions.",
        values,
    )
    spec["height"] = max(180, 30 * len(shown))
    spec["layer"] = [
        {
            "mark": {"type": "bar", "size": 16},
            "encoding": {
                "color": {
                    "field": "Agrees",
                    "type": "nominal",
                    "scale": {
                        "domain": ["pairs agree", "pairs disagree"],
                        "range": [ACCENT, palette.MUTED],
                    },
                }
            },
        },
        {
            "mark": {"type": "rule", "strokeWidth": 2},
            "encoding": {"x": {"field": "Low"}, "x2": {"field": "High"}},
        },
    ]
    spec["encoding"] = {
        "y": {"field": "Substitution", "type": "nominal", "sort": order, "title": None},
        "x": {
            "field": "Mean change",
            "type": "quantitative",
            # Vega fits the domain to the data exactly, so the widest rule ends on the frame
            # itself and reads as one that was cut off. Give it room on both sides.
            "scale": {
                "domain": _roomy([row["Low"] for row in values], [row["High"] for row in values])
            },
            "title": "Mean change in the activity",
        },
        "tooltip": [
            {"field": "Substitution", "type": "nominal"},
            {"field": "Mean change", "type": "quantitative", "format": ".3f"},
            {"field": "Pairs", "type": "quantitative"},
            {"field": "Cores", "type": "quantitative"},
            {"field": "Agrees", "type": "nominal"},
        ],
    }
    return Figure(
        key="substitution_effects",
        title=spec["title"]["text"],
        spec=spec,
        note=(
            "A substitution whose pairs disagree is drawn in grey: its average is over changes "
            "that went both ways, and the core it sits on decides more than the group does."
        ),
    )


PICTURE_PREFIX = "data:image/svg+xml;base64,"
"""How a drawing is carried inside a specification. The export layer leaves these out of the
rows it writes, because a picture is not data a reader can check."""

_PICTURE_WIDTH = 150
_PICTURE_HEIGHT = 110


def _drawing(smiles: str) -> str | None:
    """A molecule as an SVG data URL."""
    svg = chem.draw(smiles, _PICTURE_WIDTH, _PICTURE_HEIGHT)
    if svg is None:
        return None
    return PICTURE_PREFIX + base64.b64encode(svg.encode("utf-8")).decode("ascii")


def substitution_pictures(result: Mapping[str, Any], limit: int = 6) -> Figure | None:
    """The strongest substitutions, drawn as structures."""
    found = result.get("matched_pairs") or {}
    effects = found.get("substitutions") or []
    values = []
    for item in effects:
        before, after = _drawing(item["from_group"]), _drawing(item["to_group"])
        if before is None or after is None:
            continue
        label = f"{item['from_group']} \u2192 {item['to_group']}"
        values += [
            {
                "Substitution": label,
                "Side": "Before",
                "Picture": before,
                "SMILES": item["from_group"],
                "Mean change": item["mean_change"],
                "Pairs": item["pairs"],
            },
            {
                "Substitution": label,
                "Side": "After",
                "Picture": after,
                "SMILES": item["to_group"],
                "Mean change": item["mean_change"],
                "Pairs": item["pairs"],
            },
            {
                "Substitution": label,
                "Side": "Mean change",
                "SMILES": "",
                "Mean change": item["mean_change"],
                "Pairs": item["pairs"],
                "Said": f"{item['mean_change']:+.2f} over {item['pairs']} pairs",
            },
        ]
        if len({row["Substitution"] for row in values}) == limit:
            break
    if not values:
        return None
    shown = len(values) // 3
    order = list(dict.fromkeys(row["Substitution"] for row in values))
    spec = _base(
        f"The {shown} substitutions with the largest measured effect",
        "Each row is one substitution, drawn as the group that was there and the group that "
        "replaced it, with the mean change in the measured activity over the pairs that make "
        "it. The structures are drawings of the same fragments the table names.",
        values,
    )
    spec["height"] = max(160, (_PICTURE_HEIGHT + 20) * shown)
    spec["encoding"] = {
        "y": {"field": "Substitution", "type": "nominal", "sort": order, "title": None},
        "x": {
            "field": "Side",
            "type": "nominal",
            "sort": ["Before", "After", "Mean change"],
            "title": None,
            "axis": {"orient": "top", "labelAngle": 0},
        },
    }
    spec["layer"] = [
        {
            "transform": [{"filter": "datum.Picture != null"}],
            "mark": {"type": "image", "width": _PICTURE_WIDTH, "height": _PICTURE_HEIGHT},
            "encoding": {
                "url": {"field": "Picture", "type": "nominal"},
                "tooltip": [
                    {"field": "SMILES", "type": "nominal"},
                    {"field": "Mean change", "type": "quantitative", "format": ".3f"},
                    {"field": "Pairs", "type": "quantitative"},
                ],
            },
        },
        {
            "transform": [{"filter": "datum.Said != null"}],
            "mark": {"type": "text", "fontSize": 13, "color": palette.INK},
            "encoding": {"text": {"field": "Said", "type": "nominal"}},
        },
    ]
    return Figure(
        key="substitution_pictures",
        title=spec["title"]["text"],
        spec=spec,
        note=(
            "A drawing is of the fragment alone: the core it sits on differs from pair to pair, "
            "and the mean change is over every core that carries both groups."
        ),
    )


_SCAFFOLD_COLUMNS = 4


def scaffold_pictures(result: Mapping[str, Any], limit: int = 8) -> Figure | None:
    groups = [item for item in result.get("scaffolds") or [] if item.get("scaffold")]
    if len(groups) < 2:
        return None
    values: list[dict[str, Any]] = []
    for item in sorted(groups, key=lambda row: -row["compound_count"]):
        picture = _drawing(item["scaffold"])
        if picture is None:
            continue
        place = len(values)
        values.append(
            {
                "Scaffold": item["scaffold"],
                "Compounds": item["compound_count"],
                "Picture": picture,
                "Column": place % _SCAFFOLD_COLUMNS,
                "Row": place // _SCAFFOLD_COLUMNS,
                "Said": f"{item['compound_count']} compounds",
            }
        )
        if len(values) == limit:
            break
    if not values:
        return None
    rows = int(values[-1]["Row"]) + 1
    covered = sum(row["Compounds"] for row in values)
    spec = _base(
        f"The {len(values)} scaffolds with the most compounds",
        f"A Bemis-Murcko scaffold is what is left of a compound once its side chains are "
        f"removed, so compounds sharing one are variations on a theme. These {len(values)} "
        f"cover {covered} of the set's compounds.",
        values,
    )
    spec["width"] = _PICTURE_WIDTH * _SCAFFOLD_COLUMNS + 40
    spec["height"] = (_PICTURE_HEIGHT + 34) * rows
    spec["encoding"] = {
        "x": {"field": "Column", "type": "ordinal", "axis": None},
        "y": {"field": "Row", "type": "ordinal", "axis": None},
    }
    spec["layer"] = [
        {
            "mark": {
                "type": "image",
                "width": _PICTURE_WIDTH,
                "height": _PICTURE_HEIGHT,
                "yOffset": -12,
            },
            "encoding": {
                "url": {"field": "Picture", "type": "nominal"},
                "tooltip": [
                    {"field": "Scaffold", "type": "nominal"},
                    {"field": "Compounds", "type": "quantitative"},
                ],
            },
        },
        {
            "mark": {
                "type": "text",
                "fontSize": 12,
                "color": palette.INK,
                "yOffset": _PICTURE_HEIGHT // 2,
            },
            "encoding": {"text": {"field": "Said", "type": "nominal"}},
        },
    ]
    return Figure(
        key="scaffold_pictures",
        title=spec["title"]["text"],
        spec=spec,
        note=(
            "A scaffold with one compound is not drawn here however distinctive it is; the "
            "figure is ordered by how many compounds share one."
        ),
    )


# A forest plot past this many rows is a wall rather than a comparison.
_FOREST_ROWS = 20


def survival_curves(result: Mapping[str, Any]) -> Figure | None:
    """Kaplan-Meier steps, with intervals and censoring marks."""
    curves = result.get("curves") or []
    overall = result.get("overall") or {}
    if not curves and not overall.get("steps"):
        return None
    drawn = curves if curves else [overall]
    unit = result.get("time_unit") or ""
    axis = f"Time ({unit})" if unit else "Time (the study's own unit)"
    values: list[dict[str, Any]] = []
    marks: list[dict[str, Any]] = []
    for curve in drawn:
        name = str(curve.get("name", "all samples"))
        # Every curve starts whole: before the first event nobody has had one.
        values.append(
            {
                "Group": name,
                axis: 0.0,
                "Event-free": 1.0,
                "Lower": 1.0,
                "Upper": 1.0,
                "At risk": curve.get("samples", 0),
                "Events so far": 0,
            }
        )
        seen = 0
        for step in curve.get("steps") or []:
            seen += int(step.get("events", 0))
            values.append(
                {
                    "Group": name,
                    axis: step["time"],
                    "Event-free": step["survival"],
                    "Lower": step.get("lower", step["survival"]),
                    "Upper": step.get("upper", step["survival"]),
                    "At risk": step.get("at_risk", 0),
                    "Events so far": seen,
                }
            )
        stops = curve.get("censored") or []
        for stop in stops:
            marks.append({"Group": name, axis: stop["time"], "Event-free": stop["survival"]})
        # Run the line to the last observation, not the last event.
        steps = curve.get("steps") or []
        if steps and stops:
            final = max(float(stop["time"]) for stop in stops)
            if final > float(steps[-1]["time"]):
                values.append({**values[-1], axis: final})
    if len(values) < 2:
        return None
    counted = ", ".join(
        f"{curve.get('name', 'all samples')} {curve.get('events', 0)}/{curve.get('samples', 0)}"
        for curve in drawn
    )
    comparison = result.get("comparison") or {}
    test = (
        f" Log-rank p = {comparison['p_value']:.3g}."
        if isinstance(comparison, Mapping) and comparison.get("p_value") is not None
        else ""
    )
    # A curve with more changes than a result carries is thinned, not cut short; say so on the
    # figure, because the picture is the same shape either way and a reader cannot tell.
    partial = [
        str(curve.get("name", "all samples"))
        for curve in drawn
        if len(curve.get("steps") or []) < int(curve.get("step_count") or 0)
    ]
    # The names are quoted because a curve called "all samples" reads as a quantifier otherwise.
    thinned = (
        " Thinned evenly over the follow-up: "
        + ", ".join(f"'{name}'" for name in partial)
        + ". Every change is in curves.csv."
        if partial
        else ""
    )
    spec = _base(
        "Event-free over time",
        f"Kaplan-Meier estimate. Events over samples: {counted}.{test} The band is a 95% "
        "interval by Greenwood's variance; the ticks are observations that stopped while "
        f"still event-free.{thinned}",
        values,
    )
    tooltip = [
        {"field": "Group", "type": "nominal"},
        {"field": axis, "type": "quantitative", "format": ".3g"},
        {"field": "Event-free", "type": "quantitative", "format": ".3f"},
        {"field": "At risk", "type": "quantitative"},
        {"field": "Events so far", "type": "quantitative"},
    ]
    layers: list[dict[str, Any]] = [
        {
            "mark": {"type": "area", "opacity": 0.14, "interpolate": "step-after"},
            "encoding": {
                "y": {"field": "Lower", "type": "quantitative"},
                "y2": {"field": "Upper"},
                "color": {"field": "Group", "type": "nominal"},
            },
        },
        {
            "mark": {"type": "line", "interpolate": "step-after", "strokeWidth": 2},
            "params": _zoom("survival_zoom"),
            "encoding": {"tooltip": tooltip},
        },
    ]
    if marks:
        layers.append(
            {
                "mark": {"type": "tick", "thickness": 1.5, "size": 9, "opacity": 0.85},
                "data": {"values": marks},
                "encoding": {
                    "x": {"field": axis, "type": "quantitative"},
                    "y": {"field": "Event-free", "type": "quantitative"},
                    "color": {"field": "Group", "type": "nominal"},
                    "tooltip": [
                        {"field": "Group", "type": "nominal"},
                        {
                            "field": axis,
                            "type": "quantitative",
                            "format": ".3g",
                            "title": "Last seen event-free at",
                        },
                    ],
                },
            }
        )
    spec["layer"] = layers
    spec["encoding"] = {
        "x": {"field": axis, "type": "quantitative", "scale": {"zero": True}, "title": axis},
        "y": {
            "field": "Event-free",
            "type": "quantitative",
            "scale": {"domain": [0, 1]},
            "title": "Fraction still event-free",
        },
        "color": {
            "field": "Group",
            "type": "nominal",
            "scale": {"range": _range_for({str(curve.get("name", "")) for curve in drawn})},
            # The band layer is drawn at a seventh of full opacity, and without this the
            # legend copies it: pale squares to match against solid lines.
            "legend": (
                {
                    "title": "Group",
                    "symbolOpacity": 1,
                    "symbolType": "stroke",
                    "symbolStrokeWidth": 3,
                }
                if len(drawn) > 1
                else None
            ),
        },
    }
    return Figure(
        key="survival_curves",
        title=spec["title"]["text"],
        spec=spec,
        note=(
            "A step down is an event. A tick is someone last seen without one, who counts in "
            "the risk set up to that moment and not after it. The curve past the last tick of "
            "a group rests on whoever is left, which the tooltip gives as the number at risk."
        ),
    )


def hazard_ratios(result: Mapping[str, Any], limit: int = _FOREST_ROWS) -> Figure | None:
    """Log scale, so 2 and 0.5 sit the same distance from 1."""
    split = result.get("period_hazards") or {}
    unit = result.get("time_unit") or ""
    staged = [
        {
            "name": f"{period['name']}, {period['start']:.3g} to {period['end']:.3g}"
            + (f" {unit}" if unit else ""),
            "hazard_ratio": period.get("hazard_ratio"),
            "lower": period.get("lower"),
            "upper": period.get("upper"),
            "p_value": split.get("difference_p_value"),
            "period": True,
        }
        for period in (split.get("periods") or [])
    ]
    effects = [
        effect
        for effect in [
            *staged,
            *(result.get("covariate_effects") or []),
            *(result.get("features") or []),
        ]
        if effect.get("hazard_ratio")
        and effect.get("lower")
        and effect.get("upper")
        and not effect.get("separated")
    ]
    if not effects:
        return None
    adjusted = set(result.get("adjusted_for") or [])
    # The periods come first whatever their p-value: they are the answer to a question the
    # rest of the table cannot answer, and burying them under a hundred features hides it.
    ranked = (
        [effect for effect in effects if effect.get("period")]
        + sorted(
            (effect for effect in effects if not effect.get("period")),
            # A term with no p-value sorts last rather than first.
            key=lambda effect: 1.0 if effect.get("p_value") is None else float(effect["p_value"]),
        )
    )[:limit]
    values = [
        {
            "Term": str(effect["name"]),
            "Hazard ratio": float(effect["hazard_ratio"]),
            "Lower": float(effect["lower"]),
            "Upper": float(effect["upper"]),
            "p": None if effect.get("p_value") is None else float(effect["p_value"]),
            "Kind": "one stretch of the follow-up"
            if effect.get("period")
            else "covariate, adjusted for the others"
            if str(effect["name"]).split("=")[0] in adjusted
            else "feature, on its own",
        }
        for effect in ranked
    ]
    low = min(float(effect["lower"]) for effect in ranked)
    high = max(float(effect["upper"]) for effect in ranked)
    # The line of no effect belongs on the chart whatever the data does, or the reader has
    # nothing to judge the distances against.
    domain = [min(low, 1 / 1.2) * 0.95, max(high, 1.2) * 1.05]
    spec = _base(
        "Hazard ratios",
        f"{len(values)} of {len(effects)} terms, strongest first. A ratio above 1 means events "
        "arrived sooner as the term rose. Bars are 95% intervals; the scale is logarithmic, so "
        "2 and 0.5 sit the same distance from no effect.",
        values,
    )
    tooltip = [
        {"field": "Term", "type": "nominal"},
        {"field": "Hazard ratio", "type": "quantitative", "format": ".3f"},
        {"field": "Lower", "type": "quantitative", "format": ".3f"},
        {"field": "Upper", "type": "quantitative", "format": ".3f"},
        {"field": "p", "type": "quantitative", "format": ".3g"},
        {"field": "Kind", "type": "nominal", "title": "Fitted as"},
    ]
    spec["layer"] = [
        {
            "mark": {"type": "rule", "color": GUIDE, "strokeDash": [4, 4]},
            "data": {"values": [{"line": 1.0}]},
            # The y and colour channels are cleared, or this one-row layer inherits the term
            # axis and appears as a row of its own named after a field it does not have.
            "encoding": {
                "x": {"field": "line", "type": "quantitative"},
                "y": None,
                "color": None,
            },
        },
        {
            "mark": {"type": "rule", "strokeWidth": 1.5},
            "encoding": {
                "x": {"field": "Lower", "type": "quantitative"},
                "x2": {"field": "Upper"},
                "color": {"field": "Kind", "type": "nominal"},
            },
        },
        {
            "mark": {"type": "point", "filled": True, "size": 80},
            "params": _zoom("hazard_zoom"),
            "encoding": {
                "color": {"field": "Kind", "type": "nominal"},
                "tooltip": tooltip,
            },
        },
    ]
    spec["encoding"] = {
        "x": {
            "field": "Hazard ratio",
            "type": "quantitative",
            "scale": {"type": "log", "domain": domain},
            "title": "Hazard ratio (log scale)",
        },
        "y": {
            "field": "Term",
            "type": "nominal",
            "sort": [value["Term"] for value in values],
            "title": None,
        },
        "color": {
            "field": "Kind",
            "type": "nominal",
            "scale": {"range": [ACCENT, CONTRAST, ALERT]},
            "legend": {"title": "Fitted as"},
        },
    }
    spec["height"] = {"step": 20}
    return Figure(
        key="hazard_ratios",
        title=spec["title"]["text"],
        spec=spec,
        note=(
            "An interval that crosses the dashed line is consistent with no effect. A feature's "
            "ratio is per doubling of its expression and comes from fitting that feature alone, "
            "so it is not adjusted for the covariates above it."
        ),
    )


# More terms than this and the small multiples are too narrow to read a trend in.
_RESIDUAL_PANELS = 4


def hazard_over_time(result: Mapping[str, Any]) -> Figure | None:
    """Schoenfeld residuals against time. A trend means the ratio isn't constant."""
    check = result.get("assumption") or {}
    terms = [term for term in (check.get("terms") or []) if term.get("points")]
    if not terms:
        return None
    terms = sorted(terms, key=lambda term: term.get("p_value", 1.0))[:_RESIDUAL_PANELS]
    unit = result.get("time_unit") or ""
    axis = f"Time ({unit})" if unit else "Time (the study's own unit)"
    values: list[dict[str, Any]] = []
    fits: list[dict[str, Any]] = []
    for term in terms:
        name = str(term["name"])
        moved = float(term.get("p_value", 1.0)) < 0.05
        label = f"{name} (p = {float(term.get('p_value', float('nan'))):.3g})"
        points = term["points"]
        for point in points:
            values.append(
                {
                    "Term": label,
                    axis: point["time"],
                    "Log hazard": point["log_hazard"],
                    "Held still": "no, the ratio moved" if moved else "nothing says it moved",
                }
            )
            # Same dataset as the points, because a layer with its own data isn't faceted.
            fits.append({"Term": label, axis: point["time"], "Fit": point.get("fitted", 0.0)})
    if not values:
        return None
    values += fits
    moved_count = sum(1 for term in terms if float(term.get("p_value", 1.0)) < 0.05)
    spec = _base(
        "Did each effect hold still?",
        f"Scaled Schoenfeld residuals over {check.get('events', len(values))} events, with the "
        f"line whose slope the test measures. {moved_count} of {len(terms)} "
        f"{'term' if len(terms) == 1 else 'terms'} drawn here "
        "moved over the follow-up. A model with one hazard ratio per term claims these have no "
        "trend.",
        values,
    )
    layers = [
        {
            "mark": {"type": "point", "size": 18, "opacity": 0.45, "filled": True},
            "params": _zoom("residual_zoom"),
            "transform": [{"filter": "datum['Log hazard'] != null"}],
            "encoding": {
                "color": {"field": "Held still", "type": "nominal"},
                "tooltip": [
                    {"field": "Term", "type": "nominal"},
                    {"field": axis, "type": "quantitative", "format": ".3g"},
                    {
                        "field": "Log hazard",
                        "type": "quantitative",
                        "format": ".3f",
                        "title": "Log hazard this event implies",
                    },
                ],
            },
        },
        {
            "mark": {"type": "line", "strokeWidth": 2, "color": INK},
            "transform": [{"filter": "datum.Fit != null"}],
            "encoding": {
                "x": {"field": axis, "type": "quantitative"},
                "y": {"field": "Fit", "type": "quantitative"},
                "color": None,
                "tooltip": [
                    {
                        "field": "Fit",
                        "type": "quantitative",
                        "format": ".3f",
                        "title": "The line the test measures",
                    }
                ],
            },
        },
    ]
    # Layers need the facet operator. encoding.column drew every term on top of the others.
    spec.pop("width", None)
    spec["facet"] = {"field": "Term", "type": "nominal", "columns": 2, "title": None}
    spec["spec"] = {
        "width": 300,
        "height": 190,
        "layer": layers,
        "encoding": {
            # Padding on both: a point sits ON its value, so the earliest event and the lowest
            # residual were drawn half outside the panel and read as cut off.
            "x": {
                "field": axis,
                "type": "quantitative",
                "title": axis,
                "scale": {"padding": 8},
            },
            # Each term sits at its own coefficient, so a shared scale would squash every
            # cloud into a band. The question is the trend within a panel, not the heights.
            "y": {
                "field": "Log hazard",
                "type": "quantitative",
                "title": "Log hazard ratio",
                "scale": {"zero": False, "padding": 8},
            },
            "color": {
                "field": "Held still",
                "type": "nominal",
                "scale": _shown(
                    ["nothing says it moved", "no, the ratio moved"],
                    [ACCENT, ALERT],
                    values,
                    "Held still",
                ),
                "legend": {"title": "The test's verdict"},
            },
        },
    }
    spec["resolve"] = {"scale": {"y": "independent"}}
    return Figure(
        key="hazard_over_time",
        title=spec["title"]["text"],
        spec=spec,
        note=(
            "A sloping cloud is an effect that changed over the follow-up, so the single ratio "
            "reported for that term is an average of a changing thing. A flat cloud is "
            "consistent with the assumption and does not prove it: a small change in a short "
            "study looks like this too."
        ),
    )


def competing_risks(result: Mapping[str, Any]) -> Figure | None:
    """Cumulative incidence per cause. The dashed line is 1 - KM, which overstates it."""
    risks = result.get("competing_risks") or {}
    causes = [cause for cause in (risks.get("causes") or []) if cause.get("steps")]
    if not causes:
        return None
    unit = result.get("time_unit") or ""
    axis = f"Time ({unit})" if unit else "Time (the study's own unit)"
    values: list[dict[str, Any]] = []
    for cause in causes:
        name = str(cause["cause"])
        values.append({"What happened": name, axis: 0.0, "Share": 0.0})
        for step in cause["steps"]:
            values.append({"What happened": name, axis: step["time"], "Share": step["incidence"]})
    overstated = next((cause for cause in causes if cause.get("overstated_by") is not None), None)
    naive: list[dict[str, Any]] = []
    overall = result.get("overall") or {}
    if overstated is not None and overall.get("steps"):
        naive = [{axis: 0.0, "Share": 0.0}] + [
            {axis: step["time"], "Share": 1.0 - step["survival"]} for step in overall["steps"]
        ]
    counted = ", ".join(f"{cause['cause']} {cause.get('events', 0)}" for cause in causes)
    gap = (
        f" One minus the survival curve, dashed, puts {overstated['cause']} "
        f"{float(overstated['overstated_by']):.0%} higher than it is."
        if overstated is not None
        else ""
    )
    spec = _base(
        "What happened first",
        f"Cumulative incidence, Aalen and Johansen. Events: {counted}. These shares and the "
        f"share still event-free add to one at every time.{gap}",
        values,
    )
    layers: list[dict[str, Any]] = [
        {
            "mark": {"type": "line", "interpolate": "step-after", "strokeWidth": 2},
            "params": _zoom("incidence_zoom"),
            "encoding": {
                "color": {"field": "What happened", "type": "nominal"},
                "tooltip": [
                    {"field": "What happened", "type": "nominal"},
                    {"field": axis, "type": "quantitative", "format": ".3g"},
                    {
                        "field": "Share",
                        "type": "quantitative",
                        "format": ".3f",
                        "title": "Share who have had it",
                    },
                ],
            },
        }
    ]
    if naive:
        layers.append(
            {
                "mark": {
                    "type": "line",
                    "interpolate": "step-after",
                    "strokeDash": [5, 4],
                    "color": GUIDE,
                },
                "data": {"values": naive},
                "encoding": {
                    "x": {"field": axis, "type": "quantitative"},
                    "y": {"field": "Share", "type": "quantitative"},
                    # Or this layer joins the legend as a category of its own, named after a
                    # field it does not carry, and takes a colour meant for a real cause.
                    "color": None,
                    "tooltip": [
                        {
                            "field": "Share",
                            "type": "quantitative",
                            "format": ".3f",
                            "title": "One minus the survival curve",
                        }
                    ],
                },
            }
        )
    spec["layer"] = layers
    spec["encoding"] = {
        "x": {"field": axis, "type": "quantitative", "scale": {"zero": True}, "title": axis},
        "y": {
            "field": "Share",
            "type": "quantitative",
            "scale": {"domain": [0, 1]},
            "title": "Share who have had this event",
        },
        "color": {
            "field": "What happened",
            "type": "nominal",
            "scale": {"range": _range_for({str(cause["cause"]) for cause in causes})},
            "legend": {"title": "What happened"},
        },
    }
    return Figure(
        key="competing_risks",
        title=spec["title"]["text"],
        spec=spec,
        note=(
            "A competing event is not censoring: someone who had one is not on their way to "
            "the other event with the study looking away. Reading it as censoring is what "
            "lifts the dashed line above the solid one of the same kind."
        ),
    )


# A ring of more slices than this cannot be told apart by colour, so the rest are collected.
_SHARE_SLICES = 7
# A slice smaller than this cannot carry its own label without the labels colliding.
_LABELLED_SHARE = 0.04


def _shares(
    key: str,
    title: str,
    subtitle: str,
    counted: Sequence[tuple[str, float]],
    *,
    unit: str,
    rest: float = 0.0,
    rest_label: str = "Everything else",
    note: str = "",
) -> Figure | None:
    """A ring chart, for "what is this made of" only. Use bars to compare groups.

    `rest` is whatever wasn't named, drawn last in grey.
    """
    ordered = sorted(
        ((str(name), float(value)) for name, value in counted if float(value) > 0),
        key=lambda pair: -pair[1],
    )
    whole = sum(value for _, value in ordered) + max(rest, 0.0)
    if len(ordered) < 2 or whole <= 0:
        return None
    shown = ordered[:_SHARE_SLICES]
    collected = sum(value for _, value in ordered[_SHARE_SLICES:]) + max(rest, 0.0)
    label = rest_label
    if len(ordered) > _SHARE_SLICES:
        label = (
            f"{rest_label} ({len(ordered) - _SHARE_SLICES} more named)"
            if rest > 0
            else (f"{len(ordered) - _SHARE_SLICES} smaller ones together")
        )
    values = [
        {
            "Name": name,
            "Measured": value,
            "Share": value / whole,
            "Label": f"{value / whole:.0%}" if value / whole >= _LABELLED_SHARE else "",
        }
        for name, value in [*shown, *([(label, collected)] if collected > 0 else [])]
    ]
    spec = _base(title, subtitle, values)
    spec["height"] = 320
    spec["encoding"] = {
        "theta": {"field": "Share", "type": "quantitative", "stack": True},
        "order": {"field": "Order", "type": "quantitative"},
        "color": {
            "field": "Name",
            "type": "nominal",
            "sort": [item["Name"] for item in values],
            "scale": {
                "domain": [item["Name"] for item in values],
                "range": [
                    *palette.MANY[: len(shown)],
                    *([MUTED] if collected > 0 else []),
                ],
            },
            "legend": {"title": None, "labelLimit": 220},
        },
        "tooltip": [
            {"field": "Name", "type": "nominal"},
            {"field": "Measured", "type": "quantitative", "title": unit, "format": ".4~g"},
            {"field": "Share", "type": "quantitative", "format": ".1%"},
        ],
    }
    for position, item in enumerate(values):
        item["Order"] = position
    spec["layer"] = [
        {"mark": {"type": "arc", "innerRadius": 68, "outerRadius": 128, "stroke": "white"}},
        # The share in writing beside each slice, because the angle alone does not carry it.
        {
            "mark": {"type": "text", "radius": 150, "fontSize": 11, "fill": INK},
            "encoding": {"text": {"field": "Label", "type": "nominal"}},
        },
    ]
    return Figure(
        key=key,
        title=title,
        spec=spec,
        note=note
        or (
            "Shares of one whole. An angle is read less accurately than a length, so this says "
            "what the whole is made of and not which of two similar slices is larger."
        ),
    )


def contamination_screen(result: Mapping[str, Any]) -> Figure | None:
    """Every taxon's share of a blank against its share of a sample, which is the one signal that
    found every planted contaminant at every level (decision 234).
    """
    points = list(result.get("contamination_screen") or [])
    if len(points) < 6:
        return None
    # The same floor the screen itself uses: a taxon in neither has no ratio, and a log axis
    # cannot draw a zero. Said in the note rather than hidden.
    floor = 1e-6
    values = [
        {
            "Taxon": point["taxon_id"],
            "In samples": max(float(point["sample_share"]), floor),
            "In blanks": max(float(point["blank_share"]), floor),
            "Ratio": float(point["share_ratio"]),
            "Prevalence p": float(point["prevalence_score"]),
            "Called": "Suspected" if point["suspect"] else "Not flagged",
        }
        for point in points
    ]
    flagged = sum(1 for value in values if value["Called"] == "Suspected")
    smallest = min(value["In samples"] for value in values)
    largest = max(value["In samples"] for value in values)
    spec = _base(
        "What the blanks say about each taxon",
        f"{len(values)} taxa, {flagged} of them flagged. A taxon above the line holds a larger "
        "share of a blank's reads than of a sample's, which is what reagent contamination looks "
        "like whether or not it is in every sample. Nothing is removed from the analysis.",
        values,
    )
    spec["layer"] = [
        {
            "data": {
                "values": [
                    {"In samples": smallest, "In blanks": smallest},
                    {"In samples": largest, "In blanks": largest},
                ]
            },
            "mark": {"type": "line", "strokeDash": [4, 4], "color": GUIDE, "size": 1},
            "encoding": {"color": None, "tooltip": None},
        },
        {
            "mark": {"type": "point", "filled": True, "size": 55, "opacity": 0.7},
            "encoding": {
                "tooltip": [
                    {"field": "Taxon", "type": "nominal"},
                    {"field": "In samples", "type": "quantitative", "format": ".2e"},
                    {"field": "In blanks", "type": "quantitative", "format": ".2e"},
                    {"field": "Ratio", "type": "quantitative", "format": ".2f"},
                    {"field": "Prevalence p", "type": "quantitative", "format": ".3f"},
                ]
            },
        },
    ]
    # A log axis draws a gridline at every minor tick, which on six decades is a grey mesh.
    # One line a decade.
    decades = [10.0**power for power in range(-6, 1)]
    spec["encoding"] = {
        "x": {
            "field": "In samples",
            "type": "quantitative",
            "scale": {"type": "log"},
            "axis": {"values": decades, "format": ".0e"},
            "title": "Mean share of a sample's reads",
        },
        "y": {
            "field": "In blanks",
            "type": "quantitative",
            "scale": {"type": "log"},
            "axis": {"values": decades, "format": ".0e"},
            "title": "Mean share of a blank's reads",
        },
        "color": {
            "field": "Called",
            "type": "nominal",
            "title": None,
            "scale": {"domain": ["Suspected", "Not flagged"], "range": [ALERT, MUTED]},
        },
    }
    return Figure(
        key="contamination_screen",
        title=spec["title"]["text"],
        spec=spec,
        note=(
            "The dashed line is equal shares. A taxon seen in neither the samples nor the blanks "
            "is drawn at the screen's own floor of 1e-06 rather than at zero, which a logarithmic "
            "axis cannot place; those sit in the bottom left corner. The prevalence test, which "
            "is the other half of the screen, is in the tooltip and in the report's table: it "
            "answers a different question and a taxon carried by every sample is invisible to it."
        ),
    )


def taxon_shares(result: Mapping[str, Any]) -> Figure | None:
    """Average community across the cohort."""
    block = result.get("composition") or {}
    taxa = list(block.get("taxa") or [])
    samples = list(block.get("samples") or [])
    if not taxa or not samples:
        return None
    totals = [0.0] * (len(taxa) + 1)
    for sample in samples:
        shares = list(sample.get("shares") or [])
        for index, share in enumerate(shares[: len(totals)]):
            totals[index] += float(share)
    counted = list(zip(taxa, totals[: len(taxa)], strict=True))
    # The block's last share is everything outside the commonest taxa. It is part of the whole
    # but it is not a taxon, so it goes in the grey slice rather than competing with the named.
    rest = totals[len(taxa)] if len(totals) > len(taxa) else 0.0
    depth = block.get("depth")
    return _shares(
        "taxon_shares",
        f"What the community is made of, averaged over {len(samples)} samples",
        "Mean share of a sample's reads"
        + (f", at {int(depth)} reads a sample" if depth else "")
        + ". A share is a proportion, so a taxon can grow here only by another one shrinking.",
        counted,
        unit="Summed share",
        rest=rest,
        rest_label="Every other taxon",
        note=(
            "Shares of one whole, averaged over samples of both groups: this says what the "
            "community looks like, not where the groups differ. The stacked figure beside it "
            "keeps each sample separate, and the taxon table carries the comparison."
        ),
    )


def scaffold_shares(result: Mapping[str, Any]) -> Figure | None:
    groups = result.get("scaffolds") or []
    counted = [
        (
            _shorten(str(group.get("scaffold") or "(no ring system)"), 24),
            group.get("compound_count") or 0,
        )
        for group in groups
    ]
    return _shares(
        "scaffold_shares",
        f"Compounds per scaffold, over {len(groups)} scaffolds",
        "Share of the set standing on each Bemis-Murcko skeleton. A set resting on one or two "
        "skeletons tests a model over a narrower chemistry than its compound count suggests.",
        counted,
        unit="Compounds",
    )


def journal_shares(result: Mapping[str, Any]) -> Figure | None:
    journals = result.get("journals") or []
    counted = [
        (_shorten(str(item.get("name") or ""), 30), item.get("record_count") or 0)
        for item in journals
    ]
    return _shares(
        "journal_shares",
        f"Where these records were published, over {len(journals)} journals",
        "Share of the corpus in each journal. The corpus is what the search returned, so this "
        "describes the search as much as the field.",
        counted,
        unit="Records",
    )


# Boxes for more features than this are each too narrow to read the quartiles off.
_DISTRIBUTION_FEATURES = 8


def feature_distributions(
    result: Mapping[str, Any], limit: int = _DISTRIBUTION_FEATURES
) -> Figure | None:
    """The actual values per group, since a small q-value can still hide a big overlap."""
    block = result.get("expression_block") or {}
    features, samples = list(block.get("features") or []), list(block.get("sample_ids") or [])
    groups = list(block.get("groups") or [])
    if not features or len(samples) < 6 or len(set(groups)) < 2:
        return None
    ranked = [
        row["feature_id"]
        for row in (result.get("differential") or {}).get("features") or []
        if row.get("q_value") is not None
    ]
    held = set(features)
    # The differential rows arrive sorted by p-value, so this is the strongest few that the
    # block also holds; without them, the block's own order, which is by clustering.
    chosen = [name for name in ranked if name in held][:limit] or features[:limit]
    rows = {feature: index for index, feature in enumerate(features)}
    # The points beside each box are spread by a fixed amount per sample rather than at
    # random, so that a figure redrawn from this specification is the same picture.
    places: dict[str, list[int]] = {}
    for column, name in enumerate(groups):
        places.setdefault(name, []).append(column)
    spread = {
        column: (position / max(len(columns) - 1, 1)) - 0.5
        for columns in places.values()
        for position, column in enumerate(columns)
    }
    values = [
        {
            "Feature": feature,
            "Class": groups[column] if column < len(groups) else "not stated",
            "Value": block["values"][rows[feature]][column],
            "Sample": sample,
            "Spread": spread.get(column, 0.0),
        }
        for feature in chosen
        for column, sample in enumerate(samples)
    ]
    counted = {
        name: sum(1 for point in values if point["Class"] == name) // len(chosen)
        for name in dict.fromkeys(groups)
    }
    spec = _base(
        f"How the {len(chosen)} strongest features are distributed",
        f"{block['scale'].capitalize().rstrip('.')}. Each box is the quartiles, the whiskers "
        "reach the "
        "furthest value within 1.5 interquartile ranges, and every sample is drawn beside them. "
        + ", ".join(f"{name}: {count} samples" for name, count in counted.items())
        + ". Samples: "
        + f"{block['source']}.",
        values,
    )
    spec.pop("width", None)
    spec["height"] = 260
    spec["spec"] = {
        "width": {"step": 34},
        "layer": [
            {
                "mark": {
                    "type": "boxplot",
                    "extent": 1.5,
                    "size": 20,
                    "opacity": 0.75,
                    # Off, because every sample is drawn by the layer below: an outlier
                    # drawn twice reads as two samples.
                    "outliers": False,
                    "median": {"color": INK},
                },
                "encoding": {
                    "x": {"field": "Class", "type": "nominal", "title": None},
                    "y": {
                        "field": "Value",
                        "type": "quantitative",
                        "scale": {"zero": False},
                        "title": "Value",
                    },
                    "color": {
                        "field": "Class",
                        "type": "nominal",
                        # The project's own colours, as every other two-group figure uses:
                        # palette.MANY is for the many-cluster case and reads as another study.
                        # Sorted, because the x axis is, and a legend in the other order hands
                        # a group one colour here and another in the next figure of the report.
                        "scale": {
                            "domain": sorted(set(groups)),
                            "range": list(_range_for(set(groups)))[: len(set(groups))],
                        },
                        "legend": {"title": None},
                    },
                },
            },
            {
                # Every sample, so a difference carried by a few points cannot hide in a box.
                "mark": {
                    "type": "point",
                    "size": 14,
                    "filled": True,
                    "opacity": 0.55,
                    "color": INK,
                    "xOffset": 13,
                },
                "encoding": {
                    "x": {"field": "Class", "type": "nominal", "title": None},
                    "y": {"field": "Value", "type": "quantitative", "scale": {"zero": False}},
                    "tooltip": [
                        {"field": "Sample", "type": "nominal"},
                        {"field": "Feature", "type": "nominal"},
                        {"field": "Class", "type": "nominal"},
                        {"field": "Value", "type": "quantitative", "format": ".3~f"},
                    ],
                },
            },
        ],
    }
    spec["facet"] = {"field": "Feature", "type": "nominal", "sort": chosen, "title": None}
    spec["columns"] = min(4, len(chosen))
    spec["resolve"] = {"scale": {"y": "independent"}}
    return Figure(
        key="feature_distributions",
        title=spec["title"]["text"],
        spec=spec,
        note=(
            "These features were chosen because they differ, on these same samples, so the "
            "separation drawn here is not evidence that they separate: it is what selecting on "
            "the same data looks like. The held-out scores and the independent cohort are where "
            "that question is answered."
        ),
    )


# A study grid with more rows than this is a wall rather than a figure; the document's own table
# keeps every row, so nothing is lost by drawing the most corroborated ones.
_STUDY_ROWS = 30


def shared_findings(
    shared: Sequence[Mapping[str, Any]],
    runs: Sequence[Mapping[str, Any]] = (),
    limit: int = _STUDY_ROWS,
) -> Figure | None:
    """Which runs named the same things. A run that shares nothing keeps its empty column."""
    rows: list[Mapping[str, Any]] = [
        entry for entry in shared if str(entry.get("label") or "").strip() and entry.get("named_by")
    ]
    if not rows:
        return None
    ordered = sorted(
        rows,
        key=lambda entry: (-len(entry["named_by"]), str(entry.get("label"))),
    )[:limit]
    # Keep runs with nothing in common, as empty columns.
    columns: list[str] = [_run_column(run) for run in runs]
    for entry in ordered:
        for appearance in entry["named_by"]:
            column = _run_column(appearance)
            if column not in columns:
                columns.append(column)
    values = [
        {
            "Named": str(entry.get("label")),
            "Run": _run_column(appearance),
            "Kind": str(entry.get("kind") or "finding"),
            "Role": str(appearance.get("role") or "named"),
            "Runs naming it": len(entry["named_by"]),
        }
        for entry in ordered
        for appearance in entry["named_by"]
    ]
    shown = len(ordered)
    spec = _base(
        "What the runs named in common",
        f"{shown} of {len(rows)} shared identifiers across {len(columns)} runs, the most "
        "corroborated first. A filled cell is a run that reported that identifier; an empty one "
        "is a run that did not. Identifiers are matched exactly, never by similarity of name, "
        "and nothing here compares the runs' numbers.",
        values,
    )
    # One row of a fixed height rather than a fixed total, so a grid of four rows is not stretched
    # over 320 pixels and a grid of thirty is not crushed into them.
    spec["height"] = {"step": 18}
    # A cell of its own size rather than a share of whatever width the page has: a study of two
    # runs would otherwise draw two cells half a screen wide, which reads as a bar chart.
    spec["width"] = {"step": 150}
    # Without padding the band scales give each cell the full column, so two filled cells side by
    # side merge into one bar and read as a range rather than as two runs that each named it.
    spec["config"] = {"scale": {"bandPaddingInner": 0.12}}
    spec["encoding"] = {
        "y": {
            "field": "Named",
            "type": "nominal",
            "sort": [str(entry.get("label")) for entry in ordered],
            "axis": {"title": None},
        },
        "x": {
            "field": "Run",
            "type": "nominal",
            "sort": columns,
            "axis": {"title": "Run", "labelAngle": -30},
        },
    }
    spec["layer"] = [
        {
            "mark": {"type": "rect", "stroke": "#ffffff", "strokeWidth": 1},
            "encoding": {
                "color": {
                    "field": "Kind",
                    "type": "nominal",
                    "scale": {"range": _range_for({str(entry.get("kind")) for entry in ordered})},
                    "legend": {"title": "Kind of thing named"},
                },
                "tooltip": [
                    {"field": "Named", "type": "nominal"},
                    {"field": "Kind", "type": "nominal"},
                    {"field": "Run", "type": "nominal"},
                    {"field": "Role", "type": "nominal", "title": "What the run said about it"},
                    {"field": "Runs naming it", "type": "quantitative"},
                ],
            },
        }
    ]
    return Figure(
        key="shared_findings",
        title="What the runs named in common",
        spec=spec,
        note=(
            "A cell says a run reported that identifier, not how strongly. Rows are ordered by "
            "how many runs named the thing, and the runs' numbers are never compared here."
        ),
    )


def _run_column(appearance: Mapping[str, Any]) -> str:
    """Engine name and the start of the run id."""
    kind = str(appearance.get("run_kind") or "run")
    identifier = str(appearance.get("run_id") or "")
    return f"{kind} {identifier[:8]}" if identifier else kind
