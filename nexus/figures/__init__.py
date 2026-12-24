"""Vega-Lite specifications built from a result, in Python."""

from nexus.figures.export import FORMATS, MEDIA_TYPES, RendererMissingError, renderer_available
from nexus.figures.export import to_bytes as figure_bytes
from nexus.figures.report import figures_section
from nexus.figures.specs import Figure, figures_for, run_comparison

__all__ = [
    "FORMATS",
    "MEDIA_TYPES",
    "Figure",
    "RendererMissingError",
    "figure_bytes",
    "figures_for",
    "figures_section",
    "renderer_available",
    "run_comparison",
]
