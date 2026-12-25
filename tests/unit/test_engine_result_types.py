"""Every engine says which schema its result is written with."""

import inspect
import re

from pydantic import BaseModel

from nexus.engines.registry import ENGINES


def test_every_engine_declares_the_schema_it_fills_in() -> None:
    for kind, engine in ENGINES.items():
        declared = engine.result_type
        assert isinstance(declared, type), kind
        assert issubclass(declared, BaseModel), kind


def test_the_declared_schema_is_the_one_the_engine_builds() -> None:
    """Read `run` and check the result it constructs is the type it declares.

    Reading the source is cruder than running every engine, which the scientific tests do, but it
    covers all twelve in a hundredth of a second and catches a copied declaration.
    """
    for kind, engine in ENGINES.items():
        source = inspect.getsource(type(engine).run)
        built = set(re.findall(r"([A-Z][A-Za-z]*Result)\(", source))
        assert engine.result_type.__name__ in built, f"{kind} builds {sorted(built)}"


def test_no_two_engines_share_a_result_schema() -> None:
    """Two kinds with one schema would make a stored result ambiguous to read back."""
    declared = [engine.result_type for engine in ENGINES.values()]
    assert len(set(declared)) == len(declared)
