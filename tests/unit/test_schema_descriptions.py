"""Every setting a person can ask a run for, and every yes-or-no a run answers."""

import importlib
import inspect
import pkgutil

from pydantic import BaseModel

import nexus


def _models(suffix: str | None = None) -> list[type[BaseModel]]:
    found: dict[str, type[BaseModel]] = {}
    for module in pkgutil.walk_packages(nexus.__path__, "nexus."):
        # No try here on purpose: a module of this package that cannot be imported is a fault
        # worth failing on, not one to walk past.
        loaded = importlib.import_module(module.name)
        for obj in vars(loaded).values():
            if (
                inspect.isclass(obj)
                and issubclass(obj, BaseModel)
                and obj is not BaseModel
                and (suffix is None or obj.__name__.endswith(suffix))
                and obj.model_fields
            ):
                found[obj.__qualname__] = obj
    return list(found.values())


# Walking the package rather than listing the engines: a setting added next week is covered.
# Settings is a configuration model in everything but its name, and matching on "Config" alone let
# ten of its fields go undescribed, including the rate limits and the storage quota.
def test_every_configuration_field_describes_itself() -> None:
    models = _models("Config") + _models("Settings")
    assert len(models) > 15
    bare = [
        f"{model.__name__}.{field}"
        for model in models
        for field, info in model.model_fields.items()
        if not info.description
    ]
    assert not bare


# A boolean is a claim: the run says yes or no about something. Decision 258 found one whose
# description was a different claim from the code's, which is only findable if it is written down.
def test_every_yes_or_no_a_run_answers_says_what_it_means() -> None:
    bare = [
        f"{model.__name__}.{field}"
        for model in _models()
        for field, info in model.model_fields.items()
        if info.annotation is bool and not info.description
    ]
    assert not bare
