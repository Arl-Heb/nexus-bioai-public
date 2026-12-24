# Contributing

Set up the project as described in the [README](README.md), then run the same checks as CI before
each commit:

```bash
uv run ruff format .
uv run ruff check .
uv run mypy
uv run bandit -q -c pyproject.toml -r apps nexus
uv run alembic check
uv run pytest
```

## Rules

- **Use synthetic data in tests.** Never commit datasets, patient data, secrets or model files.
- **Test scientific code against a known answer**, not only for the absence of errors.
- **Fit only on training data.** Any step that learns from several samples belongs inside the model
  pipeline in `nexus/engines/biomarkers/modelling.py`.
- **Never load pickles.** Models are stored with skops and an explicit list of allowed types.
- **Make no clinical claims** in code, reports or documentation.

## Where code belongs

Dependencies point in one direction: `apps` → `nexus.experiments` → `nexus.engines` →
`nexus.datasets` → `nexus.core`. Engines do not use the database or the object store.

Functions in the `service.py` modules own their transactions: a function that writes also commits.

## Change the database

1. Edit the models.
2. Run `uv run alembic revision --autogenerate --rev-id 0004 -m "describe the change"`.
3. Review the generated file. Alembic does not detect triggers or data changes.
4. Set `SCHEMA_REVISION` in `nexus/core/database.py` to the new revision. A test enforces this.

## Add a page to the dashboard

The dashboard lives in `apps/dashboard`: `routes.py` holds the pages, `panels.py` turns a stored
run result into the figures one engine's page shows, `charts.py` draws them as SVG, and
`markup.py` renders reports. A new engine needs an entry in `_BY_KIND` in `panels.py`; a test
asserts that every registered engine has one, so the generic fallback page cannot be reached by
forgetting. Read a stored result defensively, with `_get`, because an older run may not carry
every key. Every figure must carry its numbers as a table, and no figure may rely on colour alone.

## Add an engine

1. Add a validator for the new modality, and call it from `_ingest` in `nexus/datasets/service.py`.
2. Implement the `Engine` protocol from `nexus/engines/base.py`.
3. Add the engine to `nexus/engines/registry.py`. The API, queue, provenance and model registry then
   work without further changes.
