# 11 — Starter Engineering Backlog

## First 20 tasks

### Foundation
1. Inspect the current development environment and Git repository.
2. Initialise the package and `pyproject.toml`.
3. Add configuration management.
4. Add structured logging.
5. Create the FastAPI app factory.
6. Add versioned health endpoint.
7. Add database engine/session setup.
8. Add first Alembic migration.
9. Add Docker Compose for PostgreSQL.
10. Add CI with tests and linting.

### Dataset infrastructure
11. Define Pydantic dataset manifest.
12. Define SQLAlchemy dataset metadata models.
13. Implement checksum calculation.
14. Implement safe local file registration.
15. Add dataset validation service.

### First scientific workflow
16. Create a small synthetic gene-expression dataset generator.
17. Implement QC summary.
18. Implement a baseline classification pipeline.
19. Add leakage-safe evaluation and metrics.
20. Save a reproducible analysis run and generate a report.

## Task format

Every task should include:
- objective;
- prerequisites;
- files likely to change;
- implementation notes;
- tests;
- acceptance criteria;
- risks.

## First research milestone

A user can create a project, register a synthetic gene-expression dataset, run QC, train a baseline classifier, inspect metrics and feature importance, and reopen the experiment with its provenance intact.
