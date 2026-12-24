# 02 — Engineering Architecture

## Architectural approach

Start with a **modular monolith**. Use one Python backend and worker process, with well-defined internal modules. Avoid microservices until measured scaling or team boundaries justify them.

### High-level architecture

```text
React + TypeScript Web UI
          |
          v
      FastAPI API
          |
          +--------------------+
          |                    |
          v                    v
  Application Services    Job Orchestrator
          |                    |
          v                    v
  Research Engine APIs    Background Workers
          |
          +------------------------------------------------+
          |          |           |          |              |
          v          v           v          v              v
      Biomarker   Protein      Drug      Imaging       Microbiome
          |
          v
 Shared Scientific Infrastructure
          |
  +-------+---------+---------+---------+----------+
  |                 |         |         |          |
  v                 v         v         v          v
Dataset Registry  Feature   Model    Knowledge  Reporting
                  Store     Registry   Graph
  |
  v
PostgreSQL + Object Storage + Parquet/HDF5/AnnData
```

## Main components

### 1. API layer
FastAPI endpoints for projects, datasets, experiments, models, jobs and reports. Validate all input with Pydantic. Use versioned API routes, e.g. `/api/v1`.

### 2. Application layer
Coordinates use cases. It should not contain scientific algorithms. Examples:
- create project;
- register dataset;
- launch analysis job;
- retrieve experiment;
- compare model runs;
- export report.

### 3. Research engine layer
Each engine owns domain-specific preprocessing and algorithms. Engines expose typed interfaces and return structured results.

### 4. Scientific infrastructure
Shared utilities for:
- data validation;
- preprocessing contracts;
- dataset provenance;
- experiment tracking;
- model registry;
- metric calculation;
- explainability;
- report generation.

### 5. Background jobs
Long-running ingestion, training and imaging tasks must not block API requests. Use Prefect or a simple job queue initially. Record job state, progress, errors and logs.

### 6. Storage
- PostgreSQL: users, projects, dataset metadata, experiments, model metadata, audit events.
- Object storage: original and processed files. Use a local S3-compatible service such as MinIO in development, or a clearly abstracted local filesystem adapter.
- Parquet: tabular processed data.
- AnnData/H5AD: single-cell and expression matrices where appropriate.
- HDF5/Zarr: larger multidimensional arrays and image data.
- Qdrant or pgvector: literature embeddings if/when retrieval is added.

## Repository layout

```text
nexus-bioai/
├── apps/
│   ├── api/
│   ├── frontend/
│   └── worker/
├── nexus/
│   ├── core/
│   ├── projects/
│   ├── ingestion/
│   ├── datasets/
│   ├── biology/
│   ├── engines/
│   │   ├── biomarkers/
│   │   ├── proteins/
│   │   ├── drug_discovery/
│   │   ├── imaging/
│   │   ├── microbiome/
│   │   └── research_agent/
│   ├── ml/
│   │   ├── training/
│   │   ├── evaluation/
│   │   ├── explainability/
│   │   └── registry/
│   ├── knowledge/
│   ├── reporting/
│   └── security/
├── datasets/
│   ├── manifests/
│   ├── metadata/
│   └── processed/
├── experiments/
│   ├── configs/
│   └── notebooks/
├── tests/
│   ├── unit/
│   ├── integration/
│   ├── scientific/
│   └── performance/
├── infrastructure/
│   ├── docker/
│   └── database/
├── docs/
│   ├── architecture/
│   ├── research/
│   └── model-cards/
├── scripts/
├── pyproject.toml
├── docker-compose.yml
└── README.md
```

## Module contracts

Every research engine should implement a common protocol, adapted to its domain:

```python
class ResearchEngine(Protocol):
    def validate_input(self, request): ...
    def preprocess(self, request): ...
    def analyse(self, prepared_data): ...
    def evaluate(self, result, context): ...
    def export_result(self, result): ...
```

Do not force every engine to implement training. Some workflows are statistical or structural analyses rather than predictive models.

Each engine must define:
- input schema;
- output schema;
- supported data formats;
- validation rules;
- provenance requirements;
- algorithm and software versions;
- resource requirements;
- tests and limitations.

## Data model — initial entities

- `User`
- `Project`
- `Dataset`
- `DatasetVersion`
- `DatasetFile`
- `DataSource`
- `IngestionJob`
- `AnalysisRun`
- `Experiment`
- `ModelArtifact`
- `Metric`
- `ResearchEntity`
- `EvidenceReference`
- `Report`
- `AuditEvent`

Use immutable version records for datasets and model artefacts. Never silently overwrite source data.

## API sketch

```text
GET    /api/v1/health
POST   /api/v1/projects
GET    /api/v1/projects
POST   /api/v1/datasets
GET    /api/v1/datasets/{dataset_id}
POST   /api/v1/datasets/{dataset_id}/validate
POST   /api/v1/engines/biomarkers/runs
GET    /api/v1/runs/{run_id}
GET    /api/v1/runs/{run_id}/results
POST   /api/v1/models/{model_id}/evaluate
GET    /api/v1/experiments/{experiment_id}
```

Use asynchronous job IDs for expensive tasks. Return `202 Accepted` when a job is queued.

## Configuration and observability

- Use environment variables and Pydantic Settings.
- Never commit secrets.
- Use structured JSON logs.
- Include request IDs and job IDs in logs.
- Record resource use and job durations.
- Add health and readiness endpoints.
- Store errors in a safe, actionable form without leaking sensitive paths or data.

## Security baseline

- Validate file types, sizes and content.
- Store uploads outside the web root.
- Generate server-side file names.
- Scan untrusted uploads where practical.
- Use least-privilege database accounts.
- Apply authentication and project-level authorisation before multi-user use.
- Protect against path traversal, SQL injection, SSRF and unsafe deserialisation.
- Do not load arbitrary pickle files from untrusted sources.
- Maintain audit records for data and model access.
