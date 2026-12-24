# 06 — Technology Stack and Local Compute

## Recommended stack

### Backend
- Python 3.12 or newer compatible with selected scientific packages.
- FastAPI.
- Pydantic v2.
- SQLAlchemy 2.
- Alembic.
- PostgreSQL.

### Scientific computing
- NumPy.
- SciPy.
- Pandas and/or Polars.
- statsmodels.
- scikit-learn.
- XGBoost.
- PyTorch.

### Domain libraries
- Biopython.
- Scanpy and AnnData.
- scikit-bio.
- RDKit.
- MONAI.
- OpenCV.
- SimpleITK and pydicom as required.

### Operations
- MLflow.
- Prefect.
- Docker Compose.
- pytest.
- Ruff.
- mypy or pyright.
- pre-commit.
- GitHub Actions.

### Frontend
- React.
- TypeScript.
- Vite.
- A consistent component system.
- Plotly for scientific visualisation.

## Local hardware

Target developer workstation:
- NVIDIA RTX 4070 Ti;
- 64 GB system RAM;
- local SSD/NVMe storage.

This is sufficient for many tabular ML experiments, moderate image models, embeddings and selected local LLMs. It is not a guarantee that every large model or dataset will fit in GPU memory.

## Compute strategy

- CPU by default for ingestion, database work and many statistical tasks.
- GPU for neural network training, image workloads and supported embeddings.
- Use batch processing and memory mapping.
- Store large raw data on disk.
- Cache expensive intermediate outputs.
- Use mixed precision only when supported and numerically appropriate.
- Provide configurable batch size and worker count.
- Detect GPU availability at runtime.
- Fall back to CPU with a clear performance warning.
- Record device, memory and software versions in experiment metadata.

## Local LLM strategy

Use Ollama or another local inference runtime as an optional provider. Keep an abstraction so the research agent can also run without an LLM.

Do not make a local LLM responsible for scientific calculations. Call deterministic Python functions for statistics, model evaluation, molecular descriptors and data transformations.

## Dependency management

Use `pyproject.toml` with optional dependency groups, for example:
- `api`
- `science`
- `biology`
- `imaging`
- `gpu`
- `dev`

Scientific packages can have platform-specific installation requirements. Pin and test compatible versions rather than blindly installing every package into one environment.

## Storage strategy

- PostgreSQL for metadata and relational entities.
- Parquet for tabular datasets.
- AnnData/H5AD for single-cell expression.
- Zarr/HDF5 for larger arrays where suitable.
- Object storage for raw files and model artefacts.
- Separate raw, processed and derived data.
- Never edit raw source data in place.
