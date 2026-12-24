# 07 — Development Roadmap

Build this over months. Each phase should end with a usable, tested increment.

## Phase 0 — Engineering foundation

Deliver:
- repository and Python package structure;
- dependency management;
- configuration;
- structured logging;
- FastAPI application;
- health endpoint;
- PostgreSQL and migrations;
- Docker Compose;
- pytest and lint/type-check configuration;
- CI workflow;
- contributor documentation.

Acceptance:
- fresh clone can be installed using documented steps;
- API starts locally;
- health endpoint works;
- database migration succeeds;
- tests and lint pass in CI.

## Phase 1 — Dataset registry and ingestion

Deliver:
- dataset and dataset-version models;
- manifest schema;
- source metadata abstraction;
- file checksum utility;
- safe download/staging process;
- file validation;
- dataset detail API;
- synthetic sample dataset;
- provenance display.

Acceptance:
- a synthetic dataset can be registered;
- metadata and checksum are persisted;
- invalid files are rejected with useful errors;
- original data is never overwritten.

## Phase 2 — Biomarker Discovery MVP

Deliver:
- matrix and metadata loader;
- QC report;
- exploratory statistics;
- baseline logistic regression;
- Random Forest comparison;
- leakage-safe split;
- metrics and feature importance;
- reproducible run record;
- downloadable report.

Acceptance:
- an end-to-end synthetic analysis runs;
- tests detect deliberate leakage and invalid inputs;
- all outputs include data and software provenance;
- report distinguishes exploratory findings from validated claims.

## Phase 3 — External validation and experiment tracking

Deliver:
- MLflow integration;
- model registry metadata;
- experiment comparison;
- independent cohort evaluation;
- calibration and subgroup analysis;
- model cards.

Acceptance:
- two independent dataset versions can be compared;
- run configurations can be reproduced;
- model artefacts are versioned.

## Phase 4 — Protein Intelligence

Deliver:
- FASTA ingestion;
- sequence validation;
- sequence descriptors;
- BLAST integration;
- protein metadata;
- selected PDB/mmCIF structure viewer integration;
- similarity report.

Acceptance:
- sequence and structure workflows work on small public examples;
- external tool versions and database versions are recorded.

## Phase 5 — Drug Discovery Research

Deliver:
- SMILES ingestion and validation;
- RDKit descriptors;
- Morgan fingerprints;
- Tanimoto similarity;
- selected ChEMBL activity ingestion;
- baseline activity prediction;
- scaffold split;
- applicability-domain warnings.

Acceptance:
- compound records are traceable;
- duplicate structures are handled;
- model results report split design and limitations.

## Phase 6 — Microbiome Intelligence

Deliver:
- abundance and taxonomy loaders;
- QC;
- diversity metrics;
- Bray–Curtis distance;
- ordination;
- PERMANOVA;
- compositional analysis pathway;
- cohort comparison report.

Acceptance:
- sample metadata joins are validated;
- analysis records transformations and assumptions;
- synthetic known-pattern tests pass.

## Phase 7 — Imaging Intelligence

Deliver:
- image metadata and format handling;
- preprocessing pipeline;
- patient-level splitting;
- baseline classification;
- U-Net segmentation experiment;
- visual overlays;
- MONAI integration;
- model evaluation report.

Acceptance:
- no patient leakage across splits;
- image geometry and metadata are preserved where relevant;
- CPU/GPU behaviour is documented.

## Phase 8 — Knowledge graph and Research Agent

Deliver:
- entity and relationship schema;
- literature source connectors;
- retrieval and indexing;
- citation-preserving answers;
- query-to-analysis tool routing;
- evidence and uncertainty labels.

Acceptance:
- every literature-derived factual answer has traceable sources;
- agent cannot execute arbitrary code or unrestricted database queries;
- generated findings can be traced to actual NEXUS run IDs.

## Phase 9 — Multi-modal research

Deliver:
- cross-engine entity linking;
- multi-modal project workspace;
- late-fusion experiments;
- graph-based exploration;
- comparison and evidence reports.

Acceptance:
- modality compatibility is validated;
- missing modality handling is explicit;
- results are compared against single-modality baselines;
- no claim of causal mechanism from correlation alone.

## Phase 10 — Product hardening

Deliver:
- authentication and authorisation;
- project isolation;
- audit logs;
- security testing;
- backup and restore;
- monitoring;
- performance profiling;
- accessibility review;
- installation and deployment documentation.

Acceptance:
- security and scientific validation checklists pass;
- no secrets in repository;
- backup restore is tested;
- all core workflows have automated tests.

## Recommended order

Do not build all engines in parallel. Build the shared platform and Biomarker MVP first. Then add Protein and Drug Discovery, followed by Microbiome and Imaging. Add the research agent once there are real platform results for it to retrieve.
