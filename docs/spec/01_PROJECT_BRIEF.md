# 01 — Project Brief

## Working name

**NEXUS BioAI**

A modular computational biology and experimental medical AI research platform.

## One-sentence vision

NEXUS BioAI helps researchers explore complex biological datasets by combining reproducible scientific computing, machine learning, molecular informatics, medical-image analysis, microbiome analysis and evidence-grounded literature retrieval.

## Product philosophy

NEXUS should be:
- **Python-first:** the scientific and ML logic lives in Python modules, not only in external APIs.
- **Research-oriented:** experiments, datasets, preprocessing and model versions are traceable.
- **Modular:** each engine can be used independently.
- **Reproducible:** a saved experiment can be rerun with the same data and configuration.
- **Evidence-aware:** findings distinguish observed data, model predictions, published evidence and hypotheses.
- **Local-first:** support local CPU/GPU execution and local language models where practical.
- **Honest about uncertainty:** no unsupported claims of clinical validity.

## Intended users

Initial audience:
- software developer learning scientific Python and AI engineering;
- computational biology and biomedical AI enthusiasts;
- students and researchers experimenting with public datasets.

Potential future audience:
- research teams needing repeatable analysis workflows;
- bioinformatics developers;
- biomedical data science groups.

## Core capabilities

1. Discover, import and catalogue public research datasets.
2. Validate data structure, metadata, quality and provenance.
3. Run specialist analysis engines.
4. Train and evaluate machine-learning models.
5. Compare experiments and retain their full configurations.
6. Explore biological entities and their relationships.
7. Retrieve scientific literature with citations and evidence snippets.
8. Generate reproducible research reports.

## Six research engines

### A. Biomarker Discovery
Analyse gene-expression and other omics datasets; perform quality control, differential analysis, feature selection, classification, external validation and explanation.

### B. Protein Intelligence
Process protein sequences and structures; perform sequence similarity, domain and motif exploration, embedding-based representations and structure comparison.

### C. Drug Discovery Research
Represent compounds with molecular fingerprints and descriptors; explore chemical similarity, target/bioactivity data and carefully scoped property-prediction experiments.

### D. Medical Imaging Intelligence
Process public research images; support image classification, segmentation, patch workflows, morphology analysis and explainability.

### E. Microbiome Intelligence
Analyse microbial abundance tables; calculate diversity, dissimilarity, ordination and differential abundance, while accounting for compositional data.

### F. Research Intelligence Agent
Retrieve literature and platform results, connect entities, answer research questions with citations, and distinguish evidence from hypotheses.

## Explicit non-goals for the initial product

- Clinical diagnosis or triage.
- Treatment or medication recommendations.
- Patient-specific risk predictions.
- Clinical deployment or integration into real care pathways.
- Claims that an in-silico result proves a drug works.
- Unreviewed automated interpretation of personal medical records.
- Autonomous scientific claims without reproducible evidence.

## Product success measures

- A new dataset can be ingested through a documented connector.
- A researcher can run a baseline experiment end-to-end.
- The experiment can be reproduced from its saved manifest and configuration.
- Model results include suitable metrics and limitations.
- An independent dataset can be used for external validation.
- The UI makes data provenance and experiment status easy to inspect.
- The codebase has automated tests, type checks and clear documentation.
