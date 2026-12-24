# 05 — ML and Scientific Validation

## General principles

NEXUS is a research environment. Model performance is conditional on dataset, cohort, labels, preprocessing and evaluation design. Never equate a high score with biological truth or clinical usefulness.

## Experiment lifecycle

1. Define a research question before modelling.
2. Register dataset versions and inclusion criteria.
3. Create a data dictionary.
4. Perform exploratory QC.
5. Define a leakage-resistant split.
6. Establish a simple baseline.
7. Fit preprocessing only on training data.
8. Tune using training/validation data.
9. Evaluate once on the held-out test set.
10. Evaluate on an independent cohort where possible.
11. Assess calibration and subgroup performance where appropriate.
12. Record errors and limitations.
13. Register model artefact and complete configuration.

## Validation patterns

### Tabular and omics
- Group splits by patient/subject when multiple samples per person exist.
- Use nested cross-validation for model selection when appropriate.
- Keep feature selection inside each training fold.
- Consider batch, site and cohort effects.
- Use independent cohort validation.

### Imaging
- Split at patient/study level.
- Avoid distributing slices from one patient across train and test.
- Check near-duplicate images.
- Report patient-level and image-level metrics distinctly.
- Evaluate segmentation with Dice and/or IoU where appropriate.

### Molecules
- Use scaffold-aware splits where appropriate.
- Avoid duplicate structures crossing partitions.
- Examine assay and target heterogeneity.
- Report applicability domain and uncertainty.

### Microbiome
- Account for compositionality.
- Consider sequencing depth, repeated measures and confounding.
- Use appropriate transformations and statistical methods.
- Avoid treating relative abundance as absolute abundance.

## Metrics

Classification:
- AUROC;
- AUPRC;
- sensitivity/recall;
- specificity;
- precision;
- F1;
- confusion matrix;
- calibration/Brier score.

Regression:
- MAE;
- RMSE;
- R-squared;
- residual analysis.

Segmentation:
- Dice;
- IoU;
- boundary metrics where appropriate.

Statistical analysis:
- effect size;
- confidence interval;
- raw p-value;
- adjusted p-value;
- sample size;
- assumptions and test details.

## Explainability

Use suitable methods:
- permutation importance;
- SHAP;
- coefficients for linear models;
- Grad-CAM for relevant image models;
- feature ablation;
- error and subgroup analysis.

Explainability methods describe model behaviour, not necessarily causal biological mechanisms.

## Reproducibility record

Every run should record:
- run ID;
- project ID;
- dataset IDs and versions;
- source checksums;
- code commit;
- dependency lockfile/version;
- preprocessing configuration;
- random seeds;
- split strategy;
- model class and hyperparameters;
- hardware details;
- metrics;
- artefact checksums;
- warnings;
- start/end timestamps.

## Model card template

- Model name and version.
- Intended research use.
- Prohibited uses.
- Training data description.
- Evaluation data description.
- Preprocessing.
- Architecture and hyperparameters.
- Metrics and confidence intervals.
- Known failure modes.
- Subgroup performance.
- Limitations.
- Reproducibility instructions.
- Source and licence information.
