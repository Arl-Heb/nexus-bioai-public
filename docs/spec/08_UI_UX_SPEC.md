# 08 — UI/UX Specification

## Visual direction

Create a premium scientific research environment rather than a generic hospital dashboard.

Visual character:
- deep navy/charcoal foundation;
- restrained teal, cyan and violet accents;
- high-contrast typography;
- precise scientific charts;
- clear status indicators;
- generous spacing;
- minimal decorative animation;
- responsive desktop and tablet layouts.

Avoid:
- excessive glowing effects;
- tiny chart labels;
- decorative 3D graphics that slow the application;
- misleading red/green health status conventions;
- displaying model predictions as clinical alerts.

## Navigation

1. Research Overview
2. Data Observatory
3. Biomarker Lab
4. Protein Lab
5. Molecular Lab
6. Imaging Lab
7. Microbiome Lab
8. Research Intelligence
9. Model Laboratory
10. Knowledge Graph
11. Experiment History
12. Settings

## Research Overview

Display:
- active projects;
- recent experiments;
- dataset ingestion jobs;
- model training jobs;
- recent reports;
- platform health;
- compute status.

## Data Observatory

Dataset cards should show:
- source;
- modality;
- organism;
- sample count;
- access status;
- licence/terms status;
- ingestion state;
- QC state;
- version.

Provide search, filtering and a detailed provenance panel.

## Engine workflow

Every engine should have:
1. Overview and intended use.
2. Dataset selection.
3. Input validation.
4. Configuration.
5. Run review.
6. Job progress.
7. Results.
8. Explainability.
9. Provenance.
10. Export.

Do not launch an expensive job without showing the user its configuration and resource implications.

## Experiment History

Support:
- run filtering;
- side-by-side comparison;
- metrics comparison;
- dataset and code version display;
- configuration diff;
- rerun from saved configuration.

## Accessibility and usability

- keyboard navigation;
- visible focus states;
- semantic labels;
- responsive layouts;
- readable chart legends;
- colour-independent status communication;
- loading, empty and error states;
- clear navigation and breadcrumbs;
- no information conveyed by colour alone.

## Reports

Reports should include:
- research question;
- dataset details;
- methods;
- preprocessing;
- results;
- uncertainty;
- limitations;
- references;
- reproducibility metadata.
