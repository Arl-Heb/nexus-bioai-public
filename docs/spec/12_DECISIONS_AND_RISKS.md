# 12 — Decisions and Risks

## Decisions

### Modular monolith first
Reason: easier development, debugging and deployment for one developer. Split services only when necessary.

### Python owns scientific logic
Reason: testable, reproducible scientific workflows and access to the scientific Python ecosystem.

### React frontend separated from backend
Reason: clear API boundary and flexibility for a rich research interface. The frontend is not required for the earliest backend milestones.

### Local-first compute
Reason: lower dependence on paid model APIs and better control over research data. External services remain optional and must be explicitly configured.

### Dataset provenance is foundational
Reason: scientific results are only interpretable if the underlying data and processing are traceable.

## Main risks

### Scientific validity
Risk: impressive-looking models may be based on leakage, confounding or weak cohorts.
Mitigation: scientific tests, independent validation, model cards and explicit limitations.

### Dataset rights
Risk: public availability does not mean unrestricted redistribution or commercial use.
Mitigation: record terms, access classification and attribution for each dataset.

### Hardware limits
Risk: large imaging and protein models may exceed available GPU memory.
Mitigation: small initial datasets, batching, CPU fallback and configurable workloads.

### Scope creep
Risk: six engines plus a frontend and agent are too much to build simultaneously.
Mitigation: Phase 0 and Biomarker MVP first; add engines one at a time.

### LLM hallucinations
Risk: agent invents citations or misstates findings.
Mitigation: source-grounded retrieval, citation checks, deterministic tool execution and visible uncertainty.

### Security
Risk: uploaded files and scientific file formats can be untrusted.
Mitigation: strict validation, safe parsers, isolation, least privilege and no arbitrary code execution.

### Clinical overreach
Risk: research prototypes may be mistaken for medical advice.
Mitigation: research-only positioning, no patient-specific diagnosis or treatment, clear UI labels and no clinical deployment without appropriate regulatory and validation work.

## Open questions to decide later

- Which operating system and development environment will be the primary target?
- Which database/object-storage deployment should be used beyond local development?
- Which authentication provider is appropriate if multi-user access is introduced?
- Which literature sources and licences permit the intended retrieval/indexing?
- Which first GEO dataset best supports a clean, reproducible biomarker experiment?
