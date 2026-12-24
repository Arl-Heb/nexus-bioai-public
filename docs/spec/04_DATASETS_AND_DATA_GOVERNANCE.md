# 04 — Datasets and Data Governance

## Initial public research sources

Always check current terms, access conditions, citation requirements and permitted uses before downloading or redistributing data.

| Source | Data | Suggested engine | Access |
|---|---|---|---|
| NCBI GEO | Gene expression and functional genomics | Biomarkers | https://www.ncbi.nlm.nih.gov/geo/ |
| NCBI SRA | Sequencing reads | Omics ingestion | https://www.ncbi.nlm.nih.gov/sra |
| NCI Genomic Data Commons | Cancer genomics and related data | Biomarkers | https://portal.gdc.cancer.gov/ |
| RCSB Protein Data Bank | Protein and molecular structures | Protein | https://www.rcsb.org/ |
| ChEMBL | Bioactivity and compound data | Drug discovery | https://www.ebi.ac.uk/chembl/ |
| PubChem | Chemical compounds and properties | Drug discovery | https://pubchem.ncbi.nlm.nih.gov/ |
| TCIA | Medical imaging collections | Imaging | https://www.cancerimagingarchive.net/ |
| Human Microbiome Project | Microbiome research | Microbiome | https://commonfund.nih.gov/hmp |
| Europe PMC | Biomedical literature and metadata | Research agent | https://europepmc.org/ |
| PubMed | Biomedical citations and abstracts | Research agent | https://pubmed.ncbi.nlm.nih.gov/ |

## Initial dataset strategy

Start small:
1. One manageable GEO expression study with clear sample metadata.
2. A second independent GEO study for external validation.
3. A small set of PDB structures.
4. A selected ChEMBL activity table for one target/assay family.
5. One manageable TCIA collection.
6. One microbiome study with clear taxonomy and sample metadata.

Avoid downloading entire repositories initially. Prefer documented API access and selected studies.

## Dataset manifest example

```yaml
dataset_id: geo_example_001
name: Example public expression study
source:
  repository: GEO
  accession: GSEXXXX
  url: https://www.ncbi.nlm.nih.gov/geo/
  retrieved_at: "YYYY-MM-DD"
access:
  classification: public
  license_or_terms: "Verify source terms"
  controlled_access: false
biology:
  organism: "Homo sapiens"
  modality: transcriptomics
  tissue: "document from source"
study:
  design: "document from source"
  sample_count: null
files:
  - path: "raw/example_file"
    sha256: "populate during ingestion"
processing:
  pipeline_version: "0.1.0"
  steps: []
quality:
  status: pending
```

Do not use invented values in real manifests. The example is a schema illustration.

## Ingestion pipeline

1. Discover dataset.
2. Fetch source metadata.
3. Verify access and terms.
4. Download to quarantine/staging.
5. Calculate checksum.
6. Validate file format and size.
7. Parse metadata.
8. Run domain-specific QC.
9. Transform into a standard internal representation.
10. Register dataset version.
11. Store source and processing provenance.
12. Make dataset available to engines.

## Governance requirements

- Retain source attribution.
- Record dataset version and retrieval date.
- Respect controlled-access boundaries.
- Never attempt to bypass access controls.
- Do not redistribute data unless terms allow it.
- Avoid real identifiable patient data during development.
- Prefer synthetic data for tests and demos.
- De-identification does not automatically remove all re-identification risk.
- Keep dataset licence and use restrictions visible in the UI.
- Make deletion and retention policies explicit.
- Do not send restricted datasets to third-party LLM services.

## Data quality checks

Common checks:
- file integrity;
- schema and column types;
- duplicate identifiers;
- missing values;
- invalid numerical values;
- sample/feature orientation;
- metadata consistency;
- label balance;
- outlier review;
- batch and cohort metadata;
- data leakage risks.

A dataset must not silently pass if critical metadata is absent. Report warnings and block analyses that cannot be interpreted safely.
