# Public data sources: terms as read

What follows was read on 2026-12-23 from each source's own pages, and is a record of what those
pages said, not legal advice. Terms change: read them again before a dataset is redistributed or
published. `docs/spec/04_DATASETS_AND_DATA_GOVERNANCE.md` lists the sources the project means to
use; this file records the four whose terms have actually been checked.

Every dataset NEXUS registers carries the terms in `access.license_or_terms` of its manifest, so a
dataset that leaves this project carries its conditions with it. The connectors fill that field in
from the source itself rather than from a constant written here.

## ChEMBL

- Licence: Creative Commons Attribution-ShareAlike 3.0 Unported, stated in the `LICENSE` file of
  each release directory and in that directory's `README`.
- Attribution, as `REQUIRED.ATTRIBUTION` and the `README` ask for it: name the resource and the
  release, for example "ChEMBL data is from https://www.ebi.ac.uk/chembl - the version of ChEMBL is
  ChEMBL_37", keep the ChEMBL identifiers, and display the release number.
- Share-alike: a work built from the data and passed on has to carry the same licence. So a table
  derived from ChEMBL does not belong in this repository under its own licence; keep such tables as
  registered datasets, where the manifest states the terms.
- Citation: Mendez D, Gaulton A, Bento AP, et al. ChEMBL: towards direct deposition of bioassay
  data. Nucleic Acids Res. 2019 47(D1):D930-D940. DOI: 10.1093/nar/gky1075
- EMBL-EBI's terms of use add no restriction of their own beyond the data owner's, ask for
  attribution in accordance with good scientific practice, and say that a client whose request rate
  would stop others being served will be blocked.
- Read from: `ftp.ebi.ac.uk/pub/databases/chembl/ChEMBLdb/latest/` (LICENSE, README,
  REQUIRED.ATTRIBUTION) and `https://www.ebi.ac.uk/about/terms-of-use/`.
- Hosts needed: `www.ebi.ac.uk` for the web services, `ftp.ebi.ac.uk` for release files.

## PubChem

- There is no single licence. PubChem's download page says the data comes from hundreds of
  contributors, that a contributor may state its own licence, and that one should check with the
  data source for the current terms. Licence information is shown per assertion in the record's
  provenance.
- NCBI's own policy applies to the rest: no restriction from NCBI, but submitters may claim rights.
- Request limit: no more than 5 requests a second, and a request is cut off after 30 seconds.
  API keys to exceed the limit are not offered.
- Citation: Kim S, Chen J, Cheng T, et al. PubChem 2025 update. Nucleic Acids Res.
  2025;53(D1):D1516-D1525. DOI: 10.1093/nar/gkae1059
- Because the terms are per contributor, a PubChem connector has to record the source of each
  record and its stated licence, not one licence for the dataset. That is why ChEMBL was built
  first: one licence covers the whole release.
- Read from: `https://pubchem.ncbi.nlm.nih.gov/docs/downloads`, `/docs/programmatic-access` and
  `/docs/citation-guidelines`. Those pages are built in the browser; the text itself is at
  `https://pubchem.ncbi.nlm.nih.gov/pcfe/docs/markdown/<page>.md`.
- Hosts needed: `pubchem.ncbi.nlm.nih.gov`, and `ftp.ncbi.nlm.nih.gov` for bulk files.

## NCBI GEO

- NCBI's molecular data policy covers gene expression data: NCBI places no restriction on the use
  or distribution of the data in its molecular databases and does not accept data whose submitter
  asked for such restrictions. But some submitters, or the country the data came from, may claim
  patent, copyright or other rights, and NCBI has no rights to pass on, so it cannot give
  permission on their behalf. The terms of an individual study therefore have to be checked study
  by study.
- Human genomic data has its own expectations under the NIH Genomic Data Sharing policy. Anything
  that is not open-access does not belong in NEXUS: `Access.controlled_access` is fixed at false.
- GEO's own disclaimer page, `https://www.ncbi.nlm.nih.gov/geo/info/disclaimer.html`, could not be
  read: `www.ncbi.nlm.nih.gov` answers an automated client with a browser check. A GEO connector
  should download from `ftp.ncbi.nlm.nih.gov/geo/`, which serves the same records over HTTPS
  without that check, and a person should read the disclaimer page before data is redistributed.
- Read from: `https://www.ncbi.nlm.nih.gov/home/about/policies/` and
  `https://ftp.ncbi.nlm.nih.gov/geo/README.txt`.
- Hosts needed: `ftp.ncbi.nlm.nih.gov` for downloads, `eutils.ncbi.nlm.nih.gov` to search.

## RCSB Protein Data Bank

- Licence: the wwPDB policy puts the data files in the PDB archive under the CC0 1.0 Universal
  Public Domain Dedication. Data from the RCSB programmatic APIs is under the same licence, except
  where it comes from an integrated external resource, which keeps that provider's restrictions.
- Attribution: users are encouraged, not required, to attribute the authors of the structure. An
  entry should be cited by its PDB ID together with the structure publication, or, where there is
  none, by the deposition year, authors, title and the entry's DOI.
- Images and the educational PDB-101 material are separate: CC-BY-4.0, and Molecule of the Month
  text needs permission. None of that is data NEXUS uses.
- Read from: `https://www.rcsb.org/pages/policies`.
- Hosts needed: `files.rcsb.org` for entry files; `data.rcsb.org` and `search.rcsb.org` for the
  APIs, which have not been allowed and are not used.

## What this means for the build

1. ChEMBL first, for measured compound activity: one licence for the whole release, and an
   attribution the connector can write into every manifest. Done, see `nexus/connectors/chembl.py`.
2. The PDB next, for real structures: CC0 asks nothing of us, and the parser and comparison already
   exist.
3. GEO after that, one study at a time, with the study's own terms recorded in the manifest.
4. PubChem last, because each record's terms have to be carried separately.

## Hosts this needs

A session or deployment that runs these connectors needs outbound access to the hosts listed under
each source above. They are allowed in the `nexus-bioai` cloud environment this was built in.
Nothing else should be reachable: the connectors address one host each and follow no redirects.

## Studies used so far

- ChEMBL: target CHEMBL203 (EGFR), IC50, binding assays, release ChEMBL_37. Attribution as above.
- RCSB PDB: entries 1MBN, 2HHB, 1ASH, 2LHB, 1ECD. CC0; cite each by PDB identifier and publication.
- GEO: GSE121812, ten pairs of BCLC stage 0 hepatocellular carcinoma and adjacent non-tumorous
  liver, Agilent GPL13497. The submitters state informed consent, approval by the Ethics Committee
  of Eastern Hepatobiliary Surgery Hospital, and permission from it to submit the data to GEO. Read
  from the series matrix header itself; the whole statement is in the dataset's manifest.

None of this data is committed to the repository. Each connector fetches it on demand, and the
terms travel with the dataset in its manifest.
- GEO: GSE23087 (lung) and GSE133924 (small airway epithelium), both GPL570, both from the
  Department of Genetic Medicine at Weill Cornell. Smoking status, ethnicity and a pseudonymous
  participant identifier are recorded; 69 participants appear in both studies, which is why
  external validation across them is refused by default.
- GEO: GSE87072, "Gene expression profiles from PBMCs collected from chronic smokers and moist
  snuff consumers", GPL570, 120 samples in three groups of 40 (cigarette smokers, moist snuff
  users, non-tobacco users), RMA, so log2. Submitted by G. L. Prasad of RAI Services Company, a
  tobacco company, and unrelated to the Weill Cornell studies above; the series states a cross
  sectional design in generally healthy males aged 35 to 60, after overnight confinement and
  fasting, and links BioProject PRJNA343430. **Its header carries no consent or ethics statement
  of its own**, unlike GSE121812; it is covered only by GEO's general position, that NCBI adds no
  restriction but submitters may claim rights it cannot pass on. Read from the series matrix
  header on 2026-12-23. The study is used here as a validation cohort only, and its funding is
  worth stating wherever its result is quoted.
- GEO: GSE7895, "Reversible and Permanent effects of Tobacco Smoke Exposure on Airway Epithelial
  Gene Expression", GPL96 (Affymetrix U133A), 104 bronchial epithelium samples from 21 never, 31
  former and 52 current smokers, submitted by Jennifer Beane and Avrum Spira of Boston University
  Medical Center, published as PubMed 17894889. Unrelated to the Weill Cornell studies and to the
  blood cohort. Its header states no consent or ethics statement either, and no processing line;
  the values run from -0.29 to 14.8 with a median of 3.4, which is a log2 scale and nothing else,
  so that is what it was fetched as.
- GEO platform annotations (`GPLnnn/<platform>/annot/<platform>.annot.gz`), used to map each probe
  to a gene: these are NCBI's own compilation from Entrez Gene rather than a submitter's file, so
  NCBI's general position covers them, the same as for the series. Each one carries the date it
  was built, which the dataset description records, because an annotation of 2016 is not a
  statement about today's gene models. GEO has annotated only some platforms: GPL570, GPL96,
  GPL571, GPL6244, GPL6947 and GPL10558 among them, but not the Agilent GPL13497 or the
  Affymetrix HTA 2.0 GPL17586, for which the connector says so rather than guessing.

## MGnify

- MGnify is an EMBL-EBI resource. EMBL-EBI's terms of use (revised 14 October 2026) add no
  restriction beyond the data owner's, expect attribution, and block a client whose use would stop
  others being served. MGnify's own documentation site, `docs.mgnify.org`, was not reachable and has
  not been read, so any further terms stated only there are unknown.
- Read from: `https://www.ebi.ac.uk/about/terms-of-use/`. Host needed: `www.ebi.ac.uk`.
- Used: MGYS00001188 (BioProject PRJNA313391), 120 gastric mucosa samples from Qingdao Municipal
  Hospital. The publication, Wang L, et al. Gastric Mucosa-Associated Microbial Signatures of Early
  Gastric Cancer. Front Microbiol. 2020;11:1548, doi:10.3389/fmicb.2020.01548 (CC BY 4.0), states
  approval by the hospital's research ethics committee and written informed consent. The licence is
  the article's; the submitters state none for the reads. Not committed to the repository.

## NCBI SRA

- NCBI's molecular data policy, described under GEO above, covers SRA: no restriction from NCBI, but
  submitters may claim rights. Runs are read from NCBI's public bucket,
  `sra-pub-run-odp.s3.amazonaws.com`.
- Used: PRJNA481413, 263 gastric mucosa biopsies. Published as He C, et al. Convergent dysbiosis of
  gastric mucosa and fluid microbiome during stomach carcinogenesis. Gastric Cancer.
  2022;25:837-849, doi:10.1007/s10120-022-01302-z. **The article is not open access, so its ethics
  and consent statement has not been read**; a person with access should read it before the data is
  redistributed. Not committed to the repository.
- The naming reference is SILVA as MGnify serves it, `pipeline-5.0/ref-dbs/silva_ssu-20200130.tar.gz`
  on `ftp.ebi.ac.uk`. SILVA's own site was not reachable and its licence was not read, so the
  reference is downloaded on demand and not redistributed.
