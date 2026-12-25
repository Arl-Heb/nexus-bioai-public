# Test results

Recorded on 2026-12-23 on Linux with four CPU cores, no GPU, and PostgreSQL 16.

| Check | Command | Result |
|---|---|---|
| Tests, Python 3.12 | `uv run pytest` | 973 passed |
| Tests, Python 3.12, earlier | `uv run pytest --cov` | 368 passed, 95% branch coverage |
| Tests, Python 3.13 | `uv run pytest` | 214 passed, before the last four engines were added |
| Lint and format | `uv run ruff check .` and `uv run ruff format --check .` | Passed |
| Types | `uv run mypy` (strict) | No issues |
| Security lint | `uv run bandit -q -c pyproject.toml -r apps nexus scripts` | No issues |
| Dependencies | `uv run pip-audit --skip-editable` | No known vulnerabilities |
| Migrations match models | `uv run alembic check` | No differences |

Docker Compose, the CI workflow, Windows, macOS and a real GPU were **not** tested. See
[KNOWN_ISSUES.md](KNOWN_ISSUES.md).

Also checked by hand, from a fresh clone with the documented commands: the API and worker started, a
dataset was uploaded with `curl`, and an analysis finished. A worker killed during a run left the run
marked as `worker_lost`, and the rerun succeeded.

## What the tests cover

- **Unit:** settings, logging, storage, hardware detection, manifests, table validation, report
  escaping.
- **Dashboard:** the SVG builders against their own geometry and against infinite and missing
  values, the Markdown subset against raw HTML, `javascript:` URLs and malformed tables, a panel
  test that fails if any registered engine has no page of its own, and every page end to end
  through the application, including sign-in, the role the keys page needs, and a reader key that
  must not see a project it was not granted.
- **Integration:** migrations in both directions, the API, uploads, concurrent registration,
  immutability, the job queue, crashed and competing workers, reruns, tampered files, unsafe models
  and the command line.
- **Scientific, literature:** tokenising and term counting against hand-computed answers, shares
  against their definition, duplicate detection by DOI and by title, co-authorship pairs, and a
  fabricated corpus with a known change in terms.
- **Scientific, imaging:** the focus measure against blur, signal to noise against its definition,
  Otsu's threshold against a two-intensity image, the watershed against two overlapping discs, Dice
  against hand-computed overlaps, and the whole engine against images with planted objects.
- **Scientific, compounds:** descriptors against known molecules, the drug-likeness rules against
  their published thresholds, PAINS alerts against a catechol, Tanimoto against its own definition,
  scaffolds and series recovery.
- **Scientific, proteins:** descriptors match published values for ubiquitin; alignment scores match
  an independent implementation of the Smith-Waterman recurrences; identity and coverage match hand
  calculations; unrelated sequences yield about as many matches as the E-value predicts; and known
  families are recovered exactly.
- **Scientific, biomarkers:** known effects are recovered; false discoveries stay controlled when nothing
  differs; random labels score about 0.5 AUROC; deliberate leakage is detected; held-out samples
  cannot influence training; statistics match SciPy and scikit-learn; and external validation fails
  when the effect is absent.

## Demonstration on synthetic data

`uv run nexus demo` with its default settings (120 subjects and 500 features, 15 of which truly
differ), plus 20 synthetic protein sequences:

| Model | Cross-validated AUROC | Held-out AUROC (95% CI) |
|---|---|---|
| logistic_regression | 0.723 | 0.924 (0.813 to 1.000) |
| random_forest | 0.765 | 0.847 (0.700 to 0.969) |
| gradient_boosting | 0.751 | 0.831 (0.670 to 0.964) |

Cross-validation chose the random forest. On the second synthetic cohort it scored 0.851
(0.776 to 0.914).

Among the proteins, 30 of 190 compared pairs matched significantly, recovering all 5 families as
clusters.

Database search, on 5 families of 4 members, with BLAST+ 2.12.0 and HMMER 3.4: both tools returned
exactly the within-family pairs and no pair from another family, and every sequence matched itself
over its whole length with 100% identity under blastp. Searching two sets generated from different
seeds returned no hits at all. In the demonstration, 20 sequences searched against a second cohort of
the same families returned 40 hits, two per query, every one of them in the query's own family, at
57% to 65% identity.

Structure comparison, on 3 folds of 3 members: every fold was recovered exactly as a cluster, with
RMSD below 3 angstrom within a fold and above the 4 angstrom threshold between folds. Two identical
copies of one fold superposed to 0.001 angstrom, and 0.5 angstrom of coordinate noise per axis gave
0.87 angstrom RMSD, which is what the normal distribution predicts. The superposition agrees with
Biopython's `Superimposer` to six significant figures.

Tuning (three candidates for the logistic model, two inner folds, three outer folds) on eight
cohorts of random labels gave a mean cross-validated AUROC of 0.5, which is what an honest nested
loop must give.

Microbiome, on 80 samples and 150 taxa with 10 affected: all 10 were recovered at a 5% false
discovery rate with no false positives, each in the direction planted, and PERMANOVA separated the
groups (pseudo-F 7.98, p = 0.005, R squared 0.093). With no taxon affected, nothing was significant
and PERMANOVA found nothing.

These numbers only show that the software works. They say nothing about real biology.

Compounds: descriptors were checked against known molecules rather than against RDKit itself.
Aspirin's molecular weight is 180.16 (C9H8O4), with one hydrogen bond donor, three acceptors and a
polar surface area of 63.6 square angstrom, all as published; caffeine is 194.19 (C8H10N4O2) with no
rotatable bonds and two rings; ibuprofen is 206.29 (C13H18O2) with logP above 3, and all three pass
Lipinski's rules with no violations. A catechol, which is in RDKit's PAINS catalogue, raises an
alert and caffeine does not. Tanimoto similarity is 1 against itself, symmetric, and 0 between
methane and benzene. Scaffold grouping reduced two differently substituted benzenes to one benzene
scaffold and gave an alkane no scaffold at all. Every one of the 396 core and substituent-pair
combinations the generator can produce parses, and the largest set it offers, 180 compounds, contains
no repeated structure. Each generated series was recovered as exactly one scaffold group.

Imaging: on generated images the object count was recovered exactly in every image, the segmentation
overlapped the planted mask by a Dice coefficient above 0.95, and the mean measured area sat between
the planted area and 15% above it, which is the spread the point-spread blur adds. The variance of
the Laplacian fell monotonically with increasing blur, by more than a factor of ten from sharp to
four-pixel blur. A white top hat with a radius larger than the objects reduced the standard deviation
of a linear background by more than five times while leaving both objects segmentable. With twelve
extra objects planted in one group of twenty images, the object count came out as the only
significant difference at a 5% false discovery rate; with nothing planted, at most one seed in eight
produced any finding at all and the object count was never significant. In the demonstration, 355
objects were segmented in 12 images and the planted difference in count was found (p = 0.004,
q = 0.029).

Literature: on a fabricated ten-record corpus where one term was planted in the recent half and
another in the earlier half, the engine recovered both exactly (the recent term at 0% then 100%, the
earlier one the other way round), counted every journal and author correctly, and grouped the two
authors who always publish together separately from the one who never does. Word pairs are not
invented across the boundary between a title and an abstract, which a test checks directly. Every
citation in a report was matched back to the row it came from, field by field.

The PubMed connector was tested against a local fake service that answers like E-utilities: a
structured abstract is joined with its labels, a DOI is read from either place it can appear, a
"2019 Spring" medline date yields 2019, a record with no identifier is dropped rather than guessed
at, requests carry the tool name and no personal detail, batches are spaced out, and a refusal, a
network error, an unreadable response and an empty result each raise `tool_unavailable`.

It was then run against the real service on 2026-12-22. A search for colorectal cancer listed 9,999
records and 9,968 were written in just under two minutes; the other 31 were listed by PubMed but not
returned in a usable form, and are reported as left out. That corpus, one of 1,000 records and one
of 200 were each registered without errors and profiled to a report. The largest took 3 seconds to
register and 38 seconds to profile, on a machine that was doing nothing else. Profiling a corpus of
that size later fell to 7 seconds, when co-authorship was reworked.

Performance was measured rather than guessed at, with `scripts/benchmark.py`; the numbers, the
machine and the three problems they turned up are in `docs/PERFORMANCE_REVIEW.md`.

## 2026-12-22, after API authentication

All on this container: Python 3.12.3, PostgreSQL 16, four cores, no GPU.

- `NEXUS_REQUIRE_DATABASE=1 NEXUS_REQUIRE_SEARCH_TOOLS=1 uv run pytest` — 398 passed.
- `uv run pytest --cov` — 96% branch coverage, 5384 statements, 144 missed. The new modules
  (`nexus/accounts/*`, `apps/api/dependencies.py`, `apps/api/routes/keys.py`) are at 100%.
- `uv run ruff check .` and `ruff format --check .` — clean.
- `uv run mypy` — success, no issues in 133 source files.
- `uv run bandit -q -c pyproject.toml -r apps nexus scripts` — exit 0.
- `uv run pip-audit --skip-editable` — one finding, CVE-2026-137940 against pillow 13.0.0, which has
  no fixed release. Pillow is a transitive dependency of imageio and scikit-image. Recorded as a
  known issue.
- `uv run alembic upgrade head` then `alembic check` — no new upgrade operations detected.
- `uv run nexus key create`, `key list`, `key revoke` — a token is printed once, the list never
  shows a token, and a revoked key is refused at the next request.

## 2026-12-22, after the rate limit and the storage quota

- `NEXUS_REQUIRE_DATABASE=1 NEXUS_REQUIRE_SEARCH_TOOLS=1 uv run pytest` — 417 passed.
- `uv run pytest --cov` — 96% branch coverage; `nexus/core/ratelimit.py` at 100%,
  `apps/api/middleware.py` at 98%.
- `uv run ruff check .`, `ruff format --check .`, `uv run mypy` (135 files), `bandit` — all clean.

## 2026-12-22, after audit actors and read auditing

- Full suite with the database and the search tools required: 424 passed.
- `ruff`, `mypy` (137 files) and `bandit` clean; `alembic upgrade head` then `alembic check` reports
  no new upgrade operations.

## 2026-12-22, after compound standardisation

- Full suite with the database and the search tools required: 434 passed.
- `ruff`, `mypy` (137 files) and `bandit` clean.
- `nexus demo` still produces seven reports; the compound report now carries a standardisation
  section, which reads "0 of the structures changed" for the generated set, as it should, since the
  generator writes neutral single-fragment structures.

## 2026-12-22, after the compound activity engine

- Full suite with the database and the search tools required: 448 passed.
- `uv run pytest --cov`: 96% branch coverage (5879 statements, 158 missed); the new modules are at
  95-100%.
- `ruff`, `mypy` (143 files) and `bandit` clean.
- `nexus demo` produces eight reports and prints "activity: R-squared 0.39 over 3 scaffold-split
  folds, which beats a model with no features (-0.43); shuffled labels score -0.58".

## 2026-12-22, after the applicability domain

- Full suite: 466 passed, including the literature connector work.
  `ruff`, `mypy` (144 files) and `bandit` clean.
- `nexus demo` reports "0 held-out compounds were at or above 0.4 and 36 below it", with the
  warning that every score is extrapolation.

## 2026-12-22, after activity model cards and independent sets

- Full suite: 471 passed. `ruff`, `mypy` (145 files) and `bandit` clean.
- A fitted activity pipeline round-trips through skops with the existing allow-list, which a test
  now checks, so these models can be stored and loaded like the biomarker ones.

## 2026-12-23, after imaging in physical units

- Full suite: 487 passed in 197 seconds, with PostgreSQL 16 running locally. `ruff check`,
  `ruff format --check`, `mypy` (145 files) and `bandit` clean.
- The physical measurements are checked against the geometry of the planted discs, not against
  themselves: a disc of radius 7 pixels at 0.5 micrometres a pixel measures about 38 square
  micrometres, and the count per square millimetre matches the area of the field.
- Without a scale, every physical field stays empty and the run says so, which a test asserts.

## 2026-12-23, after repeated samples in the microbiome engine

- Full suite: 496 passed in 184 seconds. `ruff`, `mypy` (145 files) and `bandit` clean.
- The permutation scheme is tested against its purpose rather than against itself: four cohorts of
  48 samples from 12 subjects with no planted effect, where the unrestricted test is wrong every
  time and the restricted one is not.

## 2026-12-23, after stacks in imaging datasets

- Full suite: 503 passed. `ruff`, `mypy` (145 files) and `bandit` clean.
- The projections are checked against the planes they were built from, not against themselves: a
  maximum projection of a bright and a dim copy equals the bright one exactly, and a mean equals
  their average.

## 2026-12-23, after Butina clustering

- Full suite: 509 passed in 212 seconds. `ruff`, `mypy` (145 files) and `bandit` clean.
- The clustering test checks the property rather than the output: every member of a cluster is a
  neighbour of its centre, taken from the run's own pair list.

## 2026-12-23, after more than two groups

- Full suite with PostgreSQL running: 600 passed. `ruff`, `mypy` (156 files) and `bandit` clean.
- `one_way` is checked against `scipy.stats.f_oneway` taxon by taxon rather than against itself.
- Power and calibration are checked on relabelled cohorts: case against two halves of the control
  arm finds all ten planted taxa, and three arbitrary labels over a null cohort find nothing.

## 2026-12-23, after DICOM support

- Full suite with PostgreSQL running: 637 passed in 177 seconds. `ruff`, `mypy` (158 files) and
  `bandit` clean.
- The DICOM tests write their own files with pydicom, so each assertion is against values this
  repository put in the file: a 0.5 mm spacing comes back as 500 micrometres, a window of 1100 plus
  or minus 1000 puts a stored 200 at 0.05, and an intercept of -1024 shifts it as it should.

## 2026-12-23, after the post-hoc follow-up

- Full suite with PostgreSQL running: 640 passed in 161 seconds. `ruff`, `mypy` (158 files) and
  `bandit` clean.
- The follow-up is checked against the planted design rather than against itself: case differs from
  both halves of the control arm, and the halves do not differ from each other.

## 2026-12-23, after the diversity follow-up

- Full suite with PostgreSQL running: 656 passed in 150 seconds. `ruff`, `mypy` (161 files) and
  `bandit` clean.

## 2026-12-23, after the pairwise separation

- Full suite with PostgreSQL running: 658 passed in 166 seconds. `ruff`, `mypy` (161 files) and
  `bandit` clean.

## 2026-12-23, after the spread comparison

- Full suite with PostgreSQL running: 661 passed in 167 seconds. `ruff`, `mypy` (161 files) and
  `bandit` clean.
- The spread test is checked twice over: on point clouds whose geometry is known, and on generated
  communities whose variability was planted by the Dirichlet concentration.

## 2026-12-23, after the structural alignment

- Full suite with PostgreSQL running: 669 passed in 156 seconds. `ruff`, `mypy` (162 files) and
  `bandit` clean.
- Measured on shapes with a known answer: a rotated copy scores 1.000 and is paired residue for
  residue; a 60-residue fragment of a 120-residue chain is found at its own offset, also at 1.000;
  eight pairs of chains going nowhere in particular stay under 0.3; a chain against its own reverse
  stays under 0.3, as an order-preserving alignment must. 400 residues against 400 takes 0.2
  seconds.

## 2026-12-23, after reading the stated secondary structure

- Full suite with PostgreSQL running: 679 passed in 166 seconds. `ruff`, `mypy` (164 files) and
  `bandit` clean.
- The parser is tested on hand-written records: author and label numbering, a turn that is not a
  helix, a range the entry withholds, and a residue two records both claim.

## 2026-12-23, after reading an image's own scale

- Full suite with PostgreSQL running: 695 passed in 166 seconds. `ruff`, `mypy` (166 files) and
  `bandit` clean.
- Each record is tested on a file written with it: micrometres and nanometres in OME-XML, a unit
  OME allows but this does not read, non-square pixels, ImageJ's `micron`, centimetres in the plain
  tags, 72 per inch, a unitless ratio, a file that states nothing, and bytes that are not a TIFF.

## 2026-12-23, after per-channel intensity

- Full suite with PostgreSQL running: 701 passed in 171 seconds. `ruff`, `mypy` (166 files) and
  `bandit` clean.
- The separation of segmentation from measurement is tested both ways: a stain over the objects
  leaves the object count untouched and changes the intensity, and a bright patch in a channel of
  its own is counted as an object by the mean and not by the channel that shows the shapes.

## 2026-12-23, after the alert catalogues

- Full suite with PostgreSQL running: 703 passed in 170 seconds. `ruff`, `mypy` (166 files) and
  `bandit` clean.

## 2026-12-23, after the compound tree

- Full suite with PostgreSQL running: 709 passed in 172 seconds. `ruff`, `mypy` (166 files) and
  `bandit` clean.

## 2026-12-23, after the paired design

- Full suite with PostgreSQL running: 714 passed in 181 seconds. `ruff`, `mypy` (166 files) and
  `bandit` clean.
- The paired statistic is checked against its definition on hand-made numbers: a change with no
  spread gets no p-value, a consistent change of 0.5 against a large between-subject spread gives
  p < 0.001 paired and p > 0.5 unpaired.

## 2026-12-23, after the reference importer

- Full suite with PostgreSQL running: 731 passed. `ruff`, `ruff format --check`, `mypy` (167 files)
  and `bandit` clean.
- The importer is tested against files written by hand in both formats, including the cases that
  should fail: an entry with no identifier, a file with no entries, a file whose entries can none of
  them be identified, and a wrong suffix. Accent decoding is checked character by character.

## 2026-12-23, after the curves

- `NEXUS_REQUIRE_DATABASE=1 uv run pytest -q`: 738 passed. `ruff`, `ruff format --check`, `mypy`
  (168 files) and `bandit` clean.
- The curves are checked against the metrics they are drawn beside rather than against stored
  output: area against AUROC, the operating point against the reported recall and specificity, and
  the sweep against the confusion matrix.

## 2026-12-23, after the heatmap block

- `NEXUS_REQUIRE_DATABASE=1 uv run pytest -q`: 745 passed. `ruff`, `ruff format --check`, `mypy`
  (168 files) and `bandit` clean.

## 2026-12-23, after the figures

- `NEXUS_REQUIRE_DATABASE=1 uv run pytest -q`: 757 passed. `ruff`, `ruff format --check`, `mypy`
  (172 files) and `bandit` clean.
- The figure tests render each specification with `vl-convert` and require a PNG of at least 5 kB,
  so "the figure draws" is measured rather than assumed.

## 2026-12-23, after the other engines' figures

- `NEXUS_REQUIRE_DATABASE=1 uv run pytest -q`: 762 passed. `ruff`, `ruff format --check`, `mypy`
  (172 files) and `bandit` clean.

## 2026-12-23, after the imaging and protein figures

- `NEXUS_REQUIRE_DATABASE=1 uv run pytest -q`: 765 passed. `ruff`, `ruff format --check`, `mypy`
  (172 files) and `bandit` clean.

## 2026-12-23, after the similarity maps

- `NEXUS_REQUIRE_DATABASE=1 uv run pytest -q`: 771 passed. `ruff`, `ruff format --check`, `mypy`
  (173 files) and `bandit` clean.

## 2026-12-23, after the sample-quality figure and the seed fix

- `NEXUS_REQUIRE_DATABASE=1 uv run pytest -q`: 773 passed in 191 s. `ruff`, `ruff format --check`,
  `mypy` (174 files) and `bandit` clean. These are local runs.

## 2026-12-23, after the figure exports

- `NEXUS_REQUIRE_DATABASE=1 uv run pytest -q`: 785 passed in 186 s. `ruff`, `ruff format --check`,
  `mypy` (177 files) and `bandit` clean. `uv run nexus demo` takes 15 s and draws 20 figures.

## 2026-12-23, after the descriptions and the palette check

- `NEXUS_REQUIRE_DATABASE=1 uv run pytest -q`: 794 passed in 186 s. `ruff`, `ruff format --check`,
  `mypy` (179 files) and `bandit` clean.
- Palette, measured by `tests/unit/test_palette.py`: the closest pair of category colours is the
  accent against the muted grey at 38 units in L*a*b* under deuteranopia (was 4.4 before this
  change), and the weakest greyscale ratio between two categories is 1.73.

## 2026-12-23, after the activity figures

- `NEXUS_REQUIRE_DATABASE=1 uv run pytest -q`: 798 passed in 187 s. `ruff`, `ruff format --check`,
  `mypy` (179 files) and `bandit` clean. `uv run nexus demo` draws 22 figures.

## 2026-12-23, after the comparison figure

- `NEXUS_REQUIRE_DATABASE=1 uv run pytest -q`: 799 passed in 186 s. `ruff`, `ruff format --check`,
  `mypy` (179 files) and `bandit` clean.

## 2026-12-23, after the run tables

- `NEXUS_REQUIRE_DATABASE=1 uv run pytest -q`: 800 passed in 195 s. `ruff`, `ruff format --check`,
  `mypy` (179 files) and `bandit` clean. Migration 0006 matches the models.

## 2026-12-23, after the term network

- `NEXUS_REQUIRE_DATABASE=1 uv run pytest -q`: 806 passed in 184 s. `ruff`, `ruff format --check`,
  `mypy` (179 files) and `bandit` clean.

## 2026-12-23, after the model figures

- `NEXUS_REQUIRE_DATABASE=1 uv run pytest -q`: 813 passed in 194 s. `ruff`, `ruff format --check`,
  `mypy` (179 files) and `bandit` clean. The one failure in that run was an integration test
  naming the figures a discovery run offers; it was re-run on its own after the expectation was
  brought up to date.

## 2026-12-23, after the composition figure

- `NEXUS_REQUIRE_DATABASE=1 uv run pytest -q`: 819 passed in 207 s. `ruff`, `ruff format --check`,
  `mypy` (179 files) and `bandit` clean.

## 2026-12-23, after microbiome covariates

- `NEXUS_REQUIRE_DATABASE=1 uv run pytest -q`: 824 passed in 197 s. `ruff`, `ruff format --check`,
  `mypy` (180 files) and `bandit` clean.

## 2026-12-23, after Entrez gene ids

- `NEXUS_REQUIRE_DATABASE=1 uv run pytest -q`: 830 passed in 182 s. `ruff`, `ruff format --check`
  and `mypy` (180 files) clean.

## 2026-12-23, after batch-effect removal

- `NEXUS_REQUIRE_DATABASE=1 uv run pytest -q`: 836 passed in 184 s. `ruff`, `ruff format --check`,
  `mypy` (181 files) and `bandit` clean.

## 2026-12-23, after the secondary-structure check

- `NEXUS_REQUIRE_DATABASE=1 uv run pytest -q`: 838 passed in 181 s. `ruff`, `ruff format --check`
  and `mypy` (181 files) clean.

## 2026-12-23, after the permutation search

- `NEXUS_REQUIRE_DATABASE=1 uv run pytest -q`: 841 passed in 199 s. `ruff`, `ruff format --check`
  and `mypy` (181 files) clean.

## 2026-12-23, after the query-count test

- `NEXUS_REQUIRE_DATABASE=1 uv run pytest -q`: 843 passed in 203 s. `ruff`, `ruff format --check`
  and `mypy` (182 files) clean.

## 2026-12-23, after profile searches

- `NEXUS_REQUIRE_DATABASE=1 uv run pytest -q`: 854 passed in 195 s. `ruff`, `ruff format --check`,
  `mypy` (184 files) and `bandit` (0 issues) clean. These were
  run locally.

## 2026-12-23, after the similarity maps

- `NEXUS_REQUIRE_DATABASE=1 uv run pytest -q`: 998 passed in 239 s. `ruff`, `ruff format --check`,
  `mypy` (204 files) and `bandit` (0 issues) clean, run locally.

## 2026-12-23, after the structure map

- `NEXUS_REQUIRE_DATABASE=1 uv run pytest -q`: 1,001 passed in 233 s. `ruff`, `ruff format
  --check` and `mypy` (204 files) clean, run locally.

## 2026-12-23, after combining the alignment's seeds

- `NEXUS_REQUIRE_DATABASE=1 uv run pytest -q`: 1,003 passed in 228 s. `ruff`, `ruff format
  --check` and `mypy` (204 files) clean, run locally.

## 2026-12-23, after adjusting the separation and diversity tests

- `NEXUS_REQUIRE_DATABASE=1 uv run pytest -q`: 1,006 passed in 241 s. `ruff`, `ruff format
  --check` and `mypy` (204 files) clean, run locally.

## 2026-12-23, after cross-technology validation

- `NEXUS_REQUIRE_DATABASE=1 uv run pytest -q`: 1,010 passed in 244 s. `ruff`, `ruff format
  --check` and `mypy` (204 files) clean, run locally.

## 2026-12-23, after matched molecular pairs

- `NEXUS_REQUIRE_DATABASE=1 uv run pytest -q`: 1,016 passed in 201 s. `ruff`, `ruff format
  --check`, `mypy` (205 files) and `bandit` (0 issues) clean, run locally.

## 2026-12-23, after SDF reading

- `NEXUS_REQUIRE_DATABASE=1 uv run pytest -q`: 1,023 passed in 212 s. `ruff`, `ruff format
  --check`, `mypy` (205 files) and `bandit` (0 issues) clean, run locally.

## 2026-12-23, after drawing the substitutions

- `NEXUS_REQUIRE_DATABASE=1 uv run pytest -q`: 1,025 passed in 224 s. `ruff`, `ruff format
  --check`, `mypy` (205 files) and `bandit` (0 issues) clean, run locally.

## 2026-12-23, after the scaffold drawings

- `NEXUS_REQUIRE_DATABASE=1 uv run pytest -q`: 1,026 passed in 204 s. `ruff`, `ruff format
  --check` and `mypy` (205 files) clean, run locally.

## 2026-12-23, after the gradient test

- `NEXUS_REQUIRE_DATABASE=1 uv run pytest -q`: 1,031 passed in 214 s. `ruff`, `ruff format
  --check`, `mypy` (205 files) and `bandit` (0 issues) clean, run locally.

## 2026-12-23, after the second-factor test

- `NEXUS_REQUIRE_DATABASE=1 uv run pytest -q`: 1,034 passed in 212 s. `ruff`, `ruff format
  --check` and `mypy` (205 files) clean, run locally.

## 2026-12-23, after the stack axis

- `NEXUS_REQUIRE_DATABASE=1 uv run pytest -q`: 1,036 passed in 216 s. `ruff`, `ruff format
  --check` and `mypy` (205 files) clean, run locally.

## 2026-12-23, after the bias-corrected taxon test

- `NEXUS_REQUIRE_DATABASE=1 uv run pytest -q`: 1,039 passed in 202 s. `ruff`, `ruff format
  --check`, `mypy` (205 files) and `bandit` (0 issues) clean, run locally.

## 2026-12-23, after MeSH headings

- `NEXUS_REQUIRE_DATABASE=1 uv run pytest -q`: 1,041 passed in 212 s. `ruff`, `ruff format
  --check` and `mypy` (205 files) clean, run locally.

## 2026-12-23, after the blank-control screen

- `NEXUS_REQUIRE_DATABASE=1 uv run pytest -q`: 1,045 passed in 213 s. `ruff`, `ruff format
  --check`, `mypy` (205 files) and `bandit` (0 issues) clean, run locally.

## 2026-12-24, after the study report and the counting-people work

- `NEXUS_REQUIRE_DATABASE=1 uv run pytest -q`: 1,359 passed in 732 s. `ruff`, `ruff format
  --check`, `mypy` (230 files) and `bandit` (0 issues) clean, run locally.
- `uv run nexus demo`: 10 reports and 39 figures in 17 s, against a database migrated to 0010.
- The survival tests are most of the runtime. Run them on their own with
  `uv run pytest tests/scientific/test_survival.py` (about 9 minutes) and the rest with
  `--deselect` on that file (about 4) when working on something else.

## 2026-12-24 — whole suite after the lineage tracker and the fourth performance pass

Run against PostgreSQL at migration 0010, in two parts because survival alone takes ten minutes.

```
NEXUS_REQUIRE_DATABASE=1 uv run pytest -q --deselect tests/scientific/test_survival.py
1283 passed, 87 deselected in 403.39s

NEXUS_REQUIRE_DATABASE=1 uv run pytest -q tests/scientific/test_survival.py
87 passed in 626.47s
```

1,370 tests, nothing skipped, nothing failing. `ruff check .`, `ruff format --check .`, `mypy nexus apps tests`
(230 files) and `bandit -r nexus apps` were green before the commit.

## 2026-12-24 — the tiled pass, end to end

A 3,000 by 3,000 uncompressed TIFF holding 40 discs 110 pixels across, read in 36 tiles of 512
with a margin of 24, less than half a disc:

```
uv run nexus measure-large-image /tmp/big.tif --tile 512 --margin 24 --full-scale 65535
40 objects found
note: 9 objects were wider than the margin and were read again in a window grown around each
of them, under the same threshold.
```

All 40 found; before decision 207 it would have measured 31 and counted the rest.
`tests/scientific/test_tiled_imaging.py` 14 passed, `tests/scientific/test_imaging.py` and
`tests/unit` 766 passed together with it.

## 2026-12-24 — reading a scanner's own tiles

The same 1,000 by 1,100 field of 20 discs written tiled and zlib-compressed, striped and
compressed, and as a pyramid with two halvings. All three measured through `page_reader` give the
same objects and areas as reading the whole image, to within the pixel the accumulated histogram
can differ by, and the pyramid is measured at full resolution. `tests/scientific/test_tiled_imaging.py`
18 passed; `tests/scientific/test_imaging.py` with `tests/unit` 752 passed.

Whole suite after it, survival deselected: 1,290 passed (one line of `tests/integration/test_cli.py`
expected the old wording of the measure-large-image header and was updated).

## 2026-12-24 — strand pairing

Six chains of five segments, from the structure generator. With two hairpins each, all 24 strands
planted as pairs are called paired; with none, not one of the 12 stated strands is, at half an
angstrom of displacement. At a full angstrom the recall falls to 12 of 24, which is the jitter
rather than the rule. `tests/scientific/test_structures.py` 35 passed; with `tests/unit` and
`tests/integration`, 889 passed.

## 2026-12-24 — a trend along the conditions

Cohorts of 24 subjects over four conditions, 60 taxa with eight planted, three seeds each. A
planted drift: 8 of 8 called by the trend, 0 of 8 beyond it, the line accounting for 94 to 98 per
cent of the difference. One condition differing instead: at most 1 of 8 called by the trend, 8 of 8
beyond it, 2 to 4 per cent. Nothing planted: under 3 per cent of 200 taxa called either way at one
per cent. `tests/scientific/test_microbiome.py` 130 passed; with `tests/unit` and
`tests/integration`, 984 passed.

## 2026-12-24 — the separation's span

120 taxa with eight planted, 128 draws. At 15 samples a group the median span over the planted taxa
falls from 1.06 to 0.52 when every pair is taken, and over the unchanged taxa from 1.18 to 0.44; at
40 a group, from 0.63 to 0.38 and from 0.74 to 0.23. The separation itself reads -0.23 against
-0.25 and -0.52 against -0.52. `tests/scientific/test_microbiome.py` 131 passed.

Whole suite behind decisions 210 to 213, survival deselected: 1,298 passed in 274 s, against the
database at migration 0010. Survival's 87 were last run at 626 s and nothing in that engine
changed since.

## 2026-12-24 — circular permutations

48 permuted pairs at 0.3 A displacement: ordered alignment 0.71 median, never under 0.5, so the
search never ran and nothing was reported; rotated 0.92. Ordered alignment pairs 1.00 of the
shorter chain for an unpermuted same-fold pair and 0.60-0.80 for a permuted one. Gain on 24
unpermuted same-fold pairs: -0.04 to -0.07, never positive. Through the engine after the change:
20 of 20 permuted pairs reported, 0 of 4 unpermuted, cut named within about three residues, 7.6 s
against 0.4 s. `tests/scientific/test_structures.py` 37 passed.

## 2026-12-24 — branch coverage, measured again

`uv run pytest --cov` with survival deselected: 1,300 passed, 89% branch coverage over 17,039
statements and 4,600 branches, 1,368 statements missed. Lowest in the engines was
`nexus/engines/activity/validation.py` at 78%, where the independent-set report had never been
rendered by a test at all; with that report and two refusals covered it reads 89%. The survival
engine's 35% and 46% are the deselection, not a gap: its own suite covers them.

## 2026-12-24 — authors by ORCID

An id written as a URL, as sixteen bare digits and as a hyphenated id all read back the same; an
identifier from another registry and a malformed id leave the author with none. On built records,
two Wangs with different ORCIDs are no longer joined on a shared second name, and one Wang spelled
two ways is. `tests/unit/test_pubmed.py` 25 passed, `tests/scientific/test_literature.py` 23.

Whole suite after the ORCID work, survival deselected: **1,321 passed in 330 s**, against the
database at migration 0010. Survival's 87 pass on their own and nothing in that engine changed.

## 2026-12-24 — every report is rendered by a test now

Three were not: the biomarker model card, the biomarker independent-set report and the protein
sequence report, alongside the compound independent-set report found earlier the same day. Each
test asserts the numbers the document describes rather than its headings, so a renamed field fails
it. The model card needs the run's own config, which names the two classes; a card rendered without
them raises, which is what a real run never does.

## 2026-12-24 — 1,422 tests, survival included

`uv run pytest -q -p no:randomly` against the database: **1,422 passed in 1,148 s (19 minutes)**,
nothing deselected, with the survival suite's 87 in it. The two new pieces of the round are the
censoring term of the subdistribution variance (four tests, decision 217) and the imaging
engine's memory, which is now measured in bytes rather than in live objects. Ruff, `ruff format
--check` over 267 files, mypy over 230 and bandit are clean.

## 2026-12-24 — 1,426 tests after the censoring model

Run in two halves on the same tree: `tests/scientific/test_survival.py` with `tests/unit` gave 787
passed in 594 s, and everything else 639 passed in 287 s, so 1,426 in all — the four new ones are
the censoring model behind the subdistribution weights (decision 218), including the engine warning
that names the covariates the censoring depends on. Ruff, format, mypy over 230 files clean.

## 2026-12-24 — 1,433 tests after the touching pairs

Run in pieces on the same tree: imaging, tiled imaging, unit and integration together gave 972
passed in 118 s, the rest of the scientific suite 462 in 240 s, and the survival suite's 95 were
green earlier in the day and unchanged since. The three new ones plant a pair of objects that touch
and part (decision 219) and check both what the tracker does with them and what the run says.

## 2026-12-24 — Crossover with a carry-over term

`uv run pytest -q`: **1,435 passed in 948 s** (whole suite, against the database). `ruff check .` and
`ruff format --check .` clean over 267 files, `mypy nexus apps tests` clean over 230, bandit no
issues. Six new microbiome tests, the last of them running the engine end to end on a generated
crossover both with and without the periods named.

## 2026-12-24 — The censoring model's own check

791 survival and unit tests in 642 s, 648 others in 310 s, **1,439 in all**, split in two so each
run fits a foreground timeout. `ruff check`, `ruff format --check` (267 files), `mypy` (230 files)
and bandit clean. Four new survival tests: the check's behaviour on censoring that holds still
against censoring that reverses, nobody censored, and the run reporting and warning about it.

## 2026-12-24 — A flat field read off the images

961 imaging, unit and integration tests in 128 s, 485 others in 834 s, **1,446 in all**.
`ruff check`, `ruff format --check` (267 files), `mypy` (230 files) and bandit clean. Seven new
imaging tests, among them the measurement that the estimate still holds one image at a time
(21 MB peak on 20 images of 512 squared, where the planes alone would be 42 MB) and the one that
pins the honest cost: with the lighting already even, dividing by the estimate makes a correct
measurement worse.

## 2026-12-24 — Objects followed through their own size

985 imaging, tiled, unit and integration tests in 134 s, 467 others in 840 s, **1,452 in all**.
`ruff check`, `ruff format --check` (267 files), `mypy` (230 files) and bandit clean. Six new
imaging tests, including the planted growth rate both ways, the null, and a track whose frames
have a gap in them.

## 2026-12-24 — The growth figure

969 unit, integration and imaging tests in 141 s, 485 others in 828 s, **1,454 in all**.
`ruff check`, `ruff format --check` (267 files), `mypy` (230 files) and bandit clean. Three new
figure tests, one of which renders the figure rather than only inspecting the specification.

## 2026-12-24 — The one-pass interval with a censoring model

974 survival, unit and integration tests in 820 s, 481 others in 271 s, **1,455 in all**.
`ruff check`, `ruff format --check` (267 files), `mypy` (230 files) and bandit clean. The test that
pinned the refusal now pins the pair being allowed, and a new one prices the same fit both ways and
checks the widths land within a quarter of each other.

## 2026-12-24 — Two periods of carry-over

1,359 tests in 382 s with the survival module left out (nothing in this change touches it; its 101
tests passed unchanged in the run before), **1,460 in all**. `ruff check`, `ruff format --check`
(267 files), `mypy` (230 files) and bandit clean. Four new microbiome tests: the planted
two-period carry-over, the precision it costs where nothing lingers, the refusals, and a run end
to end.

## 2026-12-24 — A term per pair, measured and not kept

835 microbiome and unit tests in 29 s; the change is a limitation's wording and the decision
record, so nothing else was re-run. `ruff check`, `ruff format --check` and `mypy` clean.

## 2026-12-24 — A covariate held still in the spread test

1,466 tests pass: 842 microbiome and unit in 30 s, 624 others in 1,073 s. Seven of them are new,
three measuring the test itself over twenty generated cohorts and four running the engine end to
end. `ruff check`, `ruff format --check` (267 files) and `mypy` (132 files) clean.

## 2026-12-24 — A picture for the spread

1,473 tests pass: 845 unit and microbiome in 31 s, 524 other scientific suites in 374 s, and the
3 survival figure tests in 7 s. The survival suite's other 97 tests were not re-run: nothing they
cover changed, and the figure layer is what this touched. `ruff`, `ruff format --check`, `mypy`
and `bandit` clean.

## 2026-12-24 — A CZI read for its scale

706 unit tests in 9 s, nine of them new: six on the reader itself and three on the sidecar through
`load_images`. The three imaging suites were re-run too, 123 tests in
81 s, because the manifest and the image loader both changed; the rest were not, nothing they
cover having been touched. `ruff`, `ruff format --check` and `mypy` clean.

## 2026-12-24 — A strand's partner next door

760 tests pass: the structure and protein suites with the unit suite, in 19 s. Three are new. One
existing test called `_in_register` with the old signature and was updated. The other scientific
suites were not re-run; nothing they cover changed.

## 2026-12-24 — The break bound on five more nulls

The measurement was 18,000 null cohorts over about 75 minutes, run as one background process.
What is pinned as a test is the formula read at the statistic each null's simulated tail sits at,
which is a pure function and costs nothing: 15 pairs plus the tie contrast, passing in 0.3 s. The
survival suite's other tests were not re-run; only a config description and this test changed.

## 2026-12-24 — The whole suite over the day's work

**1,482 tests pass in 995 s**, run in one go over everything today added: the covariate held still
in the spread test and its figure, the two-period carry-over, the CZI scale reader and its
sidecar role, the cross-chain strand pairing, and the break bound's five new nulls. `ruff check`,
`ruff format --check` and `mypy` clean beforehand.

## 2026-12-24 — Coverage, for the fifth audit pass

The whole suite under coverage: 1,482 tests in 1,497 s, **94% of 17,797 statements and 4,896
branches**, against 89% at the fourth pass. Nothing under `nexus/` is below 85%. `pip-audit`
reports pillow's CVE-2026-137940 and nothing else, still with no fixed release.

## 2026-12-24 — The survival engine's refusals

The fifth audit pass named `nexus/engines/survival/engine.py` as the lowest-covered module under
`nexus/` at 84%, and what was uncovered was almost all refusals: a covariate column that is not
there, a numeric covariate that is not numeric, a grouping with one level or one per sample, a
group column naming one value or eight, a group asked for that no sample has, and a changing
covariate that is not a number. Five tests, 1.5 s, cover ten of those paths and take the module
to **88%** (812 tests in 817 s). One branch is left uncovered on purpose and said so in the file:
the "a covariate that changes needs a subject column" refusal cannot be reached from a generated
dataset, because the manifest always states `subject_id` and the config falls back to it.

## 2026-12-24 — The terminal's own commands

`apps/cli.py` was the next module down at 84%. Most of what the suite never reached is the body
of a connector command — `fetch-chembl`, `fetch-geo`, `fetch-pdb`, `fetch-mgnify` — which cannot
run where the suite ran: it had no access to `rest.uniprot.org`, `files.rcsb.org` or
`www.ebi.ac.uk`. The commands that read a local file could be reached, and four tests now
do: a `measure-bleed` control table naming a channel as a word rather than a number, a
`measure-large-image` file stored compressed (which cannot be memory-mapped, so it is decoded
through the file's own tiles instead), a margin too narrow for the objects in it, and
`index-entities` against the database. 890 unit and integration tests in 167 s, **86%**.

**The last of those found a real fault**: `index-entities` built a database engine and never
closed it, alone among the five commands that open one, so the test raised a connection warning
before it could assert anything. Fixed in the same commit. What is left uncovered is the four
connector bodies, three "this cannot happen" raises inside the demo, and the branch that skips
the database search when `blastp` is missing — which is installed here, so it cannot be reached
either.

## 2026-12-24 — The worker process

`apps/worker/main.py` is 42 lines and was 80% covered, reached only incidentally by the terminal's
`worker --until-idle` test. Nothing checked the three things that decide whether the service
survives a night: that a signal stops it after the run in hand rather than during it, that an
`OperationalError` is logged and retried instead of ending the process, and that an empty queue is
waited on for the stated interval rather than spun through. `tests/integration/test_worker_process.py`
pins all three with a scripted stand-in for the Worker, in 0.5 s, and takes the module to **100%**.
894 unit and integration tests in 182 s.

The same `OperationalError` is deliberately raised rather than retried under `--until-idle`,
because nothing is going to arrive from a terminal that has already stopped; that contrast is one
of the four tests.

## 2026-12-24 — The whole suite over the channels-and-moments work

**1,499 tests passed in 1,123 s**, nothing deselected, against the development database. That is
seventeen more than the last whole run: four for the terminal's local commands, four for the
worker process, and five for a file that holds its channels and its moments in one stack.
`ruff check`, `ruff format --check` and `mypy` clean beforehand.

Run again after decision 234's two tests: **1,501 passed in 1,108 s**.

## 2026-12-24 — Decision 235

858 unit and microbiome tests in 25 s, then 795 integration and scientific tests in 1,041 s, all
passing, with the three new figure tests among them. 1,506 in all across the two runs.

## 2026-12-24 — Every option combination under the null

The microbiome engine has grown enough options that a combination could inflate its calls without
any single one doing so. Thirteen accepted combinations — the three taxon tests, a categorical
covariate, a numeric one, both, a second factor, that factor crossed with the comparison, a
gradient, exhaustive separation pairing and the drawn and corrected tests beside a covariate — were
run on five cohorts of 60 samples and 120 taxa with **nothing planted** and a batch and an age
drawn independently of the condition.

**No combination called a single taxon at q below 0.05**, and none called a difference in spread.
Twelve of the thirteen called a separation in 1 of the 5 cohorts, the same one each time, which is
that cohort separating rather than a method finding it; with both covariates in the model that
cohort's separation is explained away and the count is 0 of 5. The engine's separation test was
calibrated properly on 200 null cohorts under decision 131, at 2.0 per cent.

This is a sweep, not a suite test: it takes about seven minutes, which is too slow to run beside
the others. Worth repeating whenever a new option lands.

## 2026-12-24 — The survival engine's options under the null

The same sweep on the survival engine. The null here is a cohort whose hidden risk still moves a
feature but barely moves the clock (a hazard of 1.01 per unit), with the grouping given no effect at
all, so the right answer is nothing: no feature traces survival and no group outlives the other.
Thirteen combinations over four cohorts — the plain run, the grouped run, the assumption check off,
a categorical covariate, a numeric one, both, a stated period break, and the break search in each of
its three forms.

**No combination called a feature at q below 0.05, and none called a group difference.** The priced
break search called a change in 1 of its 4 cohorts, which is the rate decision 179 measured for it
(1 in 30 at 5 per cent is the figure from the larger run); the split-sample and bounded searches
called none.

Worth knowing for anyone writing a cohort by hand: the survival generator writes no numeric
metadata column, so a numeric covariate has to be added to `data.metadata` before the dataset is
written. The three combinations that needed one were run that way and came out clean too.

## 2026-12-24 — The biomarker engine's options against random labels

The third sweep of the day. Eight null cohorts (60 subjects, 1,000 features, nothing informative),
eleven combinations: each of the three models, tuning inside the folds, the batch shift removed, a
categorical covariate in the model, a numeric one, subgroups reported, and three stacked
combinations up to tuning and batch removal and both covariates and subgroups at once.

**Mean cross-validated AUROC by combination: 0.456 to 0.505**, worst single cohort 0.220 and best
0.730, which is the spread 60 subjects give. **No combination called a single feature at q below
0.05.** Selecting features before splitting, or estimating the batch shift on everybody, would show
here as a mean well above 0.5; stacking the options does not open that door.

One thing that looked like a fault and is not: adding a categorical covariate to the model left the
held-out AUROC **bit for bit identical** to the plain run across all eight cohorts. The fit does
change — every coefficient moves and the batch column takes one of 0.17 — but AUROC only reads the
ORDER of the held-out scores, and shifts that small never reorder fifteen samples. An identical
score here is not evidence that a setting was ignored.

## 2026-12-24 — The activity engine against a shuffled target

Eight combinations (each estimator, fingerprints alone, descriptors alone, both, regression and
classification) over six cohorts whose activity was permuted. Mean r² ran from −0.634 to −0.173 and
the classification AUROC from 0.398 to 0.495, all of which is what a dead target should give. Two
combinations were refused rather than run, both correctly: ten folds needs ten distinct scaffolds
and this set has five, and `minimum_pairs` has a floor below what I passed.

**Four of the eight reported a finding in one cohort of the six, and it was the same cohort every
time** — the permutation at seed 0, where the model scored −0.006 against a featureless −0.024.
That led to decision 236.

The flag's own calibration, measured separately on sixteen further cohorts at two, three and five
shuffles and eight at ten: it claimed a finding in **none of the 56**, and the shuffle comparison
alone was beaten in 4 of 16 at two shuffles, 1 of 16 at three and five, and 0 of 8 at ten. So the
shuffle comparison on its own is weak at the default of three repeats, and the comparison against a
featureless model is what holds the line — which is exactly why that comparison needed a margin.

## 2026-12-24 — Branch coverage over the whole suite

`pytest tests/unit tests/integration tests/scientific --cov=nexus --cov-branch`: **1,504 tests pass
in 1,727 s, 94 per cent of 14,994 statements and 4,244 branches**, 52 modules at complete coverage.
What it was run for was the validator modules, where the uncovered lines are refusals nothing tries;
those are decision 237.

## 2026-12-24 — The suite after the day's two changes

Run in four pieces so nothing timed out: 923 unit and integration, 363 scientific without survival,
imaging and structures, 139 imaging and structures, 106 survival. **1,531 passing**, which is the
1,504 of the coverage run plus the 27 refusals. `uv run nexus demo` runs end to end: 11 reports,
every engine but literature, which needs PubMed.

## 2026-12-24 — Every figure compiled and every legend checked

All **40 figures** the demo's eleven runs produce were compiled to Vega with warnings captured:
**none of them complained**, which is the check that caught decision 176's dropped alignment.

Then each colour scale's written-out domain was compared with the values actually in the figure's
data: **five figures offered a legend entry nothing in the picture used**, which is decision 238.
After the fix the same sweep reports none.

## 2026-12-24 — The API's doors

39 route and method pairs, taken from the app's own OpenAPI document: **every one answers 401 with
no key**, before the path is resolved and before the body is validated. 15 ways into a run and its
note, tried with a writer key holding no grant to that project: **every one answers 403**. Nothing
was found open; the two bounded-listing shapes that differ are pinned in the test.

## 2026-12-24 — Everything, after the day's work

927 unit and integration, 503 scientific without survival, 106 survival: **1,536 passing.**
`uv run nexus demo` runs end to end and draws **41 figures**, one more than this morning because
every discovery run now carries the design.

**Figure pass, 2026-12-24.** Every figure of every finished demo run rendered at scale 2 and read
by eye. Two faults found and fixed (decision 241): invisible leaves in `cluster_tree`, a legend
drawn at the band's opacity in `survival_curves`. Afterwards: 80 figure tests, 929 unit and
integration tests, ruff and mypy clean.

**2026-12-25, after the figure pass.** 936 unit and integration tests in 79 s; 503 scientific
without survival in 303 s; 106 survival in 722 s. `uv run nexus demo` runs end to end and draws
41 figures, every one of which compiles with no Vega-Lite complaint. Ruff and mypy (233 files)
clean. Twenty figure faults found and fixed by rendering every figure and looking at it
(decisions 241 to 251).

**2026-12-25, after the report pass.** 938 unit and integration tests in 76 s. Ruff, ruff format
(270 files) and mypy (233 files) clean. 503 scientific tests in 394 s and 106 survival in 779 s.
`uv run nexus demo` re-run and all ten reports re-read:
no bare colons left, the one-term model reads "Over the one term", the imaging table is sorted by
q and says two measures of eight differ.

**2026-12-25, after the help pass.** 942 unit and integration tests in 73 s, ruff, ruff format
(271 files) and mypy (234 files) clean. The new parser test fails on the parser as it stood
before the change (checked by stashing it), and `nexus synth-proteins --length-spread 20` writes
sequences of 124 to 157 residues where it wrote 150 for all of them.

**2026-12-25, after the API documentation pass.** 944 unit and integration tests in 81 s, ruff,
ruff format (271 files) and mypy (234 files) clean. Both new sweeps fail on the API as it stood
before the change (checked by stashing `apps/api`).

**2026-12-25, after the settings pass.** 945 unit and integration tests in 84 s and 609 scientific
tests in 947 s, all passing. Ruff, ruff format (272 files) and mypy (235 files) clean. The new
sweep over the configuration schemas is what found the 79 missing descriptions in the first place.

**2026-12-25, imaging and literature null sweeps.** Imaging: 48 option combinations x 6 null
cohorts x 8 measures = 2,304 comparisons, 20 called at q<0.05 (0.9%), worst combination 2. All 20
came from one cohort. Literature rising terms before the fix: median 17 of 20 at 60 records, 11 at
120, 7.5 at 300, 1.5 at 800. After: 0 at every size bar one cohort of 96. Planted rise of 80
points still called 8/8 at 60, 120 and 300 records; a 40-point rise 3/8 at 60 and 8/8 above it.
The new calibration test fails on the engine as it stood (checked by stashing).

**2026-12-25, structure null sweep.** 48 combinations of pairing, min_tm_score, max_rmsd,
min_coverage and circular permutation search, over 5 cohorts of 4 unrelated generated folds. At
the defaults: nothing called. At max_rmsd 6 with sequence pairing: 2 of 12 reported pairs. With
structural pairing: called in all 24 combinations. Unrelated-pair TM-score by chain length
(6 cohorts each): 48 residues 0.327 median, 84 residues 0.357, 120 residues 0.375, 168 residues
0.433; 11 to 17 per cent at or above 0.5 at every length. The new warning test fails on the engine
as it stood.

**2026-12-25, substitution consistency.** 840 substitutions over 12 cohorts with the activity
shuffled across compounds: 62 called consistent (7%), 51 with every pair moving one way, 18
called consistent while holding a pair against the mean, 7 agreeing in direction without being
called. 945 unit and integration tests and 34 activity tests pass; the new test of the two
questions fails on the engine as it stood.

**2026-12-25, after the boolean descriptions.** 946 unit and integration tests in 69 s and 613
scientific tests in 973 s, all passing. Ruff, ruff format (272 files) and mypy (235 files) clean.
The schema sweep now asks for a description on every configuration field and every boolean in any
schema the package defines.

**2026-12-25, sixth audit pass.** 1,559 tests under coverage in 25 minutes, 94% branch coverage
over 18,009 statements and 4,964 branches. 947 unit and integration tests in 84 s. Bandit clean
over 40,497 lines. All 386 succeeded runs in the development database draw their figures, 1,289 in
total, where seven raised KeyError before decision 260.

### Circular permutations with a linker (2026-12-25)

Ten seeds at each of linker 0, 3, 6 and 12, one family, one parent and one permutant, structural
pairing with the permutation search on. Found: 10 of 10 at every linker length. Signed miss of the
named cut against the generator's truth: -1 at every seed with no linker, +4 at every seed with a
linker of 3, 6 or 12. A permutant with a linker of 6 is 54 residues against its parent's 48.

### The contamination screen against blanks holding no kit (2026-12-25)

Six null cohorts of 40 samples and 120 taxa, no affected taxa, six blanks appended by hand; nine
combinations of `blank_share_ratio` (1.5, 2.0, 5.0) and `blank_prevalence_score` (0.05, 0.1, 0.5).

Blanks drawn from the cohort's own mean composition, taxa named of 120:

| ratio | score 0.05 | score 0.1 | score 0.5 |
| --- | --- | --- | --- |
| 1.5 | 9-16 | 11-17 | 18-45 |
| 2.0 | 1-9 | 4-14 | 15-44 |
| 5.0 | 0-4 | 1-11 | 15-43 |

Blanks holding 200 to 1,000 reads spread evenly: 50 named at every combination but
`blank_share_ratio=5.0` with the smaller scores, where 29 to 50 were named. 50 is the reported cap,
which is how decision 262's first fault was found; the counts behind it run to 57 and above.

### Capped lists (2026-12-25)

Six series of twenty compounds, `cliff_above=0.5`: 203 cliffs found and 25 reported, 70
substitutions summarised and 25 reported. At `cliff_above=0.2`, 436 cliffs. The report now names
the first number in both paragraphs, which is what
`test_a_capped_list_says_how_long_it_really_was` pins.
