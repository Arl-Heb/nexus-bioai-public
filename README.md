# NEXUS BioAI

A Python-first platform for reproducible biomedical AI experiments.

> **Research and education only.** NEXUS is not a clinical product. Nothing it produces is
> clinically validated, and it must not be used for diagnosis, treatment or medication decisions.

## What works today

- **Dataset registry.** Register expression matrices with a manifest. NEXUS validates them, records
  checksums and provenance, and keeps every version immutable.
- **Biomarker engine.** Quality control, differential analysis with optional covariate adjustment,
  PCA, three machine-learning models, leakage-resistant evaluation, performance by subgroup,
  feature importance and a Markdown report. Hyperparameters can be tuned inside each training fold,
  and the models can be given batch and other covariates as features to condition on.
- **Protein engine.** FASTA validation, sequence descriptors, all-against-all local alignment with
  E-values, and clustering into families.
- **Database search.** Search one registered protein dataset against another with BLAST+ or HMMER,
  recording the tool version and the reference dataset's checksum.
- **Structure comparison.** Register mmCIF structures, superpose their alpha carbon traces with the
  Kabsch algorithm, and group them into folds by RMSD.
- **Microbiome engine.** Rarefied alpha diversity, Bray-Curtis dissimilarity, principal coordinates,
  PERMANOVA, and differential abundance on centred log-ratio values. Contamination is screened two
  ways, against the study's own blank controls and against each sample's DNA concentration, and
  reported rather than removed.
- **Compound engine.** Validate a table of SMILES structures, compute RDKit descriptors, apply
  Lipinski's and Veber's rules and PAINS alerts, group compounds by Bemis-Murcko scaffold, and
  cluster them by Morgan fingerprint similarity.
- **Imaging engine.** Register images, volumes or DICOM files with optional per-image
  metadata, measure focus, contrast and saturation, segment bright objects with Otsu's threshold
  and a watershed split, measure their size, shape and intensity, and compare two groups of images. A stack of frames can also be
  followed from one frame to the next, giving each object's speed and the shape of its path.
- **Research agent.** Fetch bibliographic records from PubMed with NCBI's E-utilities, register
  them as a dataset, and report what the corpus contains: records per year, journal and author,
  the terms that rose between two halves of it, probable duplicates, co-authorship groups and a
  citation for every record.
- **Survival engine.** Ask how long until something happens, rather than which group a sample
  belongs to. Kaplan-Meier curves with censoring marks, the log-rank test between groups, a Cox
  proportional hazards model for covariates held fixed, and a screen of every feature against
  the time to the event that is the log-rank itself, computed in one pass. The assumption the
  model rests on is tested rather than assumed, by scaled Schoenfeld residuals, and drawn; when
  it fails, the follow-up can be cut into periods and each stretch given a ratio of its own.
  Where more than one kind of event can happen first, it reports the cumulative incidence of
  each rather than a survival curve that would overstate them.
- **External validation.** Apply a trained model, unchanged, to an independent cohort.
- **Model cards,** generated from the run and every external validation done since.
- **Experiment tracking.** Every run stores its configuration, data checksums, code commit and
  package versions. Runs can be repeated and compared.
- **Browser dashboard** at `/dashboard`: a read-only view of projects, datasets, runs, reports and
  model cards, with charts drawn for each engine. It signs in with the same API keys and obeys the
  same roles and per-project grants.
- **Synthetic data generator** with a known answer, used by the demonstration and the tests.

The dashboard only reads: runs are submitted through the API or the command line. The research agent counts what the records say and lists
citations; it does not summarise an article, judge a study or write a review, and it never
produces a reference that is not in the registered dataset. The compound engine describes
structures. Modelling activity is a separate engine, `compound_activity`, and it needs a dataset
with measured values. Nothing in NEXUS docks or generates molecules, or scores them against a
target. The imaging engine measures what it segments: it holds no classifier and does not detect
disease. It reads DICOM files only once they have been de-identified. Searches and comparisons run
against datasets you have registered, not against UniProt, Pfam or the PDB as a whole. Structures
are paired by a structural alignment by default, or by sequence if you ask for that.
See [the next steps](docs/NEXT_STEPS.md).

## Set up

You need [uv](https://docs.astral.sh/uv/getting-started/installation/) and Docker. uv installs
Python 3.12 if it is missing.

```bash
cp .env.example .env              # Windows PowerShell: Copy-Item .env.example .env
docker compose up -d --wait       # start PostgreSQL
uv sync                           # create .venv and install the locked dependencies
uv run alembic upgrade head       # create the database tables
```

If port 5432 is taken, set `POSTGRES_PORT` in `.env` and use the same port in `DATABASE_URL`.

To use a PostgreSQL that is already installed instead of Compose, the account in `DATABASE_URL`
needs a password and the right to create databases, because the tests create and drop one of their
own:

```bash
sudo -u postgres psql -c "CREATE ROLE nexus LOGIN CREATEDB PASSWORD 'nexus'"
sudo -u postgres createdb -O nexus nexus
```

## See it work

```bash
uv run nexus demo
```

This generates two synthetic expression cohorts, a third with a time to an event, two sets of
synthetic protein families and a set of synthetic structures, a synthetic microbiome cohort, a set
of synthetic compound series and a set of synthetic images with known objects. It trains on one
cohort, validates on the other, follows the third to the event and screens every feature against
it, analyses the sequences, searches one protein dataset against the other, compares the
structures, profiles the community and the compounds, segments the images, and writes the eight
reports to `var/demo`.

The search step needs BLAST+ and HMMER, which are optional:

```bash
sudo apt-get install ncbi-blast+ hmmer   # Debian or Ubuntu
brew install blast hmmer                 # macOS
```

Without them the demonstration skips that step and says so, and the engine refuses a run with a
message naming the missing program instead of returning nothing.

## Run the platform

Start the API and a worker in separate terminals:

```bash
uv run uvicorn --factory apps.api.main:create_app
uv run nexus worker
```

Open <http://127.0.0.1:8000/dashboard> for the browser dashboard, or
<http://127.0.0.1:8000/docs> for the interactive API documentation. The API queues analyses and
the worker executes them, so runs stay `queued` until a worker is running.

Every endpoint but `/health` and `/ready` needs an API key. Make the first one from the command
line, where no key is needed, and keep the token: it is shown once and is not recoverable.

```bash
uv run nexus key create my-laptop --role admin      # prints nxs_...
uv run nexus key list
uv run nexus key revoke KEY_ID
export NEXUS_KEY=nxs_...
```

## The dashboard

`http://127.0.0.1:8000/dashboard` shows what is in the platform: an overview of projects, data and
runs; every dataset with its source, licence terms, checksums and validation notes; every run with
its configuration, provenance and figures drawn for its engine; reports and model cards as pages;
and a side-by-side comparison of runs of the same engine. It signs in with an API key, keeps it in
a cookie scripts cannot read, and shows only what that key may reach. Set `DASHBOARD_ENABLED=0` to
leave it out of the application entirely.

Pages render on the server and charts are inline SVG built in Python, so there is no JavaScript
build step and nothing to install beyond the dependencies above. Every figure carries the same
numbers as a table beneath it, series are told apart by shape as well as colour, and the light and
dark themes each have their own checked palette.

There are three roles. A `reader` key reads projects, datasets, runs and reports; a `writer` key
also registers datasets and submits runs; an `admin` key also manages keys, at
`POST /api/v1/api-keys`. A key reaches only the projects granted to it, and creating a project
grants it to the key that created it. An admin key reaches every project.

A complete session with `curl`:

```bash
uv run nexus synth var/example --dataset-id example-cohort
auth="Authorization: Bearer $NEXUS_KEY"

curl -H "$auth" -F "manifest=<var/example/manifest.json" \
     -F "files=@var/example/expression_matrix.csv" \
     -F "files=@var/example/sample_metadata.csv" \
     http://127.0.0.1:8000/api/v1/datasets          # note the dataset_version_id

curl -H "$auth" -H "Content-Type: application/json" -d '{"name": "My project"}' \
     http://127.0.0.1:8000/api/v1/projects          # note the id

curl -H "$auth" -H "Content-Type: application/json" -d '{
       "project_id": "PROJECT_ID",
       "dataset_version_id": "DATASET_VERSION_ID",
       "kind": "biomarker_discovery",
       "config": {"label_column": "condition", "positive_class": "case", "negative_class": "control"}
     }' http://127.0.0.1:8000/api/v1/runs           # note the id

curl -H "$auth" http://127.0.0.1:8000/api/v1/runs/RUN_ID
curl -H "$auth" http://127.0.0.1:8000/api/v1/runs/RUN_ID/report
curl -H "$auth" http://127.0.0.1:8000/api/v1/models/MODEL_ID/card
```

To adjust the statistics for batch and report performance per batch, add
`"categorical_covariates": ["batch"], "subgroup_columns": ["batch"]` to the configuration.

`GET /api/v1/engines` lists every configuration option with its default. Compound runs standardise
each structure first, reducing it to its largest fragment, neutralising formal charges and choosing
the canonical tautomer, and report what that changed; pass `"standardise": false` to profile the
structures exactly as supplied.

`compound_activity` models a column of measured activity from the structures. It splits the folds by
Bemis-Murcko scaffold, so each score describes transfer to a series the model has not seen, and it
reports two comparisons beside the score: a model with no features, and the same evaluation with the
labels shuffled. A run claims to have found something only when it beats both. It also measures how far each held-out
compound was from the compounds its fold was trained on, so a score over chemistry the model never
saw is reported as the extrapolation it is. `compound_activity_validation` then scores a stored model
on an independent set without refitting it, and `GET /api/v1/models/{id}/card` describes the model,
its limits and every independent set it has faced.

`GET /api/v1/runs/{id}/figures` returns the run's figures as
[Vega-Lite](https://vega.github.io/vega-lite/) specifications: a ROC curve with the threshold in use
marked, precision against recall, a calibration curve, a volcano over every tested feature, the
samples projected onto their first two components coloured by class and by batch, and a heatmap of
the selected features. Each specification carries its own data, so a page needs nothing but the
Vega-Lite runtime to draw one, and each states its method, its axes' units and the sample count. A
figure is offered only where the result holds the numbers for it.

`GET /api/v1/runs/{id}/tables/{name}.csv` downloads a full table the run wrote. A result is one
JSON document, loaded whole whenever anyone looks at a run, so a biomarker run keeps its 2,000
most significant features in the result and writes every tested feature, 34,183 of them on a
whole-genome array, to its `differential` table instead. `GET /api/v1/runs/{id}` lists the tables
a run has.

`GET /api/v1/runs/{id}/figures/{key}.{form}` serves one figure in the form a reader wants:
`vl.json` is the specification, `csv` is the rows it draws, and `svg` and `png` are the picture.
Each run's Markdown report ends with a Figures section naming every figure and these addresses, so
a report read months later says what the run drew. Drawing the two pictures needs the optional
`figures` extra (`uv sync --extra figures`, or `pip install nexus-bioai[figures]`), which installs
`vl-convert`; it carries Vega-Lite and its fonts as a compiled library, so nothing is fetched and
no browser runs. Without it the specification and the rows are still served, and the two picture
addresses answer 503 saying what to install. `nexus demo` writes every figure as an SVG beside its
report when the extra is installed.

`GET /api/v1/runs/{id}/export` packs the whole run into one zip: `results.json` with the result and
its provenance, `report.md`, every figure as a specification, as the rows behind it and as SVG and
PNG where the `figures` extra is installed, and every full table the run wrote. Nothing in the
archive points back at the server, so it still opens years later with no application running, and
every entry carries a fixed timestamp so that the same run packs the same bytes, pictures
included, and two copies can be compared with a checksum. `?pictures=false` leaves the drawn pictures out.
`GET /api/v1/reports/study?run_id=…&run_id=…` writes several runs up as one study: what was
run, what the runs named in common, each run's own report inside it, and every limit any of
them stated. Nothing is recalculated. `archive=false` answers with the Markdown alone;
otherwise it is a zip with the study, each run's results and report, and every figure, led by a
grid of which run named what. `nexus study RUN_ID... study.md` writes the same document from
the command line, and a `.zip` output writes the archive.

`GET /api/v1/runs/{id}/entities` says what a run named — genes, taxa, compounds, scaffolds,
proteins, terms — and which other runs named the same things, with the role each had in each
run. Identifiers are matched as the data carries them and never by similarity of name, so a
probe set and a gene symbol for one gene do not link; `matched_on` says so on every entry. The
index is written when a run succeeds; `nexus index-entities` fills it for runs that finished
earlier.

`/api/v1/notes` holds the notes a researcher keeps beside their work: `POST` one with a
`project_id`, optionally a `run_id` inside that project, the `body`, and a `pinned_figure` to
tie it to one of that run's figures. `GET /api/v1/notes?project_id=` lists a project's whole
notebook, its runs' notes included, and `?run_id=` narrows it to one run.
`?project_notes_only=true` leaves the runs' notes out. A pinned figure is stored as its key and
redrawn from the run, so it cannot drift from the result it illustrates.

`GET /api/v1/runs/activity` answers with the runs whose state has moved and a `watermark` to ask
from next: a page watching work calls it with `?since=<watermark>` instead of re-reading every
run. A run moves when it is queued, picked up, reaches a new stage, or ends. The watermark is
held a couple of seconds behind the clock, so a change still being written is not stepped over;
the price is that a run can appear twice, so match on its identifier. `more` is true when the
page filled up, which means ask again at once rather than waiting.

`GET /api/v1/runs/compare/export?run_id=...&run_id=...` does the same for a comparison: the
comparison itself, the figure of the runs side by side, and each compared run's results and
report under `runs/<id>/`.

The API refuses a caller that sends more than `RATE_LIMIT_PER_MINUTE` requests a minute (240 by
default, with a burst of `RATE_LIMIT_BURST`), answering 429 with `Retry-After`. The count is kept in
each API process, so running several uvicorn workers allows that many times the rate between them;
set the limit at a reverse proxy if an exact global rate matters, or set `RATE_LIMIT_PER_MINUTE=0`
to turn the check off. `STORAGE_QUOTA_BYTES` (20 GiB by default, 0 to turn it off) caps the bytes
registered datasets may occupy, counting content shared between versions once;
`GET /api/v1/system/storage` reports what is used.

Every recorded change names the API key behind it. Set `AUDIT_READS=1` to record reads of datasets,
results, reports and model cards as well; it is off by default, since one row per read is only worth
keeping on an install that several people share.

## Commands

| Command | Purpose |
|---|---|
| `uv run nexus demo` | Run the whole workflow on synthetic data |
| `uv run nexus worker` | Execute queued runs; `--until-idle` exits when the queue is empty |
| `uv run nexus synth DIR` | Write a synthetic expression dataset, its manifest and the known truth |
| `uv run nexus synth-proteins DIR` | The same for protein families |
| `uv run nexus synth-structures DIR` | The same for structure families, as mmCIF files |
| `uv run nexus synth-microbiome DIR` | The same for a taxon table with known affected taxa |
| `uv run nexus synth-compounds DIR` | The same for compound series with a known shared core |
| `uv run nexus synth-images DIR` | The same for images with a known number of planted objects |
| `uv run nexus fetch-pubmed "QUERY" DIR` | Fetch literature records from PubMed, ready to register |
| `uv run nexus import-references FILE DIR` | Read a BibTeX or RIS export as a literature dataset, ready to register |
| `uv run nexus fetch-chembl TARGET DIR` | Fetch measured compound activities from ChEMBL, ready to register |
| `uv run nexus fetch-pdb ENTRY... DIR` | Download structure entries from the PDB archive, ready to register |
| `uv run nexus fetch-geo GSE... DIR --value-scale log2 [--gene-symbols]` | Download an expression study from GEO, ready to register; with `--gene-symbols` also its platform's probe-to-gene annotation, which lets two platforms be compared |
| `uv run nexus fetch-mgnify MGYS... DIR` | Download a study's taxon table from MGnify, summed to genus and ready to register |
| `uv run nexus doctor` | Show the CPU, memory and GPU that NEXUS detects |
| `uv run nexus check-storage [--quick]` | Check every stored report, table, model and dataset file is still there and still itself, and read every stored result back through its engine's schema; `--quick` only checks each object is present |

## Use your own data

Expression, protein, structure, microbiome, compound, imaging and literature datasets are accepted.
A literature dataset is a table with the `record_table` role holding `record_id`, `title`, `source`
and `year`, and optionally a journal, authors, `author_full_names`, a DOI, an abstract, keywords and a URL; `nexus
fetch-pubmed` writes one, and so does `nexus import-references`, which reads a BibTeX or RIS export
from a reference manager. An imported entry is kept only when it carries a DOI or a PubMed
identifier, since a citation key cannot be looked up by anyone else; what is left out is printed with
the reason. Nothing is fetched or corrected, so an imported corpus is exactly the file you gave it,
and the selection is yours rather than a search anybody can repeat. Fetching needs outbound access to `eutils.ncbi.nlm.nih.gov`, and the records it
writes carry NCBI's terms: the metadata is public, but abstracts stay the publishers' copyrighted
text, so a fetched corpus should not be redistributed. An imaging
dataset is one PNG or TIFF per sample with the `image` role, and optionally one metadata table whose
`metadata_columns.sample_id` column holds the image file names; colour channels are averaged and a
stack is read only when the manifest's `imaging.projection` says how to flatten it (`maximum`,
`mean` or a named `plane`); the default refuses one rather than measuring its first plane silently.
`imaging.planes_are` says whether those planes are depths or moments: with `time` only a named
frame may be taken, because a maximum over moments measures no moment and a mean of a moving
object is a smear. Leaving it unstated flattens the stack as before and warns that it did.
DICOM files (`.dcm`) are read too, and only when they have already been de-identified: a file that
still carries a patient name, identifier, institution, accession number or burned-in annotation is
refused, and NEXUS never de-identifies anything itself. A DICOM file's own `PixelSpacing` gives the
physical scale. A scanner writes one file per slice, so `imaging.dicom_series` reads the files
of one series as a single volume rather than as separate images: the slices are grouped by their
series identifier and ordered by where they say they sit, not by file name, which puts slice 10
before slice 9. The spacing between them is measured from those positions and reported, and an
uneven stack says so; where the files give no position the scanner's instance numbers are used,
where they give neither the file names are, and the run states which of the three it had to fall
back on. NIfTI volumes (`.nii`, `.nii.gz`) are read as stacks and flattened by the same
projection; their voxel size gives the scale, but only where the header states its spatial unit,
and a file with a fourth dimension holds a series of volumes, so `imaging.time_index` names
which moment to measure: the run then states how many moments the file held, how far apart they
were, and which one it measured, and the others are not averaged in, because a mean over moments
measures no moment. Naming none refuses the file rather than flattening depths and moments at
once. A `pixel_size_um` column states how wide one
pixel is in micrometres, which is what turns areas and lengths into physical units; the run's
`pixel_size_um` setting supplies one for images whose metadata states none. A compound dataset is
one file with the `compound_table` role: either a CSV or TSV with a `compound_id` column and a
`smiles` column, or an SDF, whose records are named by a `compound_id` tag or by their title line
and whose structures are read from the connection table. Any of those may be gzipped. Any other
column, or tag, is carried along as a property, which is where a measured activity would go. An
SDF's coordinates are not kept, and the run says so. A microbiome dataset is a taxon
table of read counts plus sample metadata, the same two-file shape as expression data with the
`taxon_table` role; `subject_column` names the column that says which subject a sample came from,
so that repeated samples count once. A protein dataset is one FASTA file and a
manifest, and a search needs two of them: the sequences under study and a reference, submitted as
`reference_dataset_version_id`. A structure dataset is one mmCIF file per structure, all with the
`structure_model` role; only the first model and the alpha carbons are read. The
notes below are about expression data, which is two CSV or TSV files, an expression matrix and sample
metadata, plus a manifest. Copy the `manifest.json` that `nexus synth` writes as a starting
point. Three fields matter most:

- `measurement.orientation` and `measurement.value_scale` say how to read the matrix. NEXUS does not
  guess them.
- `metadata_columns.subject_id` must be set when a subject has several samples. Otherwise those
  samples could land on both sides of a split.
- `access` records the licence. Controlled-access data is refused: API keys say who may reach a
  project, which is not the same as the agreement a controlled dataset requires.

Do not use identifiable patient data.

## Configuration

Settings come from environment variables or `.env`; `.env.example` documents each one. Invalid values
stop the program with an explanation.

## Test

```bash
uv run pytest                     # everything; database tests are skipped if PostgreSQL is down
uv run pytest -m scientific       # only the statistical checks
```

Database tests create a temporary database and drop it afterwards. They never touch your data.
The latest results are in [docs/TEST_RESULTS.md](docs/TEST_RESULTS.md).

## Code layout

```text
apps/api            HTTP routes, request limits, error format
apps/worker         the worker process
apps/cli.py         the nexus command
nexus/connectors    fetching records from outside repositories
nexus/core          settings, logging, database, storage, audit log, hardware detection
nexus/datasets      manifest, validation, registry, synthetic data
nexus/chem.py       the RDKit functions NEXUS uses, wrapped and typed
nexus/engines       the engine contract, shared report helpers, and the engines themselves
nexus/experiments   runs, job queue, model registry, provenance
infrastructure      database migrations
scripts             the benchmark used for docs/PERFORMANCE_REVIEW.md
docs                decisions, known issues, security and performance reviews, and the
                    specification in docs/spec
```

See [CONTRIBUTING.md](CONTRIBUTING.md) before changing code.

## Copyright

© 2026 Arl-Heb. All rights reserved. The code is here to read; no licence is granted to reuse it.
The Vega libraries in `apps/dashboard/static/vendor` keep their own licences.
