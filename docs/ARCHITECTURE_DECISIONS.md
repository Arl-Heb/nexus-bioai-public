# Architecture decisions

Each entry gives the decision, the reason, and what would justify revisiting it.

## 1. PostgreSQL is the job queue

Workers claim runs with `SELECT … FOR UPDATE SKIP LOCKED` and hold an advisory lock while they work.
If a worker dies, PostgreSQL releases the lock and the run is marked as failed with `worker_lost`.

This gives a reliable queue without another service. Revisit when runs need schedules, dependencies
between steps or automatic retries; Prefect would then earn its place.

## 2. Runs and models are tracked in NEXUS's own tables, not MLflow

A run must reference immutable dataset versions and be written in the same transaction as its audit
event, which MLflow cannot do. Revisit in Phase 3 if its comparison interface is wanted; exporting
finished runs to MLflow would then be a small addition.

## 3. Storage is content-addressed

Files are stored under their SHA-256. They cannot be overwritten with different content, client file
names never reach the disk, and every read re-checks the hash. The class can be replaced by an S3
version with the same methods.

## 4. Dataset versions, dataset files and audit events are immutable in the database

Triggers reject updates and deletes, so a bug in the application cannot rewrite history. Deleting a
dataset, for example on request of its owner, therefore needs a deliberate migration.

## 5. Models are stored with skops, not pickle

Loading a pickle can execute arbitrary code. skops refuses any type outside a short allow-list.

## 6. Engines are pure computation behind a small contract

The specification sketches five methods per engine (`validate_input`, `preprocess`, `analyse`,
`evaluate`, `export_result`). The platform never calls those steps separately, so the contract is
`run` and `render_report`, and the steps are internal functions.

## 7. Endpoints are synchronous

The database driver is used synchronously, so endpoints are plain functions that FastAPI runs in
threads. This avoids blocking the event loop by accident.

## 8. Evaluation design of the biomarker engine

- Subjects, not samples, are split, and every split is checked for shared samples, subjects and
  identical profiles.
- Imputation, filtering, selection and scaling are refitted inside each fold.
- The primary model is chosen by cross-validation on the training samples. The held-out samples are
  scored once per model and never influence the choice.
- Hyperparameters come from the configuration. Tuning would need nested cross-validation.
- Differential analysis uses Welch's t-test on log2 values with subject averages, or a linear model
  per feature when covariates are configured. Both are simple and tested. They are not a replacement
  for DESeq2, edgeR or limma, which model counts directly and share information across features.
- Covariate adjustment applies to the statistics only. The models are not adjusted, so they can
  learn batch effects; that is what the reported batch association and subgroup metrics are for.
- Subgroup AUROC is withheld when a class has fewer than five samples in the group.
- Confidence intervals resample subjects. No interval is reported for a perfect score, because the
  bootstrap would wrongly suggest certainty.

## 9. SHAP is not included

It would add a compiler toolchain (numba and LLVM). Coefficients, impurity importance, permutation
importance and selection frequency already describe these models.

## 10. PyTorch is not a dependency yet

No current workflow uses a GPU. `nexus doctor` detects the hardware, and PyTorch when it is
installed. Add it as an optional dependency together with the first engine that needs it.

## 11. Local language models

Not built. The specification's design still holds: an optional provider behind an interface, off by
default, that never performs calculations. It has no use until there is literature to retrieve.

## 12. Protein similarity is computed in process, not with BLAST

Biopython's aligner gives exact Smith-Waterman scores, with no external tool to install, no database
to version, and results that are the same everywhere. BLAST's heuristics only pay off against large
databases. The cost is quadratic, so a run refuses comparisons above `max_alignment_cells`
(5e9 by default, a few minutes on one core; 100 sequences of 300 residues take about four seconds).

Significance uses the published Karlin-Altschul parameters for BLOSUM62 with gap costs 11 and 1, with
the search space multiplied by the number of pairs. There is no correction for biased composition,
which BLAST applies by default, so repetitive sequences can produce optimistic E-values.

Searching a real database such as UniProt or Pfam is decision 14.

## 13. Model cards are generated on request, not stored

A card is built from the run, the model and every external validation done since, so it improves as
more validations are run and never goes stale.

## 14. A database search takes a registered dataset, not a path on disk

`protein_database_search` names a reference by its dataset version id, exactly as external validation
names a model. The reference therefore goes through the same registration as any other data: its
content is checksummed, immutable and versioned, and the run records the checksum, so a report says
precisely what was searched. A path on disk would have given none of that, and would have let a run
read any file the worker can reach.

Consequence: a real database such as UniProt has to be registered before it can be searched, which
means downloading it under its own licence. That connector is not written yet.

## 15. BLAST+ and HMMER are optional external programs, not Python reimplementations

Both are the reference implementations, and reimplementing their heuristics in Python would be slower
and less trustworthy. They are not Python packages, so they cannot be dependencies: NEXUS looks for
them on the PATH and fails with `tool_unavailable` (HTTP 503) naming the missing program when they
are absent. Nothing silently returns an empty result.

They are run with `subprocess` without a shell, with a fixed argument list, in a temporary directory.
No identifier, description or value from a dataset ever becomes an argument: query and reference
sequences are written to files NEXUS creates, and both tools read only those. A test asserts this by
searching with a sequence named `; rm -rf /` and checking the argument lists.

`blastp` reports sequence identity; `phmmer` is more sensitive to distant relatives but reports none,
so `identity` is null for it rather than invented.

## 16. A structure dataset is one mmCIF file per structure

Files in a dataset were keyed by role, which works when each role appears once. A structure dataset
holds many files of one role, so files are now keyed by their manifest name instead. Loaders already
look the name up in the manifest, so nothing was lost.

A chain is named after its file, not after the `_entry.id` inside it: file names are unique within a
dataset and an entry id is neither always present nor always unique.

## 17. Only the first model and only the alpha carbons are read

An NMR entry holds twenty or more models of the same molecule, and a crystal structure holds side
chains, waters, ligands and often several copies of a chain. Comparing folds needs none of that, and
reading all of it would make a dataset of a few hundred structures too large to hold in memory. The
first model is used and a warning says so. Side chains are ignored, which is recorded as a limitation
in every report.

## 18. Residues are paired by sequence alignment, not by structural alignment

The superposition itself is exact: the Kabsch algorithm gives the rotation with the lowest possible
RMSD for a given pairing, and reflections are excluded so that a mirror image is not reported as the
same shape. Choosing which residues to pair is the hard part, and a proper structural alignment
(TM-align, DALI) is a research program of its own. Pairing by global sequence alignment is honest and
useful for comparing relatives, homologous models and different models of the same protein, and it
fails in a known way: two chains that fold alike with unrelated sequences will not be matched. Every
report says so, and the alternative is recorded in `NEXT_STEPS.md`.

## 19. Tuning happens inside every training fold, or not at all

Choosing hyperparameters on the same data that reports the score inflates it, sometimes by a lot on
a few hundred samples. So `tune` runs its own cross-validation inside each outer fold and again for
the final refit, and the outer score never sees the choice it is measuring. The cost is real: a run
with tuning fits the grid once per inner fold per outer fold per model, so it is off by default and
the grids are small on purpose.

The chosen values of every fold are reported. When the folds disagree, the report says so, because
that is the honest signal that the data cannot support the choice.

## 20. Covariates reach the models as features that bypass selection

Batch adjustment used to exist only in the statistics, so the models could still learn a batch
effect as if it were signal. With `model_covariates` the covariate columns are added to the model's
input, one-hot encoded for categorical ones and scaled for numeric ones, and the univariate selector
only ever sees the expression columns, so it cannot drop them.

They are named `covariate:<column>` so that no expression feature can collide with them, and they
are left out of the biomarker candidate list: the model is given them on purpose, so their
importance is not a finding about biology.

A model trained this way records the covariates it expects. External validation rebuilds the same
columns from the other cohort's metadata and refuses the run if they are missing. A batch level
that the training cohort never saw becomes all zeros rather than an error, which is recorded in
`KNOWN_ISSUES.md`.

## 21. A microbiome table is read as a count matrix, with its own file role

A taxon table and an expression matrix have the same shape: samples by features, counts, with a
metadata table beside them. The validation is therefore the same code, reached through a role map
rather than a copy, so a microbiome dataset gets the same checks for orientation, alignment, missing
values and negative or fractional counts. The role is `taxon_table`, not `expression_matrix`,
because the manifest should say what the file is, and a microbiome manifest must declare counts.

## 22. Diversity is measured on rarefied counts, abundance on log-ratios

These are two different problems and they get two different answers.

Alpha diversity depends on how deeply a sample was read: a sample with twice the reads shows more
taxa for that reason alone. Every sample is therefore subsampled to a common depth before diversity
is measured. Rarefaction is criticised for discarding data, and the criticism is right, but no
correction makes diversity at unequal depths comparable. The depth and the number of discarded reads
are reported.

Differential abundance does not have that problem and does have another: counts are compositional,
so one taxon rising makes every other appear to fall. The centred log-ratio removes the shift by
dividing each value by the sample's geometric mean. Zeros are replaced with half a read, which is a
choice and is recorded as a limitation.

## 23. PERMANOVA is implemented directly, with the observed statistic counted

The permutation p-value counts the observed statistic among the permutations, so it can never be
zero. Reporting `p = 0` from a thousand permutations would claim more than the test can know. The
pseudo-F statistic and R squared are checked against their definitions in a test, computed a second
way from the distance matrix.

## 24. RDKit is reached through one wrapped module

RDKit builds many of its descriptor functions at import time, so the type stubs it ships do not list
them and a strict type checker rejects calls that work. Rather than scatter exemptions through the
codebase, every RDKit call lives in `nexus/chem.py`, which is exempt in one line and exports plain
typed functions. That module is also the list of chemistry NEXUS depends on, so replacing RDKit
would mean rewriting one file.

## 25. Compounds are described, not scored

The compound engine computes descriptors, applies published rules and compares structures. It does
not predict activity, affinity or toxicity, and there is no model in it. A predicted activity without
measured data to fit it would be a number with no meaning, and the brief for this work forbids
presenting such a thing as a result. When a dataset carries measured activities, a model can be
trained with the existing biomarker machinery, which already holds the leakage-resistant evaluation.

Lipinski's and Veber's rules are reported as counts of violations rather than as a pass or fail,
because both are tendencies among oral drugs and many approved drugs break them. PAINS alerts are
reported with the name of the matching filter, since the alert is about assay interference and not
about toxicity.

## 26. Similarity is Morgan fingerprints and Tanimoto, compared in bulk

Morgan fingerprints at radius 2 over 2048 bits are the usual default for this comparison, and
RDKit's bulk similarity call compares one fingerprint against many at C++ speed; it computes the same
coefficient as the pairwise call. The engine refuses a set whose pair count exceeds `max_pairs`
rather than running for hours. Clusters reuse the single-linkage helper that the protein and
structure engines use, so all three group things the same way, with the same caveat about chaining.

## 27. An image dataset is a gallery: one file per sample, plus optional metadata

Expression data is one matrix for the whole cohort; images are one file per sample. The manifest
already allowed a repeated role, for structures, so imaging adds a third pattern: many files of one
role plus at most one metadata table, whose `sample_id` column holds the image file names. Matching
by file name rather than by a separate identifier means nothing has to be kept in step, and the
dataset registry already guarantees that names are unique within a version.

## 28. Images are read as one greyscale plane between 0 and 1

Colour channels are averaged and integer values are divided by the maximum of their type, so a
16-bit microscopy image and an 8-bit screenshot are measured on the same scale. A z-stack or a time
series is refused rather than flattened, because which plane a measurement came from has to be a
recorded choice. That means a stack has to be split before registration, which is a real limitation
and is written down as one.

## 29. Segmentation is classical, so that it can be checked

Otsu's threshold, a size filter and a watershed split of touching objects are all deterministic and
all have a known answer on an image whose objects were planted. The tests measure exactly that: the
object count must be exact, the segmentation must overlap the true mask by more than 0.95 Dice, and
the measured areas must sit within 15% of the planted ones, above them, because blurring spreads
each object slightly.

A segmentation model would be the obvious next step, and it is deliberately not here. There is no
annotated data in this project to train or evaluate one on, and a model whose output cannot be
checked against a known answer would produce exactly the kind of result the brief for this work
forbids.

## 30. A literature search is a dataset, not a special case

The connector fetches records and writes a table; the table is registered like any other dataset,
with a manifest, checksums and an immutable version; the engine analyses a registered table. So a
literature run is reproducible in exactly the way every other run is: the corpus a report was
written from is pinned by checksum, and the query that produced it is in the manifest. It also means
a corpus someone else exported can be registered and analysed without the connector.

## 31. The research agent counts; it does not read

A language model summarising abstracts would be the obvious thing to build here, and it is
deliberately absent. A summary cannot be checked against the records without reading them, and the
brief for this work forbids fabricated citations and results presented as science. What the engine
reports instead is countable and traceable: records per year, journal and author, how often a term
appears, which terms rose between two halves of the corpus, which records look like duplicates, and
a citation for every record built only from that record's own fields.

Every identifier in a report came from a row of the registered table. A test asserts exactly that.

## 32. The connector sends no personal detail and fails loudly

NCBI asks automated clients to identify a tool and, optionally, an email address. NEXUS sends the
tool name and nothing else: no email, no user name, no project name. An API key is sent only when
the caller passes one.

When the service cannot be reached, the connector raises `tool_unavailable`, the same error the
BLAST+ search uses, which the API reports as HTTP 503. It never returns an empty corpus on failure,
because an empty result and a blocked network must not look the same to the person reading a report.

## 33. API keys are hashed with SHA-256, not a password hash

A key is `nxs_` plus 32 random bytes. A slow hash such as argon2 exists to make guessing a secret a
person chose expensive; there is nothing to slow down for 256 bits of randomness, and a slow hash on
every request would be a cost paid on each call for no gain. The token is returned once and only the
hash is stored, so the database never holds anything that can be replayed.

## 34. Three ordered roles, and project grants per key

Roles are `reader`, `writer`, `admin`, checked by position in that list, so an admin passes a
writer's check. Authority over data is separate: a key reaches only the projects granted to it, and
creating a project grants it to the creating key so that a writer is not locked out of its own work.
An admin reaches every project, which keeps key management workable at the cost of an administrator
who can also read the data.

## 35. Project scoping is in the query, not the response

`list_projects` and `list_runs` take the granted project ids and filter in SQL. Filtering the
response would leak totals and page counts for projects a key cannot see. Fetching another project's
run answers 403 rather than 404, which admits that the id exists; that is the accepted trade, since
a caller can act on 403 and cannot act on a 404 that may mean either thing.

## 36. The probes stay open

`/health` and `/ready` answer without a key, because a container probe and a load balancer have none
to send. They report liveness and the schema revision, and no project data.

## 37. The rate limit is a token bucket in each process's memory

A shared counter in PostgreSQL or Redis would give an exact global rate and would turn every request
into a write to something else, including the requests that are about to be refused. The purpose
here is to stop a loop or a careless script from flooding the API, and a per-process bucket does
that. The cost is that N worker processes allow N times the rate, which is written down in the
module, the README and the security review rather than left to be discovered.

## 38. The storage quota counts de-duplicated bytes and is checked before promotion

Storage is addressed by checksum, so registering content that is already stored adds nothing to the
disk; counting it again would refuse work that costs nothing. The check happens after staging, where
the real sizes and checksums are known, and before any file is promoted, so a refused dataset leaves
no files behind. A full store answers 507 rather than 413: the request is not too large, the store
is too full, and the two call for different actions.

## 39. The acting key travels in a context variable

The services that record audit events also run from the command line and the worker, where there is
no API key. Threading an optional actor through every service signature would put the same `None` in
each of them and would be forgotten in the next one added. A context variable set per request keeps
the API's knowledge in the API. The dependency that sets it is an asynchronous generator on purpose:
a synchronous dependency runs in a worker thread with a copy of the request context, so the value
would not reach the endpoint.

## 40. Read auditing is off by default

Recording a row for every read makes the audit table grow with traffic and, for one researcher on
one machine, answers a question nobody asked. `AUDIT_READS` turns it on for an install that several
people share, where who read what is the point of the log.

## 41. Compounds are standardised before they are compared

A supplier's file mixes salt forms, drawn charges and tautomers of the same compound. Descriptors,
fingerprints and scaffolds all treat those as different molecules, which silently splits a series and
inflates the count of distinct structures. Before profiling, each structure is reduced to its largest
fragment, neutralised and moved to its canonical tautomer, and the run reports how many structures
that changed and which identifiers turned out to be the same compound. `standardise=false` profiles
the structures exactly as supplied, for a set that was standardised elsewhere.

Tautomer canonicalisation enumerates tautomers, which grows with the number of movable hydrogens, so
it is skipped above 100 heavy atoms and the report says so rather than running for minutes. The
InChIKey's first block is used for grouping, because it ignores stereochemistry, isotopes and
protonation, which is exactly the comparison wanted here; the full key is kept as well.

## 42. Activity models are split by scaffold, with a baseline and a shuffled-label null

A random split puts analogues of one series on both sides, and the model then scores well by
recognising the series. Folds are grouped by Bemis-Murcko scaffold, so every score describes transfer
to a series the model has not seen. Those numbers are lower than a random split would give, and the
random split is the misleading one.

Two comparisons are reported beside the score because a number on its own cannot be read. A model
with no features, predicting the training mean fold by fold, which on an unseen series is often worse
than useless; and the whole evaluation repeated with the labels shuffled, which says what the
procedure scores when there is nothing to learn. A run claims to have found something only when it
beats both: a negative R-squared can still beat a worse shuffled one, which is not evidence.

## 43. Permutation importance, not the forest's own importance

A forest's impurity importance is computed on the training data and favours features with many
distinct values, of which a 2048-bit fingerprint has none and the descriptors have several.
Permutation importance measures what shuffling a feature costs the fitted model, which is the
question worth answering, and is the same measure whatever the estimator.

## 44. An activity model reports how far it was asked to reach

A fingerprint model answers for any structure, including one unlike anything it was fitted on, and
the answer looks the same either way. Each held-out compound is measured by Tanimoto similarity to
the nearest compound its fold was trained on, and the run reports the median and the lowest, how many
fell inside `inside_domain_above`, and the metric inside and outside separately when either part has
at least five compounds and, for classification, both classes.

The measure is crude: a fingerprint neighbour is not a guarantee of transfer, and a distant compound
is not certainly wrong. It separates interpolation from extrapolation, which an unqualified
prediction does not, and that is the point. Splitting by scaffold makes a distant test set the normal
case rather than the exception, so when nothing is inside the domain the run says plainly that every
score is extrapolation instead of leaving the reader to infer it.

## 45. An activity model carries its training structures, up to a point

Validating a model on another set needs to know how far that set is from the chemistry the model was
fitted on, which needs the training structures. A model fitted on at most 2,000 compounds stores
their standard SMILES in its context; above that it stores the count and nothing else, and the
registered dataset version named in the run's provenance is the record of them. The alternative,
storing every structure whatever the size, would put megabytes of chemistry in a column that is read
on every model lookup.

## 46. Validation refits nothing and rebuilds the features the same way

The stored estimator is applied as it was fitted. The features are rebuilt from the standard form of
each structure, in the training order, and the run is refused if the resulting column names differ
from the ones in the model's context, because a model applied to columns that are not its own
produces numbers rather than predictions. It also reports how many scaffolds the two sets share: an
independent set that shares frameworks with the training set is not fully independent, and the
reader should know which it is.

## 47. A physical scale is stated, never guessed

Nothing reads the pixel size out of an image file. TIFF resolution tags are frequently wrong or
absent, and a silently wrong scale turns every area in a report into a wrong number that looks
right. The scale comes from a `pixel_size_um` metadata column, or from the run's configuration for
a set whose metadata states none, and the report says which images had one. Pixel measurements are
kept beside the physical ones, so a reader can see what was measured and what was converted.

## 48. Group comparisons use physical areas when every image has a scale

Areas in pixels are only comparable between images taken at the same magnification. When every
image in a run has a pixel size, the group comparison uses `mean_area_um2` in place of `mean_area`;
when only some do, it stays in pixels and the run warns that it did. Mixed scales also produce a
warning of their own, because an unscaled comparison across magnifications is a comparison of
instruments rather than of samples.

## 49. Repeated samples count once, and the permutation respects the subject

A study that reads one subject several times has fewer independent observations than samples.
With `subject_column` set, the diversity and taxon tests use each subject's mean, and the PERMANOVA
permutes whole subjects rather than samples, which is the exchangeability the design actually has.
On generated null data with four samples a subject, the free permutation returns p = 0.005 in every
cohort tried while the restricted one returns nothing significant, so this is a correctness fix
rather than a refinement. A subject with samples in both groups is refused rather than handled
approximately: a crossover design needs a paired test, which this engine does not have yet.

## 50. A stack is flattened the way the manifest says, or not at all

Which plane a measurement came from is part of what the measurement is, so the projection belongs
to the dataset and not to a default. `imaging.projection` in the manifest names it: maximum, mean,
or a single plane by index. Without it a stack is refused, and the reason says what to set.

Reading now asks imageio for every page (`index=...`). Its default returns the first page alone,
which meant a multi-page TIFF was quietly measured as its first plane and nothing in the report
said so. The intensity scale is taken from the file's own dtype, so a mean projection of 16-bit
planes is not stretched to fill the range.

## 51. Compounds cluster by Butina, with single linkage still available

Single linkage joins two compounds whenever a chain of neighbours runs between them, so at a loose
threshold it returns a few enormous clusters whose members are not similar to each other: on 48
generated compounds at a Tanimoto threshold of 0.3 it gives 4 clusters, the largest holding 24.
Taylor-Butina grouping over the same pairs gives 7, the largest holding 13, and every member of a
cluster is a neighbour of that cluster's centre. That property is what a cluster is usually read as
meaning, so it is the default. `clustering: single_linkage` keeps the old behaviour, and both the
methods and the limitations say which was used, because the two answers differ.

## 52. Real activity data comes from ChEMBL, combined per compound by the median

ChEMBL was the first repository connected for measured activity because one licence, CC BY-SA 3.0,
covers a whole release, and the attribution it asks for can be written into every manifest the
connector produces. PubChem's terms are set per contributing source, so a PubChem connector has to
carry a licence per record rather than per dataset; that is left until it is needed.
`docs/DATA_SOURCES.md` records what each source's own pages said.

The connector asks the service to leave out what cannot be averaged, rather than dropping it here:
a measurement recorded as a bound ("> 1000 nM") rather than a value, one ChEMBL has flagged with a
data validity comment, and one it marks as a probable duplicate entry. What is left is an exact
value in nM with a pChEMBL value, which is comparable across assays.

ChEMBL holds one row per assay, so a compound appears many times. The table carries one row per
compound: the median of its measurements, not the mean, so that a single mistyped value cannot move
it far, together with `measurement_count`, `assay_count` and `pchembl_spread`. The spread is in the
table rather than hidden inside the average because for EGFR IC50 123 of 1,676 compounds disagree
with themselves by more than a log unit, which is a fact about the data a modeller should see.

A dataset is not written at all when the service does not say which release it served, because
without the release there is no attribution that satisfies the licence.

## 53. A PDB entry is stored as the archive served it, and describes itself

The connector writes each entry's mmCIF file byte for byte as `files.rcsb.org` served it, and takes
the title, method, resolution, organism and deposition date for the manifest out of that same file
rather than from a metadata service. Two reasons: the dataset then describes the files it actually
holds, and the only host it needs is the one that serves the data, so `data.rcsb.org` and
`search.rcsb.org` stay out of the network allowance.

Being handed an error page with HTTP 200 is a real failure mode of file archives, so a response
with no `_atom_site.` records is refused rather than written. A file above the 50 MB the structure
validator accepts is refused at download, since writing it would only fail later.

Reading an mmCIF item needs care: an item the file does not carry comes back from the reader as
None, and treating that as the text "None" made 2HHB, which records its organism under
`_entity_src_nat`, report "None" instead of falling through to it. Found by fetching real entries.

## 54. Sequence-guided superposition fails on distant homologues, measurably

Five globins (1MBN, 2HHB, 1ASH, 2LHB, 1ECD) show both what the structure engine does and where it
stops. Haemoglobin's two alpha chains superpose at 0.23 angstrom, alpha against beta at 1.70 to
1.80 angstrom with 44% identity, and sperm whale myoglobin against haemoglobin beta at 1.85
angstrom with 25% identity: the globin fold, recovered from the archive's own coordinates.

Ascaris haemoglobin (1ASH) lands in a cluster of its own at 5.2 to 9.1 angstrom against the others,
with 21 to 23% identity. Its fold is the same; the residue pairing is not, because at that identity
the sequence alignment pairs the wrong residues and the superposition faithfully reports the
distance between them. This is the limitation `docs/NEXT_STEPS.md` already names -- a structural
alignment that does not depend on sequence, such as TM-align -- now with a measurement behind it.

## 55. A GEO series is split into the two tables, and the scale is stated, not guessed

A series matrix file carries the study's metadata and its values together. The connector splits it:
the value table is written exactly as the file holds it, features in rows, and the manifest declares
that orientation rather than transposing anything.

The sample table is built from the submitters' own `!Sample_characteristics_ch1` lines, one column
per characteristic they recorded, filed by the key each value carries rather than by its position,
because a submitter may record different keys for different samples. A characteristic missing from
a sample is empty. Nothing is inferred, so what a group is remains the submitters' own words.

A series matrix never says whether its values are counts, linear or log2. Decision 4 forbids
guessing the scale, so `value_scale` is a required argument of the query and the manifest records
that a person stated it. `--subject-column` names one of the submitters' own columns as the
subject, where they gave one; GEO has no standard field for it, and it is not derived from titles.

The study's own terms govern, not NCBI's general policy, so the manifest's description carries the
series accession, its contributors, the submitters' summary and whatever they stated about consent
and ethics approval, and the licence field says to read them.

## 56. First real expression study: separable, and too small to mean much

GSE121812, ten pairs of BCLC stage 0 hepatocellular carcinoma and adjacent non-tumorous liver on an
Agilent array, is the first real expression data this project has analysed. The submitters state
informed consent and ethics committee approval, and permission to submit to GEO.

Every model reaches a held-out AUROC of 1.0 and 19,203 of 34,183 probes differ at q < 0.05 after
adjusting for age and sex. The engine's own warning fires: performance that perfect should be
treated as a reason to look for leakage before believing it. Two things are worth recording. The
separation survives respecting the pairing: GEO records no patient identifier, so the run was
repeated with the subject taken from the submitters' own "rep" numbering in the sample titles, and
nothing changed, which rules out a patient appearing on both sides of the split as the explanation.
And 20 samples cannot support a number like that whatever it says, which is why the engine reports
that the uncertainty of a perfect score on five held-out samples cannot be estimated.

Tumour against adjacent normal tissue is close to the easiest contrast transcriptomics offers. It
shows the pipeline runs end to end on real data; it is not evidence that the engine discriminates
anything hard. A study with a subtler contrast is the one that would test it.

## 57. External validation knows when it is being shown the same people

The limitation used to read: NEXUS checks that the dataset differs from the training dataset, but
cannot tell whether the same people were recruited into both. Two GEO studies from one laboratory
showed why that matters. GSE23087 (lung) and GSE133924 (small airway epithelium) both record a
subject identifier, and 69 of the 74 usable subjects of the second were also in the first.
Validating a smoking model trained on the first against the second gives an AUROC of 0.999, higher
than its own internal held-out 0.929, which reads as excellent generalisation and is nothing of the
kind: 52 of those 74 people were in the training set.

So a trained model now records a SHA-256 digest of each subject it was fitted on, and external
validation counts how many of the new cohort's subjects it already knows. Any overlap is refused,
naming the count, unless `allow_shared_subjects` is set, which evaluates anyway and records the
overlap in the result, a warning and the report.

Digests, not identifiers: a subject identifier is pseudonymous but it is still about a person, and
a model that travels between projects does not need to carry it. A digest answers the only question
asked of it. Where either cohort names no subjects the check cannot run, because a "subject" is
then the sample identifier, which two studies never share, and the answer would always be a
reassuring zero; the limitation still says so for that case.

## 58. A sample GEO lists but has no values for is left out

GEO names every sample of a series in the header of a series matrix, including samples whose values
are not in that table because they were measured on another platform. 13 of GSE133924's 87 samples
are empty in every row. Writing them would mean writing samples the data does not support, and the
dataset validator rightly refused the whole study for it. The connector now drops a sample whose
column is empty throughout, from both tables, and the description says how many were left out.


## 59. Two cohorts may record the same contrast in their own words

An independent cohort comes from people who chose their own column names. GSE23087 records
`smoking_status` as `S` and `NS`; GSE87072 records `sample group` as `Cigarette_Smoker`,
`Moist_Snuff_User` and `Non-Tobacco_User`. External validation used to take the label column and
the two class values from the trained model's context, so a cohort that worded the contrast
differently could not be evaluated at all, however well matched it was.

`ExternalValidationConfig` now takes `label_column`, `positive_class` and `negative_class`, each
falling back to the model's own. The compound activity engine already had this in
`ActivityValidationConfig.activity_column`, so this is the same decision twice. Only naming
changes: nothing is fitted, no feature is renamed, and the result carries `labels_read_as`, which
states the column and values read here and, when they differ, the ones the model was trained on.
That matters because matching two cohorts' labels by hand is a judgement, and a reader of the
report should see it was made rather than infer that the names happened to agree.

## 60. Linear and log2 cohorts can be compared, counts cannot

External validation refused any cohort whose `value_scale` differed from the training cohort's.
That is stricter than the pipeline needs: every dataset is brought to a log2 scale before a model
sees it, so a linear cohort (log2(x + 1)) and a log2 cohort end in the same quantity. Counts do
not: they become log2 counts per million, which is a different quantity, and that pairing is still
refused.

Equal scales do not mean equal processing, so a difference now raises a warning rather than a
refusal: GSE23087 is MAS 5.0 and GSE87072 is RMA, and part of any drop between them is
normalisation rather than biology. The warning says so, because a reader cannot tell the two apart
from the score alone.

## 61. The first genuinely independent cohort: a model that does not transfer

The smoking model trained on GSE23087 (lung tissue, 90 samples, held-out AUROC 0.929) was
evaluated on GSE87072 (peripheral blood mononuclear cells, 40 smokers against 40 non-tobacco
users, a tobacco company's own study, no shared subjects). **AUROC 0.519**: it predicted every
sample non-smoker, sensitivity 0.0 and specificity 1.0, and 17 of its features sit more than one
training standard deviation from where they were fitted.

That is the honest answer, and the engine said all of it without being told: the large-drop
warning, the cohort-shift warning and the scale warning all fired. It is also what the earlier
0.999 against GSE133924 had been hiding behind 52 shared people.

The failure is transfer, not absence of signal. Trained within GSE87072 itself, the same pipeline
separates smokers from non-tobacco users in blood with a held-out AUROC of 1.0 over 20 samples and
260 of 54,675 probes at q < 0.05 adjusted for age, led by 208524_at (GPR15, the known
smoking-responsive blood marker) at +1.05 log2. The lung model's own candidates are
xenobiotic-metabolising genes of airway epithelium (CYP1B1, AKR1B10, AKR1C1), which PBMCs do not
express that way. So the two tissues answer the same question with different genes, and a model
fitted on one has no reason to work on the other. Nothing in the lung study could have shown this;
only a cohort from elsewhere could.


## 62. A probe is mapped to a gene by the platform's own annotation, or not at all

Two studies on different arrays share no probe identifier, so a model fitted on one cannot touch
the other. They do share genes — but only if something says which probe measures which gene, and
nothing in a probe identifier encodes that. `1007_s_at` is not a gene name; it is an address on one
company's array.

So a dataset may carry one `feature_annotation` file, two columns wide: the feature identifier and
the gene symbol. `nexus fetch-geo --gene-symbols` writes it from the platform's own annotation in
the GEO archive, and from nothing else. GEO has not annotated every platform; where it has not, the
connector says so plainly instead of falling back on a guess, and the study can still be analysed
by feature.

An analysis asks for genes with `feature_space="gene_symbol"`, and the collapse happens once, after
the log2 transformation and before anything is fitted or tested, so no step sees both spaces. Each
gene becomes the median of its features, not the mean: probes for one gene often disagree, some
because they bind a transcript the sample does not carry and some because they saturate, and one
such probe moves a mean more than it should.

Three kinds of feature are left out, and all three are counted in the result and the report: a
feature the annotation does not mention, a feature it gives no gene, and a feature it gives several
genes. The last is the interesting one. A probe listed as `MIR4640///DDR1` measures something about
both, and attributing it to either would be an invention.

## 63. A model carries its feature space, and validation does not get to choose

`feature_space` is written into a trained model's context. External validation reads it from there
rather than from its own configuration: a model fitted on genes can only be applied to genes, and
one fitted on an array's probe identifiers only to that array's probes. A cohort with no annotation
meeting a gene-level model is refused with the reason, and a cohort on another array meeting a
probe-level model is refused by the existing check for absent features.

Absent features got a release valve at the same time. Refusing outright was right while every
cohort was on one platform, but an older or smaller array genuinely lacks genes a newer one has:
GPL96 carries 12,502 of the 20,848 genes GPL570 does. `allow_missing_features` fills the absent
ones with the training cohort's medians, which leaves the model predicting without them, and says
how many of its selected features it lost. Two of twenty, in the run below.

## 64. Across groups, platforms and a matched tissue: the ranking transfers, the threshold does not

The lung smoking model, refitted on genes, was validated on GSE7895: bronchial airway epithelium,
Boston University, Affymetrix U133A, no shared subjects, a different group from the training study
and a different array. **AUROC 0.995** (95% CI 0.980 to 1.0) on 73 samples, against 1.0 on its own
held-out lung samples.

And yet its accuracy at the 0.5 threshold is 0.288, with sensitivity 0.0: it calls every single
person a never-smoker. The two studies' values sit at different levels, so every score is shifted
down, and the ordering survives while the decision does not. The engine now says this itself,
because an AUROC of 0.995 beside a balanced accuracy of 0.5 is a statement about calibration that
the AUROC alone hides. The honest reading is that the model ranks people by smoking exposure across
groups, platforms and laboratories, and that any threshold has to be set on the cohort it will be
used in — which is a different and weaker claim than the AUROC invites.

A shuffled-label control on the same cohort gives 0.454 (CI 0.330 to 0.598), so the 0.995 is not an
artefact of the mapping. Setting the two results beside each other: the same model reaches 0.519 in
blood (decision 61) and 0.995 in airway epithelium. Tissue is what decides whether a signature
transfers; the platform and the research group are obstacles the gene mapping can get past.


## 65. A threshold taken from the new cohort's own scores, never from its labels

Decision 64 left a model that ranked a new cohort at an AUROC of 0.995 and then called every person
in it a never-smoker. The ranking travelled and the 0.5 threshold did not, because another
laboratory's values sit at another level and every score moved with them.

A threshold has to come from somewhere, and there are only three places. Leaving it at 0.5 is what
already failed. Choosing it from the new cohort's labels is fitting to the answer and would make any
reported accuracy meaningless. So it comes from the new cohort's *scores*, which exist before any
label does: the threshold is the quantile of those scores that leaves the same share positive as the
training cohort had. The share travels with the model, as `training_prevalence` in its context; the
scores come from the cohort being judged; its labels are not touched.

That buys an assumption, and the assumption is stated rather than hidden: the two cohorts must hold
a similar share of positives. Where that is wrong the threshold is wrong by exactly that much. So
the result reports both — `external` at the threshold the model was fitted with, and
`at_matched_prevalence` beside it — and the report prints both rows with the assumption written
underneath. Neither replaces the other, and `ClassificationMetrics` now carries the threshold it was
computed at, so no number in this project states a decision without stating where the line was.

Measured on the two cohorts that failed at 0.5:

| Cohort | As fitted (0.5) | At the cohort's own threshold |
| --- | --- | --- |
| GSE7895 bronchial epithelium, AUROC 0.995 | accuracy 0.288, balanced 0.500, recall 0.000 | accuracy 0.904, balanced 0.933, recall 0.865 |
| GSE87072 blood, AUROC 0.519 | accuracy 0.500, balanced 0.500, recall 0.000 | accuracy 0.487, balanced 0.487, recall 0.600 |

The first is the point: a signature that was useless at the fitted threshold becomes a usable
classifier, without its labels being consulted. The second is the guard: where the model cannot rank
the cohort, moving the threshold invents nothing, and the result stays at chance. A recalibration
that improved the second as well would have been a bug.

The threshold itself is worth seeing: 1.4e-05 for the airway cohort. The logistic model is not
mildly miscalibrated on another platform, it is utterly miscalibrated, and only its ordering
survived. That is the honest description of what transfers between laboratories, and it is a
weaker claim than any AUROC implies.


## 66. Probabilities mapped onto the model's own training scores, by rank

Decision 65 gave the decision back. It did not give the number back: the airway cohort's median
probability was 5.5e-05 where the model's own training median was 0.994, so every probability it
reported outside its training cohort was meaningless even where the decision drawn from it was now
right.

A trained model therefore records the percentiles of the scores its cross-validation gave samples
while they were outside the fitting fold — out of fold, so the reference is not optimistic. A new
cohort's scores are then mapped onto that distribution by rank: the lowest score here becomes the
model's lowest training score, the median becomes the median. No label of the new cohort is used,
no ordering changes, and the assumption is the same one decision 65 already named, that the two
cohorts hold a similar mixture of people.

This does not make a probability true, and nothing label-free could. It makes one comparable with
the probabilities the model reported in training, which is what a reader of a score from elsewhere
actually lacks. So the result reports the Brier score before and after and a calibration curve on
the mapped scores, and the reader can see whether it helped:

| Cohort | Median probability | Brier score | Calibration after mapping |
| --- | --- | --- | --- |
| GSE7895 bronchial, AUROC 0.995 | 5.5e-05 → 0.994 | 0.704 → 0.097 | 0.01 → 0.00, 0.08 → 0.57, 0.90 → 1.00, 1.00 → 1.00 |
| GSE87072 blood, AUROC 0.519 | 1.3e-14 → 0.997 | 0.500 → 0.472 | 0.01 → 0.38, 0.08 → 0.62, 0.94 → 0.50, 1.00 → 0.50 |

The airway cohort's Brier score falls by a factor of seven and its calibration curve becomes
monotone. The blood cohort's barely moves and its curve stays flat near 0.5, which is the correct
behaviour for a model that cannot rank that cohort: mapping a distribution cannot create
information, and a procedure that had improved the second as much as the first would have been
measuring itself rather than the data.

## 67. A taxon table from MGnify is summed to genus, keeping what could not be placed

`nexus fetch-mgnify` takes MGnify's own table of lineages. Reads placed outside the Bacteria and
Archaea are left out and counted: a stomach biopsy's 16S library holds host and plant reads too, and
in the first study fetched the bean family alone took 0.7% of reads. Reads placed no deeper
than a family or above are kept under that name, marked unclassified, because dropping them would
change every other proportion. Two genera of one name in different families stay apart.

## 68. Taxa are compared at equal depth when the groups were read unequally

The first real study was read about twice as deeply in one group as in the other, and that alone
makes rare taxa differ: absent becomes half a read, and present becomes several. Measured by
splitting that study's own 60 gastritis samples at random and thinning one half, share of 100 splits
with at least one false finding at q < 0.05:

| Median depth ratio | All reads | Rarefied |
|---|---|---|
| 0.99 | 3% | 0% |
| 1.12 | 3% | 4% |
| 1.28 | 6% | 0% |
| 1.45 | 16% | 3% |
| 1.84 | 47% | 2% |

Rarefying always would cost sensitivity where depth has nothing to do with the groups: it loses one
planted taxon in the generated set. So `equal_depth` is unset by default, which rarefies when the
groups' median depths differ by more than a quarter, and the run warns when they do. A difference in
depth can also mean the groups were sequenced separately, which no setting repairs.

## 69. The first real stomach study separates its groups, and does not show why

MGYS00001188 (PRJNA313391, Wang et al. 2020): 120 gastric mucosa samples. Early gastric cancer
against chronic gastritis: PERMANOVA p = 0.002 but R squared 0.046, and 40 of 332 taxa at q < 0.05.
With the labels shuffled 50 times, 4% of runs had any finding.

- Against the paper: of the 17 genera it reports at p < 0.05, 14 could be tested, 13 point the same
  way and 7 are significant here, all 7 in the paper's direction. This is the same samples through
  another pipeline, so it checks the engine and is not independent evidence.
- The exception is Ochrobactrum, the paper's leading genus at 21 to 30% of reads. MGnify's reference
  leaves 37% of reads at its order, Rhizobiales, and calls almost none Ochrobactrum. The two are
  probably the same reads; that is an inference, not something checked.
- The paper found no difference in Shannon diversity here; the engine does (p = 0.015).
- **10 of the 26 named genera are on the published list of laboratory reagent contaminants** (Salter
  et al. 2014, doi:10.1186/s12915-014-0087-z), as are 11 of the paper's 17. The paper describes no
  blank controls, the cancer samples were read about half as deeply, and the submitters' records do
  not say how samples were batched. So contamination and batch cannot be ruled out.
- The cancer patients are 8.5 years older on average. Adjusting for age and sex outside the engine
  keeps 28 of the 43 findings that analysis started from, and age-matched groups still separate
  (p = 0.001). The engine itself
  cannot adjust.
- Helicobacter, the known stomach resident, is lower in early cancer but not significantly (q = 0.13).

## 70. Three or more groups are asked one question, not every pair

With `additional_groups`, the diversity measures and each taxon are tested by a one-way analysis of
variance across every group rather than by a Welch test for each pair. Testing each pair multiplies
the comparisons and answers a question the study did not ask; the omnibus test answers "do these
groups differ at all here", which is where an analysis of several arms starts. The two named groups
keep their means, difference and Hedges' g in the result, so the common follow-up is already there,
and every group's mean is reported for each taxon. A post-hoc test naming which group differs from
which is in `docs/NEXT_STEPS.md`; without it, a significant q-value says only that some group
differs. The PERMANOVA was already multi-level: it now receives one code per group instead of a
case-or-not flag.

Decision 67's depth check compares the deepest group's median read depth against the shallowest,
not the first two, so adding a third arm cannot hide an uneven depth.

## 71. DICOM is read only after someone else has de-identified it

A DICOM file carries the patient's name, identifier, birth date, the institution and the visit
alongside the pixels. NEXUS does not de-identify data, so it refuses a file that still holds any of
twenty identifying elements, or whose BurnedInAnnotation says text is drawn into the pixels. The
check is conservative: an element that is present and not empty counts as identifying whatever its
value looks like, because this code cannot tell a placeholder from a real name. Passing is not a
statement that a file is safe to publish; it is the minimum before anything is read at all.
Elements that narrow a person down without naming them, such as dates and age, are reported and
left as they are, because a study often needs them and removing them silently would be worse.

Nothing reads the pixels for burned-in text, so a file whose annotation element is absent is read
with a warning that says so. That gap is in `docs/NEXT_STEPS.md`.

## 72. A DICOM file's own pixel spacing is trusted, unlike a TIFF tag

Decision 47 keeps physical scale out of image file tags, because a TIFF resolution tag is often
wrong or absent. PixelSpacing is different: the standard defines it, states its units and requires
it for the images this engine can measure, so it is read and recorded as coming from the file. A
pixel_size_um column still wins over it, and each image records where its scale came from.
Non-square pixels are averaged, with a warning, because the measurements here are areas and
equivalent diameters rather than lengths along one axis.

## 73. DICOM intensities are mapped over a window the image does not choose

Stored values mean nothing on their own: the modality rescaling turns them into Hounsfield units or
the modality's own quantity, which can be negative. Mapping each image over its own minimum and
maximum would make two images incomparable, so the window comes from the file's WindowCenter and
WindowWidth, or from the whole stored range when it states none. Both are the same for every image
of a study with the same settings, which is what the group comparison needs. MONOCHROME1 images,
where a low value means white, are inverted, so that brighter always means more.

## 74. Taxa other laboratories found in their blanks are marked, not removed

The microbiome engine marks a genus on the list of Salter et al. 2014 (doi:10.1186/s12915-014-0087-z),
counts how many of a run's findings are on it, and warns. It removes nothing: Streptococcus is on the
list and lives in people. Genera split since from a listed one, Cutibacterium and Paraburkholderia,
are marked too. Reads placed no deeper than a family are never marked, so the count is a floor: 37%
of the first stomach study is unplaced Rhizobiales, an order with several listed genera.

## 75. A second stomach study does not confirm the first

PRJNA481413 (He et al. 2022, Nanchang): biopsies from beside the cancer of 57 patients against 115
patients with gastritis, most of these with two biopsies, so the patient is the unit. MGnify has not
processed it, so `scripts/amplicon_table.py` names its raw reads against MGnify's own reference. The
matching contrast in the first study joins its early and advanced cancers.

The table can be trusted as far as it was checked. Helicobacter above 1% of reads agrees with the
hospital's own test in 235 of 263 biopsies, and the three genera that study's abstract names as
marking cancer, Lactobacillus, Veillonella and Gemella, are all higher here at q < 0.05.

| | First study | Second study |
|---|---|---|
| Whole community, PERMANOVA | p = 0.001, R squared 0.057 | p = 0.42, R squared 0.005 |
| Taxa at q < 0.05 | 63 of 328 | 58 of 280 |
| Of those, on the contaminant list | 14 | 9 |

- Of the first study's 63 findings, 34 could be tested in the second. **12 point the same way, where
  chance gives 17**, and 2 are significant in the same direction: Lactobacillus and unplaced
  Sphingomonadaceae. Five are significant in the opposite direction.
- None of the 11 testable findings on the contaminant list was confirmed.
- Lactobacillus is higher beside cancer in both. In the second study it survives adjustment for age,
  sex and H. pylori, but not restriction to antral biopsies from one city. It is a lead, no more.
- The second study's own pattern, several mouth genera higher beside cancer, is absent in the first.
- Shuffling patients' labels 500 times gave a finding in 5.6% of runs, so the engine is not the cause.

The studies differ in the gene region read, the way reads were named, the laboratory and, for a third
of the cancer biopsies, the part of the stomach. So this does not show that the first study is wrong.
It shows that its findings, as this project measures them, do not carry over.
## 76. The follow-up is gated by the one-way test and corrected on its own

A significant one-way result says that some group differs, not which. The follow-up tests every
pair of groups with Welch's test, for the taxa the one-way test found and no others, and controls
the false discovery rate over those comparisons together. Gating on the first test is what keeps the
two stages honest: testing every pair of every taxon from the start would multiply the comparisons
by the number of pairs, and correcting the follow-up against the whole table would punish it for
comparisons nobody asked for. Welch's test is used rather than Tukey's, because the groups differ in
size and in variance and Tukey's assumes they do not. The report prints the gate and the correction
above the table, so a reader is not left to assume either. Diversity measures are not followed up
yet; that is in `docs/NEXT_STEPS.md`.

## 77. Spread is measured beside the separation, not left to the reader

A PERMANOVA answers "do these groups differ" with one p-value, and groups that differ only in how
variable they are produce one as readily as groups that differ in composition. Every run now also
compares the spread: each sample's distance to its own group's centre in the principal-coordinate
space of the same dissimilarities, with an F statistic whose null comes from permuting the labels,
and whole subjects permuted where a subject column is named. The report prints both, and a run
warns when the spread differs, saying whether the separation could be about either or whether the
spread is the only difference there is. The limitation that used to say a significant result does
not say which now says where to look.

Only the positive-eigenvalue axes are used, as implementations of this test generally do, so a
dissimilarity far from Euclidean loses part of its structure here; the share of negative
eigenvalues is already reported beside the ordination. The comparison is skipped above 1,500
samples, because it decomposes a samples-by-samples matrix.

## 78. Residues are paired by shape, and the pairing is searched for

Pairing residues by sequence alignment and superposing what it pairs answers a different question
from the one a structure comparison is for: it asks how far apart two chains have drifted, not
whether they fold alike. Five real globins showed where that ends, recovering the fold down to 25%
identity and failing below it (decision 54). The engine now pairs residues by shape instead, and
that is the default; the sequence pairing is kept as a setting, because the drift it measures is
worth measuring when the chains are related.

The quantity maximised is the TM-score, which weighs each pair by how close it ends up and is
normalised by a chain's length, so that it neither grows with the number of pairs the way a count
does nor worsens with them the way a deviation does. Both normalisations are reported, by the
shorter chain and by the longer, because one asks whether the smaller chain is contained in the
larger and the other whether the two are the same size and shape. The same-fold threshold is the
published 0.5 rather than a deviation in angstrom.

The pairing is found by search, in outline the published TM-align procedure: every gapless
threading of one chain along the other is scored, the best of them and the sequence alignment are
each refined by superposing, re-pairing on the distances that produces and repeating until the
pairing stops moving, and the best result is kept. The dynamic programme that re-pairs is
order-preserving with free end gaps, written so that each row is one vectorised pass, and it is
checked against an exhaustive search over the alignments of a small pair of chains. This is not
TM-align: there is no secondary-structure seed and no seed combination, so a hard pair may be
aligned less well here than there, and a low score is weaker evidence of a different fold than a
high score is of the same one.

Two warnings come with it. The score is reported for short chains but flagged: the threshold was
calibrated on whole domains, and below about 80 residues a good superposition of part of one chain
onto part of another reaches 0.5 without the folds being related. And the alignment keeps the order
of both chains, so a circular permutation cannot be matched at all.

## 79. A file's own helices and strands are read, and the inference is kept as a fallback

The helix fraction was inferred from the distance between a residue and the fourth one after it,
which is a rule about geometry rather than a reading of the entry. A deposited mmCIF usually states
where its helices and strands are, in `_struct_conf` and `_struct_sheet_range`, and what the
depositor recorded is better evidence than the rule; it also separates a strand from a coil, which
the rule cannot do at all.

Both are now reported, side by side. The stated fractions are read from the file and not checked
against the coordinates, because entries are assigned by different programs and different versions
of them and two files can disagree about the same fold; the inference stays for predicted models,
which usually state nothing, and a run says plainly which chains have which. Where both exist their
average distance is reported as a warning past 20 percentage points, which is a check on the
inference rather than on the file. On the generated folds the inference sits about 12 points below
the stated figure, every time and in the same direction: the window it uses straddles the junction
at each end of a helix, so it understates a fraction it cannot overstate.

The stated elements also give the structural alignment another starting point, the one TM-align
begins with: residues in the same kind of element score against each other, and the pairing that
maximises that is a guess at the correspondence made before a single coordinate is read. The
synthetic generator writes the records for the segments it built, so what the engine reads can be
checked against what the generator intended.

A turn is recorded in the same category as a helix and is deliberately not counted as one. A
residue claimed by both a helix and a strand keeps the first claim: nothing here is in a position
to arbitrate between two assignments, and a file that withholds a range is left alone rather than
guessed at.

## 80. A TIFF's own scale is read, and a PNG's printing resolution is not

A dataset whose scale lived only in its files had to have it typed into the metadata, which is a
transcription step and therefore a place to get a factor wrong. Three records are read now, in the
order of how plainly they state a physical size: the OME-XML a microscope writes, which gives a
number and a unit outright; ImageJ's own metadata, which gives the unit beside the ordinary
resolution tags; and those tags alone, whose unit says whether they mean inches or centimetres.

The order matters more than it looks. An OME file has stated its scale or has chosen not to, so its
resolution tags are whatever its writer put there and are not consulted as a fallback. A resolution
tag that states no unit is a ratio between the two axes rather than a length, and is not read at
all. A resolution of exactly 72, 96, 150 or 300 per inch is what a writer puts in a file that has no
scale, and reading one as a specimen scale would put every measurement out by a factor of a
thousand, so those four are refused with a warning that says why.

A PNG's `pHYs` chunk is not read at any point. It is a printing resolution and nothing else, its
defaults are exactly the values above, and a microscope that wanted to state a scale would not be
writing PNG.

A pixel size in the metadata still wins, because a person wrote it for this dataset and the file's
record may have survived an export that resampled the pixels. Where both exist and differ by more
than one percent, the run says so and names which it used. Non-square pixels are reported and the
width is used, which is the same rule the DICOM reader already follows.

## 81. Objects are found in one channel and measured in all of them

A colour image was averaged into one plane and measured there, which is right for a photograph and
wrong for a two-colour acquisition: the thing that marks the shapes and the stain being quantified
sit in channels of their own, and averaging them measures neither. Each channel is now kept beside
the plane, every object is measured in every channel, and the run's `segmentation_channel` chooses
which channel the objects are found in. The default stays the mean of the channels, because that is
what the engine did before and an image whose shapes are in all its channels is still segmented best
that way.

Separating the two steps is the point. Where a stain sits on the objects, the choice changes nothing
about what is found and only the intensity reported; where a channel holds something the others do
not, a speck of debris fluorescing for instance, segmenting the mean counts it as an object and
segmenting the channel that shows the shapes does not. Both cases are tested.

Each channel is reported inside the objects, outside them and as the ratio of the two, which is
the quantity a stain is usually read as, and each becomes a measure in the group comparison beside
the shape measures, under the same correction. A channel that holds nothing gives a mean of zero and
no p-value rather than a fabricated one.

What is deliberately not done: nothing unmixes the channels, and nothing records or corrects for
exposure and gain. An intensity here is what the instrument recorded, which is not an amount of
anything and is not comparable between sessions. The report says so.

## 82. Three alert catalogues, each named beside the alert it raised

Only PAINS was applied, and an alert was a bare name. RDKit ships two more catalogues about how a
compound behaves, and they are not interchangeable: PAINS warns about interference with an assay,
BRENK about fragments that make a poor starting point for a lead, NIH about reactive or unwanted
groups in a screening collection. All three are applied by default, each alert carries the
catalogue that raised it, and the report counts compounds and distinct filters per catalogue and
says in one line what each catalogue is about. Which catalogues to apply is a setting.

The vendor collection catalogues RDKit also ships, ZINC and the ChEMBL ones, are left out: they
describe what a particular supplier would not sell, which is a different kind of statement and not
one this engine should make on a compound's behalf.

A test worth keeping: aspirin raises an alert, from BRENK and from nothing else. An approved drug
carrying an alert is the plainest demonstration that these are warnings about screening behaviour,
not statements about safety, and the limitation now says so with that example in it.

## 83. A tree over the compounds, so a cluster has a distance and not only members

Butina and single linkage answer which compounds share a cluster and nothing else. Two clusters of
six tell a reader nothing about whether one is a tight series and the other a loose collection that
happened to clear the threshold. A third option builds the whole tree: average linkage over one
minus the Tanimoto similarity of every pair, cut at the similarity threshold, with the distance at
which each cluster's last two parts were joined reported beside it.

Average linkage rather than the alternatives. Single linkage chains through intermediates, which is
the behaviour the Butina grouping exists to avoid; complete linkage asks every member of a group to
resemble every other, which splits a series that varies at one position. Average linkage is also
what the chemoinformatics literature uses for this.

The tree is written out in Newick notation, which any phylogenetics viewer draws, with each node at
half the distance of its join so that the path between two leaves is the distance between them. It
needs every pair, so it is refused above 2,000 compounds and the run falls back to Butina rather
than spending the memory; the fallback is reported as the clustering that was used, not as the one
that was asked for.

What the height is not: a property of the chemistry. Another fingerprint or another linkage gives
another tree over the same compounds, and the report says so.

## 84. A paired design compares each subject with itself

A crossover or a before-and-after study was refused outright: the engine asked that every subject
sit in one group, because permuting subjects whole is the right restriction for a study of two
populations and the wrong one when a subject appears on both sides. Setting the design to paired now
asks the other question. The PERMANOVA permutes the label inside each subject, so the null is "the
order of this subject's own samples does not matter" and no subject is ever compared against
another; the diversity measures and the taxa are tested on each subject's own change, with Cohen's
dz as the effect size, which says how consistent a change is rather than how large it is beside the
spread between subjects. The spread comparison is permuted the same way.

What the design costs: a subject read in only one condition carries no difference, so its samples
are left out and the run says how many went. A paired design needs the subject column and exactly
two conditions; more than two needs a repeated-measures model, which this is not, and asking for one
is refused rather than approximated.

The demonstration is in the generator. Its crossover option applies the planted effect to each
subject's own community, so subjects differ from each other far more than the effect does. On that
data the paired run finds 6 of 10 planted taxa with a separation p of 0.004; the same data analysed
as two populations finds no taxon at all and a separation p of 0.942. On null cohorts the paired
p-value is uniform: over 40 of them, 3% fall below 0.05 and the median is 0.40.

What it still cannot do: separate the change from anything else that happened between the two
measurements, such as the time between them or the order they were taken in, and a crossover is
assumed to carry nothing over from one period into the next. Both are in the report's limitations.

## 85. A reference export is read as it stands, and an entry with no public identifier is left out

A corpus assembled by hand in a reference manager could not be registered: the literature engine
reads the record table a connector writes, and a person has a `.bib` or `.ris` file.
`nexus/datasets/references.py` reads both into that same table, so a reading list and a repository
search are analysed by one code path.

Two rules follow from decisions already taken here.

Nothing is fetched. The records are whatever the file says, so a mistake in the export is a mistake
in the dataset, and the manifest says so. Looking each entry up would correct the file, but it would
also mean sending a stranger's bibliography to a service, and it would hide which part of the
dataset is the person's own work. The manifest also states what a search manifest cannot: the
selection is whoever assembled the file, so it is not a search anybody can repeat.

An entry is kept only when it carries a digital object identifier or a PubMed identifier, beside a
title and a year. A citation key such as `smith2020gut` names a record inside one person's library
and cannot be looked up by anyone else, which is the same reason the PubMed connector refuses a
record with no identifier. Entries left out are counted, named and printed by the command rather
than dropped quietly, and a file where nothing can be identified is refused outright.

BibTeX accent commands are decoded (`M{\"u}ller` becomes `Müller`). An author's name is read by
people and is what co-authorship grouping matches on, so leaving the TeX in would both look wrong
and split one author into two.

## 86. The curves a figure needs are computed in the result, and reduced for drawing

A report could state AUROC and AUPRC but nothing could draw the curves they summarise: the result
held one point, the confusion matrix at one threshold. `ClassificationMetrics` now carries
`roc_curve`, `precision_recall_curve` and `threshold_sweep`, so a figure has numbers to draw and a
reader has somewhere to see what a different threshold would have decided.

Three choices inside that.

The curves are asked for in full (`drop_intermediate=False`) and reduced here, to at most 200
evenly spaced points plus both ends plus the point at the threshold in use. scikit-learn's own
thinning follows its own rule and can drop the operating point, which is the one point a figure has
to be able to mark. The reduction is for drawing, so it is tested against what it must not change:
the area under the reduced curve equals the reported AUROC to four decimal places at 40, 300 and
5,000 samples. `distinct_thresholds` states what the curve came from, because a figure that quietly
stands for 4,710 thresholds should say so.

The sweep is a short grid of 19 thresholds with the operating one inserted, not every distinct
score. It is read by a person weighing one kind of mistake against the other, and 5,000 rows is not
read by anybody. The curves remain for the fine structure.

`best_threshold_balanced_accuracy` and `best_threshold_f1` name the best rows, and both the field
descriptions and the report say they are optimistic: they are chosen on the same samples they are
scored on. Reporting the best threshold without that sentence would be the quiet overfitting this
engine spends its cross-validation avoiding.

## 87. A heatmap's values are computed with the result, standardised and clustered

The engine reported which features the primary model used but nothing to draw them from: a heatmap
of selected features against samples needs the values themselves, ordered so that the picture has
structure. `BiomarkerResult.expression_block` now carries them, and `PcaResult.groups` names the
class of each projected sample so a plot can colour a point without the metadata beside it.

Each feature is centred and divided by its own spread across the samples shown. In the original
units a heatmap shows which features are expressed loudly and nothing else, so the colour would
carry no information about the contrast being studied. The field says what a value means, because a
heatmap colour without a stated scale is decoration.

Rows and columns are ordered by `clustering.clustered_order`: the leaf order of an average-linkage
tree, rotated at each join by `optimal_leaf_ordering`. A dendrogram may swap a node's children
freely, and which swap it happens to pick decides whether a block in the picture looks like a block.
Features are clustered on correlation distance, so features that rise together sit together whatever
their level; samples on Euclidean distance over the standardised profile.

The block is capped at 100 features and 300 samples, because the result travels over the network and
a heatmap of more is a picture of nothing. Above the sample cap it holds a random subset, and says
so in `source` and `sampled_from`: the analysis itself always uses every sample, and a thinned
figure that does not admit to being thinned is a lie about the cohort.

Nothing here is fitted and no model sees it. The standardisation uses every sample shown, labels
included, which would be leakage in a feature but is not in a picture of the cohort.

## 88. Figures are Vega-Lite specifications built in Python, with their data inside them

The platform needs interactive scientific figures. Plotly, ECharts and Vega-Lite were weighed,
Vega-Lite was chosen, and `nexus/figures/` builds the specifications.

Why Vega-Lite. A specification is a dictionary, so the figures are built, tested and diffed in
Python like anything else here, and nothing in the package imports a charting library. The runtime
that draws them is about a tenth of Plotly's bundle, and the grammar is declarative, so a figure
cannot quietly compute something different from what the engine computed. ECharts would mean
writing option objects with no schema; Plotly would mean a much larger page for 3D that no figure
here needs. The dashboard's existing inline SVG stays for the small panels it already draws: it
needs nothing to run, and a figure that must work with nothing running is worth keeping.

What this buys that SVG could not: hover with the values behind the mark, zoom and pan bound to the
scales, clicking a legend to isolate a group, and PNG or SVG export from the browser.

The data travels inside the specification. A figure is then self-contained — it can be saved,
handed to anything that speaks Vega-Lite, or read as the numbers it stands for — and a page needs
one request rather than two. The cost is size, which is why the volcano is capped at 5,000 points
and the heatmap at 100 by 300.

Every figure states its method in the subtitle, names its axes with units, gives the sample count,
and carries a note saying what it does not say. The obligations are in the module docstring rather
than in each caller, because a figure that omits them is the easiest kind of lie to tell.

The specifications are verified by drawing them. `vl-convert-python`, a development dependency,
holds the Vega runtime itself and renders a specification to PNG with no network, so the tests draw
every figure rather than asserting that a dictionary has the keys someone expected. That caught
three faults a structural test would have passed: a selection named once but used in two layers,
which Vega refuses; a threshold line that inherited the volcano's x field, found no such column and
drew nothing; and the same line, given one row of its own, drawn once per feature as 400 dashes.

## 93. A network is laid out in Python, and only drawn when there is one to see

Vega-Lite draws what it is given and has no force layout, so `nexus/figures/layout.py` places the
nodes with the Fruchterman-Reingold spring model and the figure receives coordinates. The layout is
deterministic for a seed: a figure that moves between two runs of the same analysis cannot be
compared with itself, and a reader who sees it move learns to distrust it.

What a spring layout says is limited, and the figures say so. Which nodes are joined is exact.
How far apart two nodes look is the compromise the springs settled on, not a distance in the data.
That is why the compound map colours by scaffold and the sequence map by cluster: the colour is a
fact from the analysis, placed on a picture that is only an arrangement.

A network of fewer than six nodes is not offered at all. The generated compound set at its default
threshold has two neighbouring pairs, and a figure of four dots and two lines says less than the
table it came from while looking like a finding.

## 94. A sample's quality is read against its own cohort, and only there (2026-12-23)

The quality figure puts every sample on the x axis, ordered by its own median expression, with that
median on y. The first design plotted the median against the missing fraction, which on a clean
matrix is a column of dots on a single vertical line: a figure that says nothing is worse than no
figure, because the reader spends attention on it.

Ordering by the value on the y axis turns the cohort into a curve, and a sample that sits off the
end of that curve is visible without any threshold being drawn. The missing and zero fractions stay
in the tooltip, where they are read for one sample at a time, which is how they are used.

The colour says only what the engine already decided: `unusual profile` is the engine's robust
outlier flag, and both values are named in the scale's domain so that a cohort with no outliers is
not drawn in the outlier colour. The subtitle says in words that an unusual profile is a reason to
look at a sample, not a reason to drop it.

## 95. A seed pairing is a 2-D mask (2026-12-23)

`secondary_seed` combined the two chains' "has an element" masks with `|` before indexing, which
only works when the chains are the same length. Every synthetic family is equal-length, so the
tests passed; every real comparison is not, and the four globins (1MBN 153, 2HHB A 141, 2HHB B 146,
1ASH 147) raised a broadcast error in the superposition stage.

A pair scores when both residues carry the same element and that element is not `other`, which is
one 2-D mask over the pair grid. The regression test trims one synthetic chain by eleven residues
so that an unequal comparison is covered where no network access is needed.

## 96. A figure leaves in four forms (2026-12-23)

A figure a reader cannot carry away cannot go in a thesis, a slide or an email, and one whose
numbers they cannot get at is a picture of a claim rather than evidence for it. So
`GET /runs/{id}/figures/{key}.{form}` serves each figure as `vl.json` (the specification, data
inside), `csv` (the rows it draws), `svg` and `png`.

The CSV is built from the specification rather than from the result, so it is by construction the
rows the picture draws and not a second extraction that can drift from it. A layered figure
gets a `layer` column naming the part each row belongs to, so a curve can be told from the limit
line drawn beside it.

The pictures are drawn by `vl-convert`, which carries Vega-Lite and its fonts as a compiled
library: no browser, no network, and the same specification gives the same bytes anywhere. It is
tens of megabytes, and a deployment that only hands specifications to a page has no use for it,
so it is the optional `figures` extra. Without it the specification and the rows are still served
and the two picture addresses answer 503 naming what to install, rather than the endpoint
disappearing and a caller having to guess why.

## 97. The report says which figures belong to it (2026-12-23)

Every run's Markdown report now ends with a Figures section listing each figure, its note and its
address. The alternative, embedding the pictures, was rejected twice over: a picture pasted into
Markdown is a copy that can drift from the result it came from, and one encoded into the text
makes a file nobody can read in a terminal. The section is added centrally in the worker, from
the stored result, so all seven engines carry it and it cannot disagree with what the API serves.

`nexus demo` writes every figure as an SVG beside its report, because a demonstration exists to
be looked at and a report naming figures nobody can see is a worse advertisement than one naming
none.

## 98. Every figure says in words what it shows (2026-12-23)

A figure with no words cannot be read by a screen reader, quoted in a summary, or understood by
anyone reading a result rather than looking at it. `Figure.description` joins the title, the
subtitle's method, a sentence measured off the specification (how many points, and what range
each axis covers) and the caveat already in `note`. It is built from the same numbers the figure
draws, so the words cannot disagree with the picture.

It is a property of `Figure` rather than an argument each of the eighteen builders passes, so a
new figure gets one without its author remembering to, and `__post_init__` writes it into the
specification as Vega-Lite's `description`, which a page turns into the figure's accessible name.
A saved SVG opened on its own is a bare picture, so the drawn SVG also carries `title` and `desc`
elements, which Vega's renderer does not write.

## 99. The palette is measured, and the first one failed (2026-12-23)

`nexus/figures/palette.py` simulates the three common colour vision deficiencies (Viénot, Brettel
and Mollon, 1999) and measures the separation between every pair of category colours in L*a*b*,
plus the WCAG ratio that says what survives a greyscale printer. The test suite fails if two
marks come within 20 units of each other under any of them.

Writing the check found that the palette in use failed it: the accent teal and the muted grey sat
4.4 units apart under deuteranopia, and `q <= 0.05` against `q > 0.05` on the volcano was drawn in
those two colours. The three category colours now differ in lightness as well as hue (accent
`#0e6f68`, contrast `#d08b14`, muted `#c5cad1`), which is what carries both colour blindness and
grey printing; reference lines moved to their own colour so a guide can never be mistaken for a
category. The fourth colour, used by one figure for a four-level rule, separates by hue but
shares the accent's lightness: that figure is for a screen, and it is in KNOWN_ISSUES.

## 100. A saved figure is given a width (2026-12-23)

Figures are built with `"width": "container"` so a panel decides how wide they are. Drawing one to
a file has no container, and Vega falls back to a couple of hundred pixels: the first exported
SVGs had their titles cut off and their axes squeezed into a stripe. The export substitutes a
fixed width suited to a page. Found by looking at the rendered files, not by a test.

## 101. An activity result keeps its predictions (2026-12-23)

`ActivityResult.predictions` and `ActivityValidationResult.predictions` hold one row per
compound: what was measured, what the out-of-fold model said, how similar the nearest training
compound was, and whether that puts it inside the applicability domain. A score is a summary of
these rows, and the summary hides the two failures that matter most in an activity model — a
model right in the middle of the range and wrong at both ends, and a model right only where it
has seen the chemistry before. Both are obvious in the figure and invisible in R-squared.

The rows are capped at 5,000 and thinned by taking every nth rather than the first n: a compound
file is often sorted by activity, so the first n would be a biased picture of the model.

The demonstration's own figure makes the point the reports have been making in prose since the
activity engine was built: every held-out compound is outside the domain, so every point is drawn
in the extrapolation colour, and the cloud is visibly flatter than the identity line.

## 102. The folds are drawn beside what they have to beat (2026-12-23)

`fold_scores` draws each fold's score and, in the muted colour, the featureless baseline and the
shuffled-label mean. They are not results and are not coloured as though they were: an R-squared
of 0.4 means nothing until it is seen next to the -0.43 a model with no features gets on the same
split. The subtitle states whether the model beats both, which is the engine's own
`found_signal`, rather than leaving the reader to compare three bars by eye.

## 103. A comparison is drawn with what changed written on it (2026-12-23)

`GET /runs/compare` now carries a figure: one bar per model per run, on the first metric every
model of every run reports (AUROC, then R-squared, then accuracy, then a mean). The subtitle
names the configuration keys that differ and says whether the runs used the same dataset
version, because a comparison of numbers without the thing that changed between them is a league
table rather than an experiment, and a difference across dataset versions is not the
configuration's.

No metric common to every model means no figure: a bar chart that silently compares one model's
AUROC with another's R-squared would be worse than nothing.
## 104. A genome-wide table is a file, not part of the result (2026-12-23)

A run's result is one JSON document, loaded whole whenever anyone opens the run. The differential
table is 34,183 rows on the smallest real study this project has run, which is several megabytes
of JSON to render a page that shows the top of it. This was the first item on the audit's own list
of highest-value work.

`EngineOutput.tables` carries full tables out of an engine as CSV bytes; the worker stores each in
object storage and records its key on the run (`analysis_runs.table_keys`, migration 0006), and
`GET /runs/{id}/tables/{name}.csv` serves them. The biomarker engine keeps the 2,000 most
significant features in the result and writes every tested feature to its `differential` table.
The result says how many it left out, and the report says where they are.

Capping without keeping the rest somewhere was rejected: a reader looking up one gene's q-value
should not have to re-run the analysis. The CSV travels as a field excluded from the serialised
result, so the megabytes are carried once and stored once.

## 105. Which terms appear together (2026-12-23)

The literature engine counted terms and authors but never which of them appeared in the same
record, so the network the brief asks for had no data behind it. `term_links` takes the terms the
report already lists, counts the records holding each pair, and reports the Jaccard index beside
the raw count: the index alone cannot tell a pair that co-occurs three times from one that
co-occurs three hundred, and the count alone favours whatever is most common.

A pair is dropped when one term is a word of the other. "lung" and "lung cancer" co-occur by
construction, and a network of those says only that the tokeniser makes bigrams.

Only the top 40 terms are linked and only 200 pairs are kept. Beyond that a co-occurrence network
is a hairball that looks the same whatever the corpus is, which is the failure mode of this kind
of figure everywhere it appears.

Nothing here is a claim that two terms are related. The subtitle says so in those words: two
terms in one abstract is where a reader's work starts.

## 106. A network of names is drawn with the names on it (2026-12-23)

Rendering the term network showed two faults a test would not have. The names were in the tooltip
only, which is right for compound identifiers and useless for terms, where the names are the
content: a network is now labelled when it has 30 nodes or fewer. And the node colours came from
Vega's `tableau10` scheme, so the one part of the figures that had never been measured was the
part a reader uses to tell groups apart. Networks now take their colours from the measured
palette: the three category colours where three are enough, and Okabe and Ito's eight-colour set
otherwise, which the palette test holds to a lower bar (10 units rather than 20) because eight
colours cannot be as far apart as three.

## 107. The threshold-dependent numbers get a figure of their own (2026-12-23)

AUROC is the headline of every biomarker run and it is threshold-free: it says how well the
scores order the samples, not what the model does when it has to answer. The confusion matrix is
the model as it would be used, at the one threshold the run chose, and it is the figure that makes
the difference visible. Colour is the share of the actual class rather than the count, so the two
rows can be compared when the classes are different sizes; the counts are printed on the cells,
because those are the samples themselves and a reader should not have to read them off a scale.
The subtitle names the threshold and says that moving it moves every number in the figure.

## 108. Importances are ordered by the drop, not by its size (2026-12-23)

Permutation importance can come out negative: shuffling a feature made the held-out AUROC go up,
which happens by chance when a feature carries nothing. Ranking by the absolute value would put
those at the top of a figure whose axis says "mean drop", so the twenty largest drops are the
twenty largest signed values, and a negative one is drawn as a bar to the left of zero where it
belongs. Each bar carries one standard deviation of the repeats as a rule, because on a small
cohort those intervals overlap and a bar chart without them invites a reader to rank features
that are not ranked. The subtitle says in plain words that an importance is not a cause and that
two correlated features can both look unimportant.

## 109. Subgroups are drawn against chance, with their sizes in reach (2026-12-23)

A subgroup table is read by eye for the one row that is worse than the rest, and the number that
decides whether that row means anything is the subgroup's size. The figure fixes the axis to the
full zero-to-one range so small differences are not magnified by a zoomed axis, draws a dashed
rule at chance over the bars, and puts the sample and positive counts in the tooltip. The subtitle
names the smallest subgroup, because that is the one whose score a single sample can move. It says
a gap is a question to investigate, not a finding.

## 110. A composition is drawn from rarefied counts, eight taxa at a time (2026-12-23)

The microbiome engine reported diversity, ordination and differential taxa but never what a
sample is actually made of, which is the first figure anyone in the field looks for. The result
now carries a composition block: the share each of the eight commonest taxa takes of each sample,
with everything rarer as one band.

Three choices in it are deliberate. The shares come from the rarefied counts, not the raw ones,
because a composition read off unequal depths compares a deep sample's rare taxa against a
shallow one's absence of them. Eight taxa is the size of the measured colour set: a stacked bar
with repeated colours cannot be read, so the cap is the palette's, not an aesthetic one. And the
block holds at most 150 samples, thinned evenly through an ordering that runs group by group, so
a large cohort gives a figure of the same size rather than a result object that grows with it.

Samples are ordered within their group by the commonest taxon's share. That is a way of reading
the bars and the subtitle says so, because an ordering that looks like a gradient invites a reader
to see a trend that nothing tested.

## 111. One least-squares fit, shared by the two engines that need it (2026-12-23)

The biomarker engine fits a linear model per feature to adjust for age, sex or batch. The
microbiome engine needed the same thing for centred log-ratios, and the choice was between a
second implementation and a shared one. `nexus/engines/linearmodel.py` now holds the fit and the
design-matrix builder; the biomarker engine renames the shared columns to its own units (log2
fold change, Hedges' g) and the microbiome engine to its own (CLR difference, effect size).

The shared module knows nothing about either engine's data, so neither engine's vocabulary leaks
into it: it takes a matrix and a design whose label column is named, and returns an effect, its
interval, a standardised effect, a p-value and a false discovery rate.

## 112. Microbiome covariates adjust the taxon test and nothing else (2026-12-23)

`categorical_covariates` and `numeric_covariates` adjust the per-taxon test, and the result and
report say so in those words. They do not adjust PERMANOVA, PERMDISP or the diversity
comparisons, and the report states that too. Adjusting a permutation test for a covariate means
restricting the permutations or permuting residuals, which is a different method with its own
assumptions, not a flag on this one; claiming an adjustment that had not happened would be worse
than not offering it.

Covariates are refused with more than two groups and in a paired design: the first would need the
one-way test rewritten as a model, and the second already removes anything constant within a
subject, so a subject-level covariate there is not a covariate at all. A covariate that changes
between repeated samples of one subject is refused rather than averaged, and so is one that
decides the group, which no adjustment can fix.

The unadjusted group means stay beside the adjusted estimate. A reader comparing the two can see
what the adjustment moved, which is the thing worth looking at and is lost if the means are
recomputed from the model.

## 113. Entrez gene ids beside the symbols, and a feature space that uses them (2026-12-23)

A gene symbol is a name, and names are revised: HGNC renames genes between annotation builds, so
two cohorts annotated years apart can disagree about what a gene is called while measuring the
same gene. The Entrez gene id does not move. GEO's own platform annotations carry it in a
`Gene ID` column beside `Gene symbol`, and the connector now writes both, so `features.csv` has
three columns rather than two.

`FeatureSpace.ENTREZ_GENE` collapses a matrix onto those ids exactly as `GENE_SYMBOL` collapses
it onto symbols; the collapse itself is the same median of a gene's features, and the aggregation
report names which identifier it used. A model records the space it was fitted in, so external
validation follows it without being told.

Nothing is inferred. A probe GEO gives no id keeps an empty one and is left out of the collapse,
counted in the same `features_without_gene` figure as an unnamed probe, and an annotation fetched
before this change has no `gene_id` column at all: reading it that way says to fetch it again
rather than falling back to symbols, because a silent fall-back would hand back exactly the
instability the id was chosen to avoid.

Measured on two synthetic platforms sharing no probe, where the second cohort's annotation renames
every symbol: by id the model transfers with AUROC above 0.8, and by symbol the two cohorts share
no feature at all and validation is refused. The real argument, that a symbol moves between
builds, has not been checked on real studies, because the GEO archive was out of reach at the
time. The column name is taken from the annotations the earlier runs downloaded, where it is present.

## 114. A batch shift is removed inside the folds, or not at all (2026-12-23)

Two answers to a batch effect already existed: name the batch as a covariate of the differential
analysis, or give the models the batch as a feature. Neither changes the values, so neither helps
a model whose features are swamped by a shift that has nothing to do with the classes.
`remove_batch_effect` is the third answer, and the way it is fitted is the whole of its
correctness.

The offsets are estimated by least squares with the class kept in the model, so what the classes
differ by is not removed along with the batch. They are estimated inside every training fold and
applied to that fold's scored rows, and again on the whole training set for the model that scores
the held-out samples; no row ever contributes to the correction that is later applied to it. A
batch that holds only one class is refused outright, because its shift cannot be told from the
difference between the classes and no arithmetic can separate them.

A sample whose batch no fitting row belonged to has no offset and is left as it is, counted in
`samples_in_unseen_batches`. The alternative — centring it on its own batch's mean — would use
the scored samples to correct themselves, which is the leak this is built to avoid.

That same reasoning decides the question `NEXT_STEPS` had left open, what to do with a new cohort
whose batches are different: nothing. A model records that it was fitted on corrected values, and
external validation scores the new cohort as it is and warns that a shift between the cohorts is
now part of what is being measured. Claiming to correct a cohort the model has never seen would be
inventing the correction.

Measured on 90 subjects, 200 features, three batches with no confounding and a batch shift two
and a half times the class difference: held-out AUROC 0.942 plain, 0.950 with the batch as a model
feature, 1.0 corrected; cross-validated AUROC 0.880 against 0.925.

## 115. A stated helix is checked against the coordinates of its own file (2026-12-23)

Decision 79 read the helices and strands an mmCIF file states, and the run compared the stated
helix fraction with the inferred one on average. An average catches a file whose numbering is
wrong; it cannot catch one misplaced element, because a helix stated where there is none is
offset by a helix that is there and unstated.

Each stated helix is now checked on its own. `helical_residues` marks every residue covered by a
span whose length matches a helix turn, and a run of stated helix where fewer than half the
residues are marked is reported with its own residue numbers and the share that was confirmed.
The run warns once, naming the weakest stretch.

Both figures come from the same file, which is what makes this worth reporting: it is not a
difference of opinion between two methods but a file disagreeing with itself, and the usual
causes — an annotation copied from another entry, a renumbered chain — matter to anyone using it.
The threshold is half the residues, and the inference stays the fallback it has always been: the
run says which of the two is wrong only in the sense of naming the stretch, never by correcting
one from the other.

On the synthetic structures, whose stated elements are the ones the generator built, nothing is
reported, which is the control this check needed.

## 116. Circular permutations are searched for by cutting, and only where it matters (2026-12-23)

An order-preserving alignment cannot match a fold whose pieces come in a different order: start
from either end and the other piece is behind you. That limitation was written down when the
structural alignment went in, and `permuted_alignment` is the answer to it. It cuts the second
chain at each of a dozen evenly spaced points, reads it from there, runs the ordinary search on
the rotation, and maps the pairs back onto the original numbering, so the reported pairing is one
that does not run in order along both chains.

Three guards keep it honest. It is opt-in, because it costs one search per cut. It runs only for
pairs the straight alignment did not call the same fold, so nothing that already matched is
re-explained by a cut. And a permuted score is believed only when it beats the straight one by
0.1: cutting a chain gives the search more freedom, so a small gain is what freedom buys rather
than evidence of a permutation.

Measured on one shape in two lobes against the same shape with the lobes swapped: the straight
alignment reaches 0.50, the permuted one 1.0 at exactly the junction, pairing all 120 residues.
On two unrelated traces the gain from cutting stays under the 0.1 the engine requires.

The cut is reported as the second chain's own residue number, and the run warns that those pairs'
RMSD and identity describe a match no sequence alignment can reproduce.

## 89. The dashboard is rendered on the server, in Python, with no JavaScript toolchain

The platform is Python-first, so the browser interface is FastAPI routes, Jinja2 templates and one
stylesheet. Charts are inline SVG built by `apps/dashboard/charts.py`: the numbers are already in
the process that renders the page, so sending them to the browser to be drawn there would add a
build step, a package manifest and a second place where a figure can be wrong.

What this gives up is live updating: a running analysis is seen by reloading the page. That is the
right trade while runs are minutes long and one researcher is watching them. Revisit if several
people need to watch a queue at once, which is when server-sent events would earn their keep -
and even then only the queue needs them, not the figures.

The charts are a small library rather than a dependency for the same reason the report renderer is
(decision 67): Vega, Plotly or Matplotlib would each bring either a browser bundle or a rendering
process, and none of them would produce a figure that carries its own data table.

## 90. The dashboard is read-only, and signs in with the platform's own API keys

A browser cannot send an `Authorization` header by itself, so the dashboard keeps the key in a
cookie that is `HttpOnly`, `SameSite=Strict`, `Secure` outside development and valid for twelve
hours. The cookie holds the key itself rather than a session identifier: the API already accepts
that secret in a header, so it is no more powerful in a cookie, and inventing sessions would mean a
second table, a second expiry and a second revocation path for the same thing. Revoking a key
closes the dashboard on the next page view, which a test checks.

Every page is read-only, and that is the point rather than an omission. A dashboard that could
register data or start a run would need protection against forms submitted by other websites and
against a page view that costs an hour of compute. Runs are started through the API or the command
line, where the caller holds the key deliberately. Revisit when a second person uses the platform
and wants to queue work without a terminal; a single write path - submitting a run from a dataset's
page - would then need its own token in the form and a confirmation step that states the cost.

The roles are the API's: a `reader` key browses, and only an `admin` key sees the key list. A key
reaches only the projects granted to it, enforced in the same service functions the API calls, so
there is no second idea of who may see what.

## 91. Reports are rendered by a renderer that only knows our own Markdown

Reports and model cards are Markdown written by `nexus/engines/reporting.py`, and their text
contains identifiers, file names and study descriptions that came out of uploaded files. A general
Markdown library accepts raw HTML by default, so showing a report through one would mean trusting
either the library's sanitiser or the data. `apps/dashboard/markup.py` escapes the text first and
then recognises only the constructs our reports contain: headings, paragraphs, bullets, block
quotes, tables, code spans, bold and http links. Anything else stays as the escaped text it was.

Revisit if reports start carrying images, nested lists or footnotes, which would be the moment to
take a maintained library plus a sanitiser rather than grow this one.

## 92. A figure never carries meaning in colour alone

Every chart the dashboard draws also renders the numbers behind it as a table, under a disclosure
beneath the figure. Series are told apart by marker shape as well as hue, a scatter is limited to
three series because every pair of its colours has to be distinguishable rather than only
neighbouring pairs, and a status is always a word and a glyph as well as a colour. Text is never
painted in a series colour: several of the lighter slots are illegible as text, so identity comes
from the mark beside a label.

The eight data colours are a fixed order, assigned by slot and never cycled, so a series keeps its
colour when a filter changes which series are on screen. They were checked for separation under
deuteranopia and tritanopia against both of the dashboard's own surfaces, rather than against a
generic white, because the dark theme is a different set of steps and not an inversion of the light
one. A ninth series would have to become "other" or a facet.

## 117. The drawing runtime is vendored, and a figure still reads without it

Decision 89 said the dashboard renders on the server with no JavaScript toolchain, and the
figures it drew were SVG written by Python. Zoom, pan, hover and selection cannot be had that
way, and they are what a reader needs on a volcano with twelve thousand points or a heatmap of
fifty genes against a hundred samples. The run pages now draw the Vega-Lite specifications of
decision 88 in the browser.

The runtime is vendored: `vega`, `vega-lite` and `vega-embed`, minified, under
`apps/dashboard/static/vendor/` with their licences beside them. No page fetches anything from a
content delivery network, because a research install may have no outward network at all, a
third-party script would see every page a researcher opens, and a figure that depends on
someone else's uptime is not reproducible. The cost is 846 KB in the repository and a version
to update by hand; both are written down here so the next person knows why.

There is still no build step. The three files are served as they were published, the page's own
script is 100 lines, and nothing is compiled, bundled or transpiled.

A figure that does not draw is not a blank space. Each one is a `figure` element holding the
title and method in the page's own type, a table of the same numbers in a `details`, and a link
that downloads every number as CSV — all rendered on the server. If the runtime is missing, the
browser has scripting off, or the specification fails, the text says so and the numbers are
still there. That also makes the page readable by a screen reader and in print, which a canvas
is not.

The specification is embedded in a `script` element of type `application/json`, with `</` and
`<!--` escaped so nothing in the data can end the element early. The data inside it comes from
uploaded files, so it is treated as hostile.

## 118. The workstation shell holds no copy of any view (2026-12-23)

The dashboard is now an application shell rather than a set of separate pages: a persistent
explorer tree on the left, a command toolbar across the top, a workspace in the middle, an
activity panel below it and an inspector on the right. The obvious way to build that is a
client-side application that fetches JSON and renders each view in the browser, which would
mean writing every view twice — once on the server for the page at its own address, once in
JavaScript for the shell — and keeping the two in step for ever.

Instead the shell fetches the very address a browser would visit, with `fragment=1`, and the
template renders its content without the surrounding frame. One template, one route, one
version of every view. A page still works on its own: open `/dashboard/runs/<id>` and the whole
page renders on the server, which is also what happens with scripting off, because the explorer
is a list of real links.

What the shell adds is the frame: panels that resize and collapse and are remembered between
visits, tabs over the open resources, an inspector that follows the selection, a command
palette on Ctrl+K, and keyboard navigation of the tree. That is about 700 lines of plain
JavaScript with no framework and no build step, consistent with decision 89.

Three things the shell refuses to do. It does not draw a part of the platform that does not
exist: the knowledge graph is named in the explorer as "not in this installation" rather than
shown as an empty page. It does not offer a control that cannot act: creating a project,
registering data and submitting a run all change the platform, so those buttons show the real
API and command-line calls instead of pretending the read-only dashboard can do them, and
Export is disabled unless the open view actually offers downloads. And every count in the tree
is a count of rows this key may read, from the same service functions the API uses.

## 119. A table in the shell is handled in the browser, over the rows it was given (2026-12-23)

The first review of the workstation asked for sortable headings, hideable and resizable columns,
a filter, paging and a real empty state - the handling a researcher expects of any table. Two
ways to give it: ask the server again on every sort and page, or work on the rows already in the
page.

The rows are already there. A table arrives rendered, sorts and filters without a request, and
keeps working with a key that may read only part of the installation, because the enhancement
never asks for a row the page was not given. The cost is that sorting a table sorts a page of
results, not the whole table: `enhanceTables` is applied to the tables the server renders, which
are capped at a few hundred rows, and anything larger is a file download instead. The point where
that becomes wrong is the point where a page starts sending more rows than anyone will read, and
then this becomes a query - recorded in NEXT_STEPS rather than guessed at now.

Two details that are not obvious. A column counts as numeric only when every value in it parses,
so a column of "1 of 20" sorts as text and a blank always sorts to the end rather than as a small
number. And a table laid out automatically ignores a width set on one column, so the first drag
fixes the layout, writes every column's current width, and then sets the table's own width -
otherwise the browser quietly shares the space out again and the drag appears to do nothing.

## 120. What is pinned, folded and hidden belongs to the browser, not the key (2026-12-23)

Pinned resources, folded branches, panel widths and icon-only mode are kept in `localStorage`.
They are one person's view of their own machine, they change many times a minute, and writing
them to the database would mean a write path in an interface that is deliberately read-only
(decision 90) and a row of personal preference attached to an API key that may be shared.

The cost is honest and worth stating: none of it follows a reader to another machine. A pin
holds a target and an address, never a copy of the resource, so a pinned run that is later
deleted simply fails to open rather than showing something stale.
## 121. A profile library is a dataset of its own, and the search says which it needs (2026-12-23)

`phmmer` compares a query against sequences. `hmmscan` compares a query against models, each one
built from an alignment of a family's members, which is how a search finds relatives whose
sequence identity has fallen below what a pairwise comparison can recognise. The two take
different references, so the reference cannot stay one kind of thing.

A HMMER library is therefore its own modality, `profile`, with its own file role and its own
validator. The validator reads headers only — the format line, and each profile's NAME, LENG,
ALPH, ACC and DESC — because the models themselves are HMMER's to read and nothing here would
gain from parsing their probabilities. It refuses a file that does not begin with `HMMER3`, a
library over a nucleotide alphabet, two profiles of one name, and a pressed index (`.h3m` and
friends) in place of the `.hmm`, since `hmmpress` is run by the search on a copy of its own.

Because an engine can now take either kind of reference, `ProteinDatabaseSearchEngine` declares
`reference_modalities` and the experiment service honours it, and a run that pairs `hmmscan` with
a sequence reference, or `blastp`/`phmmer` with a library, is refused by name rather than by a
failure inside the tool.

A profile is a model, not a sequence, so a profile hit reports no percentage identity: there is
nothing to be identical to. Coverage is of the profile's own length.

Measured on the synthetic families: a profile per family built from three of its four members
recognises the held-out fourth, every time, as its own family and no other.

## 122. A set with distances gets a map, and the map says what it cannot hold (2026-12-23)

A protein run and a compound run both end in a list of pairs. A reader cannot see the shape of a
set from a list of pairs, and both runs already hold the distances a map needs, so both now carry
one: the items laid out by classical multidimensional scaling, coloured by the cluster they were
put in. The method is the one the microbiome engine has used on community dissimilarity since it
was written, so it moved into `nexus/engines/ordination.py` and all three engines share it.

The two distances are not the same kind of thing. One minus the Tanimoto similarity of two
fingerprints is defined for every pair of compounds and needs nothing added. Two sequences have
no such number: the engine reports only alignments strong enough to be worth reporting, and a map
built from those alone would have nowhere to put the pairs it left out. Filling them in at the
largest distance would be inventing numbers. So the comparison now also divides each pair's
alignment score by the geometric mean of what the two sequences score against themselves, which
is defined for every pair, weak ones included, and costs one extra alignment per sequence.

Neither distance is a metric, and a flat picture cannot hold every distance at once in any case.
The figure says both: the share of the variation on each axis, and the share of the eigenvalue
total that is negative, which is the part of the distances the page is dropping.

Above 3,000 items no map is drawn. Measured here: the eigendecomposition takes 0.4 s at 1,500
items and 2.3 s at 3,000, and the cost is cubic, so the next step up is minutes.

Measured on the generated families: six families of five sequences land in six groups whose
within-group spread is more than ten times smaller than the distance between them. Two of the six
sit close enough together on two axes that four of the thirty sequences are nearest the wrong
centre, which is the honest limit of a flat picture and is written into the test.

## 123. A structure run is mapped from the scores it already measured (2026-12-23)

The structural alignment gives a TM-score for every pair it compares, including the pairs that
matched over too little of the shorter chain to be worth a row in the table. Those scores were
thrown away; they are kept now, as a matrix, and the chains are placed from one minus the score
by the same method the protein and compound sets use.

The map is drawn only where the residues were paired by shape and every pair was compared. A
sequence pairing produces no TM-score at all, and once the pair limit cuts the comparison short
the matrix has holes, so in both cases no map is drawn rather than one with invented numbers.

The picture is worth more than the clusters it is coloured by. On five generated families of
four chains the map puts each family in its own tight group — every chain is nearer every one of
its own relatives than anything else — while single linkage over the same scores merges them into
two clusters, because the generator builds its families out of one vocabulary of ideal helices
and strands, so unrelated families legitimately reach the same-fold threshold. The colours say
what the clustering concluded and the positions say what was measured; where they disagree, as
here, the reader can see the disagreement.

## 124. Two pairings that disagree are combined on what they agree about (2026-12-23)

The structural alignment refined each of its seeds on its own and kept the best result. Two good
pairings usually agree about one part of a fold and disagree about another, and the part they
agree on is a starting point neither of them began from. The search now takes the best refined
pairing, intersects it with each of the next three, and refines each agreement; a combination is
kept only when it beats everything refined on its own, so the result can never be worse than
before.

This is TM-align's idea and not its recipe. TM-align also starts from fragment pairs and from a
secondary-structure alignment built inside the search; here the stated elements arrive as one
more seed from the caller, and there is no fragment-pair stage. The remaining gap is written in
KNOWN_ISSUES.

Measured, on pairs made hard on purpose (1.6 A of coordinate noise, 60% of residues substituted):
of 66 pairs, 4 improved and none got worse, the largest gain 0.035 of TM-score, for 11% more
time. On chains of unequal length, 3 of 51 improved by at most 0.009. The step is cheap and
strictly an improvement, but it is a refinement of the last decimal rather than a new capability,
and it is recorded that way.

## 125. The separation and diversity tests carry the covariates too (2026-12-23)

Decision 112 adjusted the taxon test for covariates and left the rest of the microbiome run
unadjusted, because a permutation test cannot be adjusted by adding a term to it. Both are
adjusted now, each by the method its own statistic allows.

The separation test becomes a partial PERMANOVA. A sum of squares on a dissimilarity is the
trace of a projection applied to the centred distance matrix, which is McArdle and Anderson's
(2001) way of fitting a linear model to a distance; the grouping is then tested for what it adds
to a model that already holds the covariates. The null distribution comes from Freedman and
Lane's scheme: the part of the dissimilarity the covariates do not explain is permuted, the part
they do explain is put back, and the design stays as it is. Permuting the labels instead would
shuffle them against the covariates as well, which makes the test optimistic exactly when the
two are related — which is the only reason to adjust.

The diversity measures are ordinary numbers, so they go through the same linear model as the
taxa. The group means printed beside them stay the measured ones, so a reader can see what the
adjustment moved.

The dispersion test is still unadjusted, and the report now says that rather than claiming the
whole run is adjusted. With repeated samples the permutation swaps whole subjects, which needs
every subject read the same number of times; an uneven design is refused with that reason rather
than permuted wrongly.

Each permutation costs a pair of elementwise sums rather than two matrix products: a projection
is idempotent and symmetric, so the sum of squares it explains is the sum of its elementwise
product with the centred distance matrix. That is quadratic in the samples where the definition
is cubic, and a test checks the shortcut against the definition. A thousand permutations take
0.08 s at 100 samples and 0.66 s at 300.

Measured on the cohort where nothing differs between the conditions and four fifths of the cases
sit in one batch: plain PERMANOVA gives pseudo-F 4.7 to 9.0 at p 0.001 over three seeds, and the
adjusted test gives 0.83 to 1.01 at p 0.44 to 0.79. On a real effect with a balanced age
covariate the adjusted test keeps p 0.001 and the same share of the dissimilarity.

## 126. A cohort measured by another technology is matched, not converted (2026-12-23)

Decision 60 refuses to score a count cohort with a model fitted on intensities, because log2
counts per million and log2 intensities are not the same quantity and no constant relates them.
That refusal stands as the default and is now something a run can answer rather than only obey.

What survives between the two technologies is which genes are high and which are low within a
sample. So `match_distribution` ranks each sample's values, reads the ranks as percentiles, and
replaces them with the values the training cohort's samples had at those percentiles. This is
quantile normalisation against a stored curve: a model now carries
`training_value_distribution`, a hundred-and-one point curve built by averaging each training
sample's own quantiles, which is compact and does not assume the two cohorts have the same
number of features. Ties take the average of the positions they share, and a missing value
stays missing, because an absent feature is a different question with its own setting.

The numbers the model sees after this are the training cohort's own, so a difference between
the cohorts in how strongly a gene is measured — rather than in where it sits among the others
— is lost. The result says the values were matched, and the run warns in those words.

Measured on cohorts with the same planted effect, one read as counts and one as intensities:
within one technology the matching costs almost nothing (AUROC 0.642 to 0.638 at a weak effect,
0.781 to 0.779 at a stronger one), and across the two it reaches the same figure as the
unmatched comparison within one (0.638 and 0.779), which was not possible to run at all before.
A cohort with no planted effect scores 0.47 after matching, so the mapping manufactures nothing.

## 127. What one substitution does is measured, beside what the model predicts (2026-12-23)

The activity engine fits a model over the whole set and reports how well it holds up on
scaffolds it never saw. That answers one question — how far structure carries the activity —
and cannot answer the question a chemist asks next: what happens if this chlorine becomes an
amine. Matched molecular pairs answer it without a model. Two compounds that differ by a single
substituent on the same core are a pair, and the difference between their two measured values
is evidence that owes nothing to any fit.

`nexus/chem.py` gained `single_cuts`, which cuts each compound at one acyclic single bond with
RDKit's `rdMMPA` and returns the larger side as the core and the smaller as the group, both as
canonical SMILES carrying `[*:1]`. A substituent above `MAX_SUBSTITUENT_ATOMS` (13 heavy atoms)
is not a substitution worth naming, so that cut is dropped. `nexus/engines/activity/pairs.py`
groups the compounds by core, pairs every two groups on that core, and reports each
transformation over at least `minimum_pairs` pairs (3 by default), strongest mean change first.
A transformation is marked consistent when the size of its mean change exceeds the standard
deviation of the changes behind it, which is the plainest statement that its pairs agree.

Two compounds can be cut in more than one place, so one pair of compounds can appear under two
transformations — here the chlorine-to-amine substitution on a ring, and the whole ring swapped
on the amide. Both are real decompositions of the same measured difference, so both are kept,
and the report says the count is of cuts rather than of distinct compound pairs. A core shared
by very many compounds is capped at `MAX_PAIRS_PER_CORE` (200) and a set above
`MAX_COMPOUNDS` (5,000) skips the step, because the pairing is quadratic in the compounds on a
core.

Activity cliffs — pairs whose single substitution moves the value by more than `cliff_above` —
are listed beside the model's own scores on purpose. They are where a model fitted on structure
is most likely to be wrong, because the two compounds look nearly the same to it.

The step runs only for a regression. A difference between two classes is not a change in a
measured quantity, so nothing is reported for a classification run.

Measured on the generated set (6 series of 14 members, seed 3): 407 comparisons over 61 cores
in 0.05 seconds, with 25 transformations over 3 or more pairs and 25 cliffs above 1.0. The
figure drawn from it shows the consistent transformations in the accent colour and the ones
whose pairs disagree in grey, with a rule of one standard deviation across each bar.

## 128. An SDF is read into the same table a CSV builds (2026-12-23)

Compound sets arrive as SDF as often as as CSV: ChEMBL, PubChem and most vendor catalogues
write one. The reader turns each record into the row the CSV path already produces — an
identifier, a SMILES string and the remaining columns as properties — so every check that
exists keeps working unchanged, and a dataset is the same dataset whichever file it came in.
A test runs the compound engine over the same set both ways and compares the descriptors,
the scaffolds and the clusters.

Three choices were open to guesswork and are settled explicitly:

- The identifier is a `compound_id` tag where the file has one, whatever its capitalisation,
  and the record's title line otherwise. A record with neither is refused by name rather than
  given a number, because a row number is not an identity (decision 4).
- The structure comes from the connection table, written back out as canonical SMILES. An SDF
  carries no SMILES string, so there is nothing else honest to do.
- Coordinates are dropped. Nothing downstream uses them, and a pose carried silently through a
  pipeline that ignores it is worse than one that says it was dropped. A record with three
  dimensional coordinates raises a warning in those words; the flat depiction RDKit writes for
  a molecule with no conformer does not, because it was never anyone's data. Stereochemistry is
  not coordinates: a test writes two enantiomers in three dimensions and reads them back as two
  distinct structures.

A record RDKit cannot read is an error naming its position in the file, not a record dropped
quietly. `chem.write_sdf` was added beside the reader, so tests write their fixtures through
RDKit rather than by hand.

## 129. A substitution is drawn, not only named (2026-12-23)

`Cl[*:1] -> NC(=O)[*:1]` is precise and almost unreadable. A chemist reads a structure, so the
strongest substitutions are also drawn: one row each, the group that was there, the group that
replaced it, and the mean change over the pairs that make the substitution.

A drawing is an SVG from RDKit, carried inside the Vega-Lite specification as a base64 data URL
on an image mark. That keeps one figure type rather than two: the same specification renders in
the page, exports to SVG and PNG through the same converter, and carries its own rows. Nothing
is fetched when the figure is drawn, which a figure that pointed at a file could not promise.
Six substitutions cost about 40 KiB of specification, which is why the figure is capped at six
rather than at the twenty-five the table lists.

Two details follow from a drawing not being data. The csv a reader downloads leaves out any
column holding one — a base64 string is not something to check a claim against, and it would
bury the numbers beside it — and keeps the SMILES, which is what identifies the fragment. And
the attachment point's map number is stripped before drawing: it records which cut the fragment
came from, which belongs in the SMILES rather than on a picture, where it reads as part of the
structure. A fragment RDKit cannot parse is left out of the figure rather than drawn empty.

## 130. The compound profile draws the scaffolds it counts (2026-12-23)

A scaffold table says `c1ccc2ccccc2c1` has nine compounds. Drawn, it says the set is built on
naphthalenes. The compound profile now draws its eight most common scaffolds in a grid with the
count beneath each, built on the same mechanism as the substitution drawings (decision 129):
RDKit SVGs carried in the specification as data URLs, left out of the csv, with the SMILES kept
there instead.

Ordered by how many compounds share a scaffold, so a scaffold with one compound is not drawn
however distinctive it is, and a compound with no scaffold at all — an acyclic one has none —
is skipped rather than drawn as an empty box. The subtitle says how many of the set's compounds
the drawn scaffolds cover, so a figure of eight rings cannot be mistaken for the whole set.

## 131. A community can be tested against a quantity, not only between groups (2026-12-23)

Age, pH, time on treatment, dose: a study often measures something that is not a grouping, and
cutting it in two to use the test that exists throws away most of what it says. PERMANOVA was
defined over any design matrix, so a measured quantity enters as one column and one degree of
freedom rather than as one column per group.

`partial_permanova` was generalised into `_added_term`, which tests any block of the design for
what it adds to the rest, with Freedman and Lane's permutation of the residuals as before. The
grouping test and the new `gradient_permanova` are both thin callers of it, so there is one
implementation of the statistic and one of the permutation scheme.

`gradient_columns` names the quantities. Each is tested for what it adds to a model that
already holds the grouping and any covariates, so a variable that is only the grouping under
another name adds nothing and is reported as adding nothing — a test on the generated set where
the quantity is the condition plus a trace of noise gives p > 0.1 while the grouping itself
gives p < 0.05. A paired design is refused, because what it removes is exactly the sort of
variable this tests. A column that is missing, constant or not a number is refused by name.

The result carries a Spearman correlation with the first ordination axis beside each test. It is
descriptive and labelled as such: the axes come from the dissimilarity, not from these
variables, and the permutation test is what the claim rests on.

Measured. The generator can now plant a dose-response (`exposure`): the effect on each affected
taxon scales with the subject's own exposure. On 80 samples the planted quantity gives
pseudo-F 1.76 at p 0.002 with the condition already in the model, while a random column beside
it gives 0.62 at p 0.99. Over 200 null cohorts with no planted effect, 2.0% of runs fell below
p 0.05 and 5.5% below 0.10, so the test is if anything conservative rather than optimistic.

## 132. A second grouping is measured beside the one being compared (2026-12-23)

"Does the sequencing run explain more than the condition does" is the question a reviewer asks
of any microbiome result, and until now the only answer available was to adjust for the run and
watch the condition's p-value move. `factor_columns` names further groupings; each is tested
with `added_term` for what it adds to a model already holding the comparison and any
covariates, and its share is of the same total, so the two numbers can be set side by side.

A factor and a covariate are different questions about the same column. A covariate is
something to remove before looking at the comparison; a factor named here is something to
measure in its own right. A column may be one or the other, not both, and naming it as both is
refused rather than quietly resolved.

A column with one level is refused, and so is one with a different value for every sample,
which is an identifier rather than a grouping and would otherwise explain everything.

Measured on a cohort with a batch effect planted in twenty taxa over three runs: the run adds
5.4% of the dissimilarity at p 0.002, beside the condition's 8.6%, while a meaningless
north/south label on the same samples gives 1.3% at p 0.33.

## 133. A stack says whether its planes are depths or moments (2026-12-23)

Decision 50 made a stack unreadable until the manifest says how to flatten it. That stopped the
silent measurement of plane zero but left a worse case open: a maximum projection of a time
series. Over depths, a maximum is a standard way to see a whole object at once. Over moments it
measures no moment — the brightest value each pixel reached at any time during the recording —
and a mean of a moving object is a smear. Both produce a number, neither describes anything
that existed.

`imaging.planes_are` is `depth`, `time` or `unstated`. With `time`, a maximum or a mean
projection is refused by the manifest itself, before any file is read; a named frame is allowed,
and the result says that the measurement describes that frame and nothing about how the objects
moved. With `depth` nothing changes but the wording: the methods line names the axis, and the
measurement is identical, which a test checks.

Unstated stays the default and keeps working, because a dataset registered before this still
has to load. A run that flattens a stack without the axis stated warns, in the validator and
again in the result. Refusing those outright would break registered datasets to fix a question
that a warning puts in front of the person who can answer it.

## 134. A taxon test that removes the sampling fraction, beside the one that divides it out
(2026-12-23)

A sequencing run returns a fixed number of reads, so a count carries an unmeasured sampling
fraction. The centred log-ratio removes it by dividing each sample by its own geometric mean,
which works and makes every taxon's estimate depend on all the others: if one group gains a
large taxon, every other taxon in that group looks lost.

`taxon_test: bias_corrected` takes the other route, which is Lin and Peddada's ANCOM-BC: the
difference between the two groups' sampling fractions is one number, estimated across taxa and
subtracted from each of them. The estimate here is the median of the per-taxon differences in
log counts; the published method fits a three-component mixture for the same quantity. Both
rest on the same assumption — that most taxa did not change — and the median is the plainest
estimator of that centre. The estimate is reported, not hidden, and the run says in a warning
what was removed and what was assumed.

Measured on cohorts of 80 samples and 150 taxa where every affected taxon moves the same way,
which is the case the log-ratio handles worst:

| Taxa changed | Centred log-ratio | Bias corrected |
| --- | --- | --- |
| 30 of 150 | 26 of 27 found, 10 false | 26 of 27 found, 3 false |
| 60 of 150 | 45 of 58 found, 47 false | 50 of 58 found, 19 false |
| 110 of 150 | 29 of 107 found, 30 false | 4 of 107 found, 33 false |

Where half the affected taxa rise and half fall, the two agree and the estimated shift is near
zero, as it should be. Where most taxa change, the correction fails, and it fails by losing
real differences rather than by inventing them. Nothing in the counts can say which case a
dataset is in — that is what compositional means — so the default stays the log-ratio test, the
limitation is stated in the report, and a disagreement between the two is something for a
reader to take seriously rather than resolve by preference. The run also warns when more than
half the taxa are called, which is the one way the data can hint that the assumption is wrong.

Two groups of subjects, no covariates. A design beyond that needs the model to carry the
sampling fraction as a term rather than a single subtracted number, which is a larger change.

## 135. Subjects a person assigned are counted apart from words in the text (2026-12-23)

The term counts in a literature profile come from the titles and abstracts, so they measure the
words authors chose. MEDLINE also carries MeSH headings, which a human indexer assigned from a
controlled vocabulary: "cancer", "neoplasm" and "tumour" are one heading, and a paper about
something it never names in its abstract still carries the heading. The two measure different
things and are reported separately rather than merged.

The connector now reads every `MeshHeading` into `mesh_terms`, and those the indexer marked as
major — on the descriptor or on any of its qualifiers — into `mesh_major_terms`. Both are
ordinary optional columns of a record table, so a corpus assembled by hand can carry them too.

The share of a heading is over the records that carry any indexing, not over the corpus.
Indexing lags publication by months, so the most recent records usually have none, and a share
over the whole corpus would make every subject look like it was fading. The run says how many
records carry indexing and how recent the most recent indexed one is, which is the fact a
reader needs to judge the counts.

## 136. A study's own blanks are evidence, and the run never acts on them alone (2026-12-23)

Decision 46 added a published list of genera that laboratories have found in blank controls.
That list says which findings would need clearing; a study's own negative controls say what
this kit, these reagents and this run actually carried. `blank_value` names the value in the
group column that marks a control. Those samples are left out of every comparison and used for
one thing: judging which taxa to distrust.

Two signals, because they catch different contaminants:

- A taxon present in more of the blanks than of the samples. Fisher's exact test, one-sided,
  which is the prevalence method of Davis et al.'s decontam. It finds a contaminant that
  reached some samples and not others, and it is blind to one that reached every sample,
  because the prevalence is then equal on both sides.
- A taxon that makes up a larger share of a blank's reads than of a sample's. A blank has no
  community to dilute the kit, so a kit taxon dominates it while sitting at a fraction of a
  per cent in a real sample. This catches exactly what the prevalence test cannot.

Neither is corrected for multiplicity, on purpose. The question is not which taxa differ, it is
which findings to distrust, and a correction built to hold the false discovery rate down would
hold the suspicion down with it.

Nothing is removed. A low-biomass community really can share taxa with the kit, and deciding
which is which is a judgement about the study, not a calculation. A suspected taxon is marked
in the taxon table, listed with its numbers in a section of its own, and counted in a warning
that says how many of the run's own findings rest on reads the blanks also hold.

Measured. The generator can now plant kit contaminants (a constant share of every sample, and
everything in a blank) and the blanks to catch them with. On 60 samples, 120 taxa, 6 blanks and
5 planted contaminants, all five are found and nothing else is: the prevalence test says
nothing about any of them, p = 1.0 throughout, while the share ratio runs from 5 to 19 against
a threshold of 2. A test with a contaminant in 3 of 30 samples and all 5 blanks shows the other
arm working, at p < 0.01.

## 137. Fragment seeds were measured and left out (2026-12-23)

TM-align's third initialisation superposes on a short fragment rather than on a whole gapless
threading, and the argument for it is good: a threading is fitted with every paired residue
pulling on it, so a part that matches well can be pulled out of place by a part that does not,
while a window of twenty residues is immune to that.

It was implemented and measured, and it is not in the codebase. Over the 66 pairs of a
four-family synthetic set it improved 3 and worsened none, by at most 0.0085 TM, and took the
run from 1.1 to 2.0 seconds. On the cases built to favour it — one chain holding two folds,
compared with each fold on its own, and a chain compared with a 28-residue piece of itself —
the existing seeds already reach a TM-score of 1.000, so there was nothing left to gain.

Doubling the cost of every comparison for a thousandth of a TM-score is not a trade worth
making, and a seed that never fires is a seed that will rot. The measurement is written down
here so the next person reads it before writing the code again. What would change the answer
is a set of real chains with genuinely hard local matches, where the synthetic generator's
folds are too clean and too short to tell.

## 138. Contamination judged by DNA concentration, beside the blanks (2026-12-23)

`MicrobiomeConfig.concentration_column` turns on the other half of decontam: a taxon's share of
the reads fitted against the sample's DNA concentration before sequencing. The kit contributes a
fixed quantity of DNA to every tube, so the share it takes is that quantity divided by everything
sequenced — large where the sample brought little, small where it brought plenty. On logarithmic
axes a contaminant falls with slope -1 against the concentration and a real taxon sits flat. Both
lines are fitted with the intercept free and compared by an F ratio of their residual sums of
squares.

This answers what the blanks cannot. A contaminant that reached every sample has the same
prevalence on both sides, so Fisher's test says nothing about it (decision 136 relies on the
share of reads instead), and a study with no negative control has nothing to compare against at
all. The concentrations are a property of the samples themselves.

Davis et al. compare the same two hypotheses by a likelihood ratio on the untransformed
frequencies, so these p-values are not theirs. The departure is written in the function's
docstring and in the report, and the threshold stays with the caller. Taxa in fewer than eight
samples are scored 1.0 rather than fitted, because three points fit either line.

Measured on a cohort of 80 samples and 150 taxa with 5 planted kit taxa and concentrations from
0.5 to 50 ng/uL: 4 of the 5 found at p below 0.1, no false positives among the other 145, fitted
slopes -0.59 to -0.87. The fifth is abundant in the community as well, which flattens the line —
the method's real limit, not a bug. With the concentrations shuffled, nothing is called. A zero
concentration is refused rather than floored, because a reading of zero means below the
instrument's limit, and the limit is the honest stand-in for it.

The generator gained `measure_concentration`, which writes `dna_concentration` and makes the
kit's share follow it as mass over mass plus the sample's own. Before this the contaminant was a
flat 5 per cent of every sample, which the frequency method cannot see and should not: a
contaminant whose share does not move with the concentration is indistinguishable from biology by
this evidence.

## 139. Objects followed between frames, by a global pairing (2026-12-23)

`ImagingConfig.track_objects` measures every frame of a time series and joins the objects of
consecutive frames into tracks. The pairing is the Hungarian algorithm over the distance
between every pair of objects, with a link refused beyond `maximum_step_px`.

Global rather than greedy, because a nearest-neighbour rule decides each object on its own: it
can give one place to two objects and leave the second with nothing, and nothing later can undo
it. Minimising the total distance over the frame keeps the pairing that makes sense together,
and the per-link limit still refuses a pair that is too far apart whatever the total, so an
object leaving the field ends its track rather than being linked to a stranger across the image.

A gap is never closed and a track is never merged or split. Both of those need a decision about
what the objects are: closing a gap says the object was there and unseen, and following a merge
says two objects became one rather than one passing behind another.

The honest limit, written in the module and not worked around: when two objects pass closer to
one another than either moves between frames, swapping their identities is the cheaper pairing,
and no rule that looks only at positions can tell the swap from the truth. Keeping identities
through a crossing means predicting where each object was heading, which assumes straight-line
travel — right for a drifting bead, wrong for a cell that turns.

The loader still returns one plane per image, because that is what every other measurement
describes. The frames are read again, by `datasets.images.read_planes`, which takes the scale
from the file's own integer type exactly as the loader does, so a frame and the projected plane
are the same numbers. Tracking is the only caller, so no other run pays for the memory.

Measured on a generated series of 8 frames with 15 discs moving at a mean 4.14 pixels a frame:
15 tracks, every one starting within 3 pixels of a planted disc, mean step measured 4.18, median
straightness above 0.9. Discs that walk out of the frame end their tracks, which is the
behaviour the warning describes. The `object_tracks` figure draws the paths in the image's own
coordinates, in the image's own shape, coloured by straightness.

## 140. Interactions between the comparison and a factor (2026-12-23)

`MicrobiomeConfig.test_interactions` tests, for each factor column, whether the difference
between the compared groups is the same difference within each level of that factor. The term
is every product of a group indicator with a factor indicator, added to a model that already
holds both main effects and the covariates, through the same `added_term` machinery and the
same Freedman-Lane permutation as everything else in this engine.

Its degrees of freedom are counted as the rank the products add, not as (g-1)(l-1): a design
that is not fully crossed, which is what an unbalanced study gives, has fewer, and the textbook
formula would divide by a number the data does not support.

It is off by default and it is reported as a question of its own rather than folded into the
factor's p-value, because a significant interaction does not make the comparison wrong — it
makes it an average over groupings that disagree, and a reader needs to be told that rather
than have the two mixed into one number. The warning says exactly that.

Measured: two generated cohorts stacked as two runs, the planted effect in one of them only,
give an interaction pseudo-F of 3.09 at p 0.002 adding 3.7 per cent of the dissimilarity; the
same effect in both gives 1.07 at p 0.35. Over twelve cohorts given a meaningless batch label,
0 of 12 interactions fall below p 0.05 with a median of 0.78, so the test is conservative here
rather than optimistic, as the gradient test is.

Where an interaction passes the follow-up gate, the comparison is run again inside each level
of that factor, on those samples alone, with the false discovery rate controlled over the
levels of the follow-up together and a level holding fewer than three samples in either group
left out. That is the same test on a smaller design rather than a reinterpretation of the
first one, which is how every other follow-up in this engine works. On the cohort above it
puts the effect where it was planted: run1 pseudo-F 4.61, R squared 0.108, q 0.004, against
run2 pseudo-F 1.17, q 0.172.

## 141. Compressed compound files, decided by the bytes (2026-12-23)

A compound set may now arrive gzipped: `x.sdf.gz`, `x.csv.gz`, `x.tsv.gz`. That is how PubChem
and ChEMBL ship, and the compression says nothing about the content, so the validator strips a
`.gz` before deciding what the file is and every check that follows is the same check.

This reverses what decision 128 said: that decompression belonged to whatever fetched a file,
so a registered dataset stayed a plain file. That holds for a connector we wrote, which can
decompress as it downloads, and not for the common case of a person registering a file they
already have. Expanding it first doubles the storage and asks them to do by hand what the
reader can do as it reads.

Whether a file is compressed is decided by its first two bytes, not by its name. A registered
file is stored under a name of the registry's choosing, and both RDKit's supplier and pandas
would otherwise infer the compression from a path that no longer carries the original
extension. The SDF is decompressed as it is read rather than expanded to a temporary file,
because a public collection is larger than anything else this reads.

## 142. NIfTI volumes, read without guessing the scale (2026-12-23)

An imaging dataset may now hold `.nii` or `.nii.gz` files, read with nibabel (MIT). A NIfTI is
a volume rather than a picture, so its planes go through the same manifest projection as a
multi-page TIFF and every measurement after that is the same code.

Three places where guessing would have been easy, and what is done instead:

* **The scale.** The voxel size is used only when the header states its spatial unit. A file
  that leaves the unit unknown is far more often in millimetres than anything else, and "far
  more often" is not "known", so the run says the unit is missing and measures in pixels.
  Voxels that differ by more than one per cent across the measured plane are averaged, with a
  warning, as DICOM's pixel spacing already was.
* **The intensities.** The array is read as it is stored, and an integer file is scaled by the
  range of its own type, so two volumes of the same type stay comparable. nibabel's
  `get_fdata` would have applied the scaling slope and handed back floats whatever the file
  held, which hides that difference. A signed type is shifted onto its own range, not onto the
  data's. A floating-point file is passed through and refused by the loader if it falls
  outside 0 to 1, which tells the caller to rescale rather than letting this invent a window.
* **A fourth dimension.** Refused. Its planes are depths and moments at once, and a manifest
  says what the planes of a stack are only once, so flattening one would be a guess about
  which axis mattered. A fourth dimension of length one is a volume written clumsily and is
  read as a volume.

Nothing here de-identifies anything. A NIfTI header has a description field that converters
sometimes fill with a scanner's or a subject's identifier; it is read for nothing and never
copied into a result.

Checked on generated volumes: 0.5 millimetre voxels come back as 500 micrometres per pixel,
the planted spheres are counted exactly (8, 12, 8, 12) through a maximum projection, and a
gzipped file reads identically to the plain one.

## 143. Time to the event, and how the screen finds it

A biomarker study often asks a question an accuracy cannot answer: not "is this sample in the
group that relapsed" but "how long until relapse, and does this measurement change that". The
difficulty is the people still well when the study ends. Dropping them biases the answer, and
counting them as having had the event biases it further, so the standard methods are built:
Kaplan-Meier for the fraction still event-free, the log-rank test for a difference between
groups, Cox's proportional hazards by Newton-Raphson on Breslow's partial likelihood for the
effect of a measurement with others held fixed. They live in `nexus/engines/survival/analysis.py`
and the engine on top of them is `survival_analysis`.

The decisions worth writing down:

* **The screen is the log-rank, exactly.** Testing 30,000 features by fitting 30,000 Cox models
  is minutes of work for an answer that is a ranking. `score_screen` instead evaluates the score
  test of every feature in one pass down the sorted times, by cumulative sums, which is 20,000
  features in 0.07 seconds. The identity that makes it trustworthy is checkable: run on a column
  of ones and zeros it returns the log-rank statistic to the last digit, with tied times and
  without. It uses the hypergeometric variance the log-rank uses, which differs a little from
  Breslow's where times are tied, and the docstring says so. Only the features worth reporting
  are then fitted properly for a hazard ratio.
* **The values are brought to a log2 scale first.** A hazard per raw count is not a quantity
  anyone can read: a count of 4,000 and one of 4,001 are the same measurement. On a log2 scale
  the ratio is per doubling. The engine uses the same `to_log2` the biomarker engine does, and
  the report names the transform.
* **Confidence intervals on the log-log scale.** Greenwood's variance taken on the log of the
  log keeps the ends between 0 and 1, where a symmetric interval runs outside them near the
  extremes, which is exactly where a survival curve spends its tail.
* **Separation is flagged, not hidden.** Where every person on one side of a term had the event
  before anyone on the other, the partial likelihood keeps rising and the coefficient runs away.
  Past `SEPARATION_LIMIT` the fit is marked `separated`, reported as a floor rather than an
  estimate, and left out of the forest plot.
* **A median that is never reached is never reached.** It is reported as that, not extrapolated.
* **The curve runs to the last observation, not the last event**, and the figure marks every
  censored time. A flat tail over two people and a flat tail over two hundred are different
  pictures, and the ticks are the only thing that tells them apart.
* **The feature table stops just past the finding.** Listing a hundred rows where one passes the
  correction is mostly a list of noise, so the report shows what passes plus ten, and says so.

What this does not do: it does not test the proportional hazards assumption, so an effect that
grows or fades over time is reported as an average of itself, and the limitations say that. It
does not treat repeated samples from one subject as repeated. And a hazard ratio is not a
probability and not a prognosis, which the report repeats where someone might forget it.

Measured on generated cohorts, where a hidden risk drives the clock and one feature traces it
(`survival_hazard` and `survival_feature_amplitude` in the generator). Of 400 features the
driver is ranked first at q = 2.4e-6 and nothing else passes; the planted condition effect gives
a log-rank p of 0.0013 and a condition that does nothing gives 0.41. The measured hazard is
consistently smaller than the planted one, which is regression dilution and not a fault of the
fit: the measurement is a noisy trace of the risk, so its coefficient is pulled towards no
effect. A test records the direction of that bias rather than pretending it is absent.

## 144. Testing the proportional hazards assumption instead of stating it

Decision 143 left the assumption the whole Cox model rests on untested, with a limitation
saying so. A limitation nobody can act on is not much of a limitation, so the run now tests it:
scaled Schoenfeld residuals, Grambsch and Therneau's test, per term and over the terms
together, with `test_assumption` on by default.

A Schoenfeld residual is what a person who had the event brought beyond what the model expected
of the risk set at that moment. If one hazard ratio really describes the whole follow-up, those
residuals carry no trend in time. The test is therefore a regression of them on time, and
`proportional_hazards` in `nexus/engines/survival/analysis.py` computes

    U = sum (g_i - gbar) r_i,   S = sum (g_i - gbar)^2,
    T_j = d (V U)_j^2 / (V_jj S),   T = d U' V U / S.

Four things decided along the way:

* **The covariance is applied before the diagonal is taken.** One term's residual slope is not
  a function of that term's own score, because the terms are fitted together. The first version
  wrote `V_jj U_j^2` and came out 17 to 38 per cent low. It was caught by running an
  independent implementation on the same data, and the test that now holds the result to five
  decimal places is there because of it. A statistic nobody can check against anything is a
  statistic worth distrusting.
* **Time enters as ranks by default.** One very long follow-up should not decide the slope on
  its own. "identity" and "log" are offered, and the result records which was used, because a
  term that passes under one and fails under another is itself worth knowing.
* **The trend line in the figure is fitted in the time the test used.** Drawn against real time
  under the rank transform it bends, which looks odd until you see that the straight
  alternative would show a slope the test never measured.
* **A pass is reported as a pass, not as proof.** The wording is "nothing here says the ratios
  moved", with the reason: a 5% test sees a large change, not a small one.

Measured, on 300 people with about 250 events. An effect that reverses halfway (five times the
hazard for six months, then a quarter of it) is caught in 10 draws out of 10. An effect that
merely fades to nothing is caught in 16 of 20, which is why the test for it allows 14; at 600
people it is 20 of 20. A genuinely proportional hazard is called moving in 2 of 40 draws, at
the 5% the test claims. Each reported feature of the screen is tested on its own too, and its
p-value sits in the feature table beside its hazard ratio.

## 145. What to do when the ratio did not hold still

Decision 144 added a test that can say "this hazard ratio changed over the follow-up" and then
left the reader with that. `period_breaks` is the answer to it: cut the follow-up at stated
times and give the grouping a hazard ratio of its own in each stretch.

It is an answer rather than a repair. Nothing here makes the effect constant; it stops
reporting a number that pretends it was.

How it works, and the one piece of new machinery. `split_follow_up` turns each person into one
row per period they reached: someone followed for twenty months, with a break at six, becomes a
row from zero to six and a row from six to twenty. The event belongs to the row it happened in;
the others are censored at their period's end. For that to be a model and not a duplication,
the partial likelihood needed an **entry time**: a row is in the risk set at a time only while
that time is after its own entry. `_partial` and `cox` now take one, which also makes left
truncation possible elsewhere, though nothing uses it for that yet.

The invariant that proves the machinery is in the tests: splitting with no break at all and
fitting on the split rows gives back the ordinary fit to nine decimal places, and a split keeps
every event once and every day of follow-up exactly.

Decisions inside it:

* **Only the grouping is split.** Covariates keep one coefficient across the whole follow-up.
  The question asked is about this term, and splitting everything would multiply the parameters
  without being asked to.
* **Two groups only.** A ratio per period is a ratio between two things.
* **The reported test is of whether the periods differ at all**, by a Wald test on their
  differences from the first. It is not a test of whether these are the right breaks, and the
  report says so, because choosing a break by looking at the residuals and then testing the
  same data is circular.
* **A break past the longest follow-up is refused**, and a period holding fewer than five
  events earns a warning, because a ratio from four events is an interval with a point in it.

Measured. Planted five times the hazard for six months and a quarter of it afterwards: the
single ratio comes out near 3 and describes neither stretch, while the periods recover about 5
and about 0.3, differing at p below 0.01 in five draws out of five. On a genuinely constant
effect of 2.23 the two periods give 2.39 and 2.04 and the difference test says 0.52.

## 146. Two samples from one person are not two people

The survival engine fitted every row as though it were a separate person. Several samples from
one patient is the ordinary shape of an expression study, and the manifest has named the
subject column since the beginning, so this was a correctness gap rather than a missing
feature: a study of 100 people with 4 samples each was being reported with the certainty of 400.

What it does now. Where the dataset names a subject column (or the run does, with
`subject_column`) and samples repeat, the hazard intervals use Lin and Wei's robust variance
with each person's score residuals added together before they are squared. `score_residuals`
gives each person their whole contribution to the gradient — what they brought when they
failed, less their expected share of every failure they were at risk for — and
`robust_covariance` groups and sandwiches them.

Two things it does **not** fix, which the run says plainly in a warning and in the methods:
the Kaplan-Meier curves and the log-rank test still treat each sample as a person, and so does
the feature screen, so those p-values are narrower than the data earns. Correcting the screen
would mean a robust fit per feature, which is minutes rather than a tenth of a second, and
correcting the curves needs a different estimator rather than a different variance. Reporting
an uncorrected number and saying so is better than quietly correcting half of it.

The generator was wrong in the matching way and is fixed here: it drew a survival time per
sample, so three samples from one person were three independent fates. A person now has one
outcome however many samples they gave, which is both how studies work and what makes the
correction testable.

Measured over twelve cohorts of 100 people with 4 samples each. The estimate's spread between
cohorts — what a standard error is supposed to describe — is 0.063. The ordinary error claims
0.037, so its intervals cover the truth 78 per cent of the time while claiming 95. Grouped by
person it claims 0.058 and covers 92. With one sample per person the correction changes the
interval by 2 per cent, which is the control that says it is not simply widening everything.

Checked against lifelines with `cluster_col`: 0.08092 against our 0.08092.

## 147. A competing death is not a censored observation

Censoring means the study stopped watching someone who was still on their way to the event.
A patient who died of something else is not on their way to relapsing, and reading them as
censored says they are. One minus a Kaplan-Meier curve therefore overstates how many reach the
event, and the more competing deaths there are, the further out it goes.

`competing_values` names the values of the event column that are a different kind of event.
With them, `cumulative_incidence` computes the Aalen-Johansen estimate for every cause:

    F_c(t) = sum over event times u <= t of S(u-) * (events of cause c at u) / (at risk at u)

where S is the plain Kaplan-Meier over events of every kind. The property that makes these
numbers usable is that every cause's incidence plus the event-free share adds to one at every
time, which one minus a survival curve does not.

Decided along the way:

* **The curves and the log-rank test are left as they were**, treating a competing event as
  censoring, and the run says so in a warning that quotes the size of the overstatement. The
  alternative would be to silently change what the curve means. The cumulative incidence is
  offered as the number to quote, with both drawn on one figure so the gap is visible.
* **No Fine-Gray model.** A subdistribution hazard is the natural companion and is not built;
  nothing here regresses on a cumulative incidence. A hazard ratio from the ordinary model,
  with competing events as censoring, is a cause-specific hazard ratio, which is a legitimate
  quantity answering a different question from the incidence. Saying which is which matters
  more than having both.
* **The event of interest must be named.** With more than one kind of event, "the event" is
  not something to infer.

Measured on 600 people with relapse drawn at a rate of 0.08 and death from another cause at
0.12. The share who relapse first is 0.08/0.20 = 0.40 by construction, and the estimate gives
0.38. One minus the survival curve says 0.32 at five months against the true 0.25, 0.52 at ten
against 0.33, and by twenty months it has run to 1.00 against 0.38. With the competing deaths
removed the estimate is one minus the Kaplan-Meier curve to twelve decimal places, which is the
check that it is the same arithmetic where the two agree.

## 148. A scanner writes one file per slice, so order them by where they sit

A CT or MR study does not arrive as one file. The scanner writes one file per slice, several
hundred of them in a directory, and until now NEXUS registered each as its own image: two
hundred separate measurements of two hundred thin sections, with nothing to say they were cut
from one body. `DatasetManifest.imaging.dicom_series` now says to read the files of one series
as one volume, which then flattens through the same projection as any other stack (decision
50): `single_plane` refuses it, `maximum` and `mean` flatten it, `plane` takes one slice.

The order is the whole problem. A directory listing puts `slice10.dcm` before `slice9.dcm`, and
the names a hospital's export writes are not promised to be in any order at all. So the slices
are sorted by where they say they sit: `ImagePositionPatient` projected onto the normal of the
plane that `ImageOrientationPatient` describes. That projection is also the distance between
neighbouring slices, so the spacing is measured from the files rather than taken on trust from
`SliceThickness`, and an uneven stack says so instead of reporting a mean that nothing supports.
Where the files give no position, the scanner's own `InstanceNumber` is used; where they give
neither, the file names are, and the run warns that the order may not be the order of the body.
Whichever was used is stated in the notice, because a reader who cannot tell which it was cannot
tell whether the volume is upside down.

Two series in one directory stay two images: the files are grouped by `SeriesInstanceUID`,
which names a machine's acquisition and not a person, and is for that reason not among the
elements decision 44 refuses. Slices of different sizes are refused rather than padded, and a
multi-frame file cannot also be a slice of a series. The volume is named after its first slice
in stacking order, so a metadata row still joins to it by a file name the dataset holds.

The spacing is reported and then not used: every measurement the morphometry engine makes is
in the plane, on the flattened image. Stating it is the point — a reader who sees "1.5 mm
apart" knows that no measurement along the stack was made, where silence would have let them
assume one was.

## 149. A series of volumes is read one moment at a time, and says which one

Decision 142 refused a four-dimensional NIfTI file outright: its planes are depths and moments
at once, a manifest says what the planes of a stack are only once, and flattening across both
axes would have been a guess about which mattered. The refusal was right and the dead end was
not, because a functional scan or a time course is written exactly that way.
`imaging.time_index` now names which moment to measure. The file then reduces to one volume,
which flattens by the ordinary projection like any other stack, and the run states how many
moments the file held, how far apart they were where the header gives a unit for its fourth
axis, and which one was measured.

The other moments are not averaged in. A mean over moments is a measurement of no moment, as
decision 50 already says for a stack whose planes are moments, and the engine has no model that
follows a measurement through time: the object tracking added for live imaging follows objects
within one file, not one object across volumes. Taking one moment and saying so is the honest
reading; it does not pretend the series was used.

Finding this out also fixed something older. `load_images` raised on the reader's errors and
threw its warnings away, so a run never mentioned a pixel size the file did not state, voxels
that were not square, or a page that was read in a particular order — the dataset check knew,
and the result did not. It now takes a list to append them to, and the imaging engine starts
its warnings with them. The pixel checks that call it for the pixels alone still pass nothing
and still ignore them.

## 150. What the reading noticed belongs in the run, not only in the registration

Every loader followed the same shape: run the dataset check, raise on its errors, return the
data, and drop its warnings on the floor. The warnings were kept where the dataset was
registered and nowhere else, so a run never said that no pixel size was stated, that voxels
were not square, that two sequences repeat each other under different names, that compounds
collapsed onto one skeleton after standardisation, or which order a series of slices was
stacked in. A reader of the report could not tell whether nothing was noticed or whether
nothing was passed on.

Each of the seven loaders now takes an optional list to append its warnings to, and every
engine starts its own warnings with them. The parameter is optional because the dataset checks
have callers who want the data and nothing else — the pixel tests, for one — and because a
required one would have been a change at every call site for no gain. The rule is the same as
decision 13's for provenance: whatever the run knew about the data goes in the result where
the person reading it will see it, not in a place they would have to think to look.

## 151. The tree is drawn, not only written out

A run with average linkage built a tree over every pair of compounds and reported it as a
Newick string. That string is read by any phylogenetics viewer and by nobody reading the
report, so the one clustering here that knows how far apart two clusters are was the one with
no picture. It is drawn now, as the usual dendrogram: distance across, compounds down the side,
and each join at the distance where the two groups below it came together.

The figure is built from the joins the result already carried, not from the Newick string:
parsing back out of a format written for export would be a second place for the tree to be
wrong. The leaves are ordered by walking the tree depth first, which is what keeps the arms
from crossing, and the walk uses an explicit stack because a chain of a few thousand compounds
is a few thousand deep and Python's own stack would end before the tree did. The cut is drawn
as a dashed line, which needed one new field on the result — the tree was cut at one minus the
similarity threshold and never said so — and a compound that no cluster of more than itself
holds is drawn in the muted colour, because on a tree the singletons are the ones a reader
looks for first.

Rendering it found four faults that reading the specification would not have. A layered figure
cannot declare the same zoom twice, so the selection belongs to one layer. A layered figure
merges its axes, and a layer that leaves the axis out, or sets it to None, wins that merge: the
leaf names vanished until every layer stated the same axis. Vega thins labels that would
collide, so an axis of twenty compounds named four of them until `labelOverlap` was turned off.
And a figure built for a panel's width draws at a couple of hundred pixels when it is exported,
which is what the export's own width is for. No figure here is finished until it has been
drawn and looked at.

Two limits: above forty-five leaves the names are dropped and the tooltip carries them, and
above three hundred nothing is drawn, because the arms would be thinner than a pixel and the
picture would be a smear that still took a megabyte to send.

## 152. Two factors can be crossed with each other, not only with the comparison

Decision 140 crossed each factor with the grouping being compared: does the case-control
difference look the same inside every sequencing run? What it could not ask is whether two
factors act on the community independently of each other — whether a diet's effect is the same
on both sites — because neither factor is the comparison and the question is not about the
comparison at all. `cross_factors` now names pairs, written `first*second`, and tests the
products of their two designs for what they add to a model that already holds the comparison,
the covariates and both factors on their own. A significant crossing therefore cannot be
either factor's own effect arriving late.

Both names have to be factor columns, so that each one's own effect is reported beside the
crossing and a reader is never shown an interaction without the main effects it sits on. The
degrees of freedom are counted by the rank the products add, not by (a-1)(b-1): a design with
an empty cell, or one partly confounded with the comparison, adds fewer than the formula says.
Two factors that vary together — every north sample a fibre sample — are refused rather than
tested, because there is no combination left to compare and the term would be the factors
themselves under another name. The result states how many of the combinations hold a sample
and how small the smallest is, which is what tells a reader whether to believe the p-value.

Measured on generated cohorts of 96 samples, 120 taxa, with ten taxa raised threefold by
fibre. Raised in the north only: the crossing found it in 3 of 3 cohorts, p = 0.001 each,
share 0.019 to 0.029. Raised on both sites: 0 of 3, p = 0.32 to 0.66, while the diet's own
effect was found every time and explained more (0.067 to 0.071) than it did when only half the
fibre samples moved (0.025). With nothing planted on either factor the crossing claimed an
interaction in 1 of 20 cohorts at the 0.05 level, which is the rate the test promises.

The dashboard showed neither the factors nor the crossings, having never had a table for them.
It has one now, with each factor's own share and interaction beside the pairs.

## 153. The spread can be measured on the axes no real space holds

Bray-Curtis is not a Euclidean distance. Lay a set of Bray-Curtis dissimilarities out in
principal coordinates and some of the eigenvalues come out negative, which is not an error in
the arithmetic: those directions are imaginary, and the dissimilarity genuinely does not fit in
a real space. The dispersion test measured each sample's distance to its group's centre over
the positive axes alone and said so in its docstring, which left part of the dissimilarity out
of the only measurement of spread the engine makes.

`dispersion_space: with_negative` measures it over both, as Anderson (2006) defines the
distance: the squared length along the real axes less the squared length along the imaginary
ones, and the root of the absolute value of what that leaves. The absolute value is hers too,
for the samples where the imaginary part is the larger of the two.

It is checked against Gower's identity — the squared distance from a sample to its group's
centroid is the mean of its squared dissimilarities to that group less half the group's mean
squared dissimilarity — which uses the dissimilarities directly and no eigenvectors at all.
The two agree to nine decimal places on Bray-Curtis dissimilarities over forty samples, and on
a Euclidean distance matrix, where nothing is imaginary, the two settings give the same
statistic to machine precision and a negative share of exactly zero.

The default stays on the positive axes. The difference is a property of the dissimilarity
rather than of the data, every earlier run of this engine reported the positive-axis
measurement, and silently changing what a number means is worse than offering the other one.
What changes by default is that the result now states the share of the dissimilarity the
negative axes hold and which axes were used, so a reader can tell whether the choice mattered.

How much it matters, measured over forty cohorts of forty samples with one group noisier than
the other: the negative share was 0.057 of the dissimilarity at the median and never above
0.064; the F statistic moved by anything from a hundredth to twenty-four times; and the verdict
at the 0.05 level was the same in all forty. So it changes the statistic much more often than
it changes the answer, which is the argument both for offering it and for not making it the
default.

## 154. A taxon's name carries its lineage, and a table can be summed to a rank

A taxon table names its columns with whatever the pipeline wrote there, and for 16S work that
is usually a lineage: `sk__Bacteria;p__Firmicutes;f__Lactobacillaceae;g__Lactobacillus`. The
engine treated those as opaque strings, so a run compared species-level entries that a reader
would have wanted summed to genus, and the genus a finding belongs to was something they had
to read off the name themselves. `nexus/datasets/taxonomy.py` reads the lineage, and
`aggregate_rank` sums the table to one rank before anything is measured.

Three conventions are read as one thing, because which a table uses is a property of the
pipeline and not of the biology: Greengenes' `k__`, SILVA's `D_0__` through `D_6__`, and
MGnify's `sk__` for a superkingdom. A level whose name says the reference could not place the
taxon — empty, `unclassified`, `uncultured` — is read as no name at that rank, which is what
it means.

What to do with a taxon the reference did not name at the rank asked for decided the shape of
the rest. Dropping it would throw away reads that were really sequenced. Pooling every unnamed
taxon into one "unassigned" column would invent a group made of whatever the reference happened
not to name, which is not a taxon and does not behave like one: it would rise and fall with the
reference's coverage rather than with the biology. So each is summed with the others that share
its deepest named ancestor **above the rank asked for**, under a name that says as much:
`unplaced Lachnospiraceae (genus)`. A name below the rank is not an ancestor and cannot stand
in for one — a species under no genus is common in a patchy reference, and grouping by it would
produce a group of one under a heading that reads like a genus.

A table whose names are not lineages is refused rather than half-summed, because a table where
some columns are genera and the rest are whatever they were is not a measurement at any rank.
Nothing is checked against a reference: a misspelled or outdated genus stays as it is, and
saying so is cheaper than pretending to a check this has no reference to make.

The run states what the summing did — how many taxa became how many groups, how many carried
no name at the rank, how many reads those held and what they were summed into — because every
number below it is a measurement of the groups and not of the taxa the table held.

## 155. The pixels are asked whether anything was written on them

A DICOM file carries a `BurnedInAnnotation` element that is supposed to say whether a name, a
date or an operator's note was drawn into the pixels. Decision 44 refuses a file that admits
to one. What that cannot catch is the file that does not: the element is written by the
machine or by whatever exported the study, and a file carrying an identifier in its pixels and
`NO` in its header is exactly the file a check of the header alone passes. So the pixels are
now asked directly, and a clinical image whose pixels look written on is refused whatever its
header says.

`nexus/datasets/burnin.py` does not read text and never says what the text says: no optical
character recognition, no model, nothing sent anywhere. It looks for the shape of a line of
writing — several marks of a like height standing on one baseline, close together, at an
extreme of the intensity range — and says how many and where. Three rules carry the weight,
and each was added because a measurement showed the detector failing without it: the marks
must nearly touch, because a row of round objects at a similar height is otherwise writing;
most of them must be hollow rather than solid, because a disc fills four fifths of its box and
a letter half of it; and five must agree on one baseline, because an identifier is longer than
four characters and a chance row of specks is not.

Measured. An overlay at 18 pixels was found in 40 of 40 pictures, in every corner, light on
dark and dark on light. Nothing was claimed in 40 pictures carrying blobs, speckle and a
bright rim, nor in the project's own generated microscope images, nor in a regular grid of
small blocks, which is the shape most like writing that is not writing. Below that size it
degrades honestly: 15 of 20 at 14 pixels, 11 of 20 at 12, none at or below 10, because a glyph
that small breaks into strokes a speckle cannot be told from. A quiet answer is therefore not
proof that an image carries nothing, and the tests say so where a reader will find it.

A microscope image is warned about rather than refused. The thing usually written on one is a
scale bar's label, which identifies nobody — but it is still measured as part of the image,
and an overlay at an extreme of the range is bright objects to a segmentation, which is worth
saying either way.

The check costs about 85 ms a megapixel, which at the dataset's 256-megapixel cap is the
slowest thing in reading a large gallery. That is the price of not taking a header's word
for it.

## 156. More than three channels are channels, not a stack

A microscope with five detectors writes five planes, and until now NEXUS read them as a stack:
something to be flattened by a projection, the way depths are. That is wrong in a way that is
easy to miss, because it produces a number. A maximum over two stains is neither stain, and a
mean of five is a colour nobody recorded.

`planes_are: channel` says what the planes are, and they are then read as the channels of one
image: the plane everything is measured on is their mean, as it already was for RGB, and each
channel is kept and measured on its own. `channel_names` says what each holds — DAPI, GFP,
Cy5 — so the report names them rather than numbering them, and `segmentation_channel` now
reaches up to sixteen instead of stopping at an RGB image's four.

Two refusals come with it. A projection over channels is refused at the manifest, with the
reason in the message rather than a code to look up. And more than sixteen planes called
channels is refused at the file, because that is a depth or a time series mislabelled: a real
spectral instrument has more, and reading one is not something this pretends to do.

Checked on generated five-channel images holding the same nine objects at falling brightness,
with the fifth channel empty: nine objects found in each image, the enrichment falling with
the planted brightness across the channels, and exactly 1.0 in the channel where nothing was
planted.

## 157. The images are read one at a time, not all at once

A gallery was read into a list and measured from it, so a run held every image's pixels at
once even though it looked at one image at a time. That is what the 256-million-pixel cap on
a whole dataset was for: without it a valid manifest could ask for a hundred gigabytes, and
with it a dataset is limited by a number that has nothing to do with the work being done.

The reader is now a walk that yields one `SampleImage` at a time and gathers what a check of
the whole set needs — sizes, bit depths, scales, which images are saturated — as a few bytes
an image while they pass. Three readers sit on it. `stream_images` hands each image over and
keeps none, and is what the imaging engine uses. `validate_images` keeps none either and is
what registration uses, because registration asks whether the files are usable and not for
their pixels. `load_images` still returns the list, for a caller that wants to compare the
images rather than measure them in turn, and it alone is bounded by the pixels of the whole
dataset.

The engine keeps a `_Seen` record of each image — its name, how many planes it held, its
scale and its metadata — because the warnings, the group comparison and the tracking step
all need to know about an image after its pixels are gone. Two things changed order as a
result. How many channels the widest image holds is not known until the last image has been
read, so the per-channel background is grown as channels appear. And how many images each
group holds can only be counted at the end, so whether the metadata has the group column at
all is now answered on the first image, which is where a misspelt column is caught.

An error that only the whole set can show, such as a metadata row with no image, still comes
after the last image has been handed over. A streaming reader has measured everything by
then; the run fails all the same, which is what the error is for. An error about one image —
a blank one, a clinical image with writing burned into it — is raised while that image is
still the one in hand.

Measured on this machine. Forty images of 1024x1024 took 929 MiB at peak before and 624 MiB
after, against 583 MiB for the imports alone: the run's own working space fell from 346 MiB
to 41 MiB for 320 MiB of pixels. Seventy images of 2048x2048 — 294 million pixels, 2.2 GiB
as 8-byte floats — are refused outright by the previous code, which had already grown to
2,207 MiB before saying so; they now run in 592 MiB and find 58,037 objects in 145 seconds.
The result is unchanged: the same gallery through both versions gives the same 89,761 bytes
of result JSON, byte for byte, groups and comparisons and per-channel enrichment included.

What this does not do is tile a single image. An image larger than memory is still refused at
64 million pixels, because segmenting one in tiles means stitching objects across the seams,
and a count that double-counts an object on a seam is worse than a refusal.

## 158. Three conditions in the same subjects are one test, not three comparisons

A paired design compared exactly two conditions, and more than two were refused because the
within-subject t-test is the wrong test for them. A crossover with three arms, or a study
that reads the same people at four visits, is an ordinary design and had no path here at all.

The test for it is the one-way repeated-measures analysis of variance: each subject's own
level is taken out of the error rather than left in it, and what is left between the
conditions is weighed against it. `repeated_measures` in the microbiome analysis does every
taxon at once, and the engine uses it wherever the design is paired and more than two
conditions are named. The two named conditions are still described side by side, exactly as
the between-subjects one-way test does, so the table keeps its means and its effect size and
only the p-value becomes the question the design asks.

That F assumes sphericity — that the difference between any two conditions varies as much as
between any other two — and a taxon has no reason to obey it. So the Greenhouse-Geisser
epsilon is measured for each taxon from its own covariance between the conditions and the
degrees of freedom are multiplied by it before the p-value is read. `TaxonDifference` and
`DiversityComparison` carry the epsilon so a reader can see how far from sphericity the taxon
was and how much was given up for it.

Measured over 20,000 columns of pure noise at twelve subjects and four conditions. Where
sphericity holds, the plain test calls 5.0% at the 0.05 line, exactly as it should, and the
corrected one calls 3.6%: that is the price. Where the conditions' spreads are 0.4, 1.0, 2.5
and 1.5, the plain test calls 7.8% and the corrected one 4.7%. The correction is applied
always rather than after a sphericity test, because deciding to correct on the same data
makes the second test conditional on the first and nothing here reports a p-value whose
meaning depends on an untold choice.

The follow-ups follow the design too. `pairwise(..., within_subject=True)` compares each
pair of conditions with the paired test, and the diversity follow-up does the same. The
pairwise separation needed a fix rather than an extension: it was passing the subjects as
blocks without saying the permutation is within them, which hands every subject a single
label it does not have, and all six pairs of a four-visit run came out at q 0.004 whether
anything was planted in them or not. That path was unreachable before, because a paired
design over more than two conditions was refused.

The generator grew `crossover_conditions`, which reads each subject in that many conditions
and applies the planted change in the last of them alone, so which pairs differ is known and
not only that some pair does. Over three cohorts of thirty subjects at four visits, 28 of the
30 planted taxa are found, 119 of 125 significant pairs involve the changed visit, and three
null cohorts call nothing at all. The three separations involving the changed visit come out
at q 0.004 and the other three above 0.8.

What is still not here: nothing uses the order the conditions were measured in, so a trend
over time and a difference between treatments look the same to this, and a carry-over from
one condition into the next is not modelled. Both are written in the limitations, because a
crossover whose periods are not independent is a real study design and this is not the test
for it.

## 159. A file that holds channels and depths names both axes, or is refused

A stack whose planes are channels was read as channels, and a stack whose planes are depths was
flattened by the projection, but a microscope usually writes both at once: four channels, each
a dozen planes deep, in one file of forty-eight planes. There is nothing in the pixels that
says which axis is which, or which runs first. Four channels three deep and three channels
four deep are the same forty-eight planes in the same order, and a file written channel by
channel is indistinguishable from one written depth by depth.

So the manifest says. `imaging.depths_per_channel` states how deep each channel is, and
`imaging.plane_order` says whether the planes run channel by channel or depth by depth. The
channel count is then what divides into the planes, and a number of planes that does not
divide is refused by name rather than read as something plausible. With both axes named the
projection applies over the depths of each channel, which is what it means for a depth stack,
and the channels stay channels, which is what decision 156 settled. So a maximum projection of
such a file gives one plane per channel, each the brightest of its own depths, and no channel
is ever mixed with another.

`plane_order` is read only with `depths_per_channel` and ignored without it. An earlier version
refused the combination, which broke every manifest that is written out and read back again,
because a dump carries every field whether it means anything or not. That cost a whole test
run to find: 44 failures, none of them about channels.

Checked on a generated file of four channels three planes deep, holding as many objects as the
channel's own index, each object on one depth only. Read either way round the channels hold 0,
1, 2 and 3 objects, and the engine finds the three in the last channel. Read with the order
stated wrongly, the same file gives 2, 1, 2 and 1 — which is the argument for stating it. Asked
for depth 0 alone with the plane projection, the channels hold 0, 1, 1 and 1, which is where
those objects were planted.

## 160. Bleed-through is unmixed from a measured matrix, never from a guess

Two stains whose emission overlaps are recorded partly in each other's channel, so a stain
measured in the channel it was recorded in is measured together with whatever else leaked into
it. The arithmetic that separates them is not in dispute: what each detector records is a fixed
mixture of what is there, measured once on single-stain controls, and the true signal is the
solution of that system at every pixel.

`ImagingConfig.bleed_matrix` states that mixture: row i, column j is the share of channel j's
signal that appears in channel i, and the diagonal is 1. Nothing here measures it. A matrix
guessed from the images themselves would move signal between channels for no reason, and the
only honest guard against that is what a wrong matrix visibly does: on images with no bleed at
all, a matrix claiming thirty per cent takes the stain channel's object mean from 0.064 to
0.033 and leaves 3.7% of the pixels negative, which the run reports. A share above a half is
refused outright, because that is not bleed-through but the wrong channel being called the
stain.

Negative solutions are clipped to zero and counted. They happen where there is nothing to
unmix, in the background, and a large share of them is the sign that the matrix claims more
bleed than the images hold.

Exposure and gain are the other half of the same problem and need no model at all. Both
multiply what the detector reports without changing what is in the sample, so an intensity is
comparable between two images only where both match. They are read from `exposure_ms` and
`gain` metadata columns, reported per image, and divided out when `normalise_exposure` is set,
which states the result at 100 ms and gain 1 — a convention that keeps the numbers near the
range a reader expects and means nothing in itself. Without the flag a run that holds several
settings says so; where the compared groups have no setting in common it says something
stronger, because a difference in intensity between them is then a difference in how they were
photographed. Normalising with an image that states neither column is refused rather than
applied to some images and not others.

Focus, noise and saturation stay measured on what the detector wrote, before either correction,
because they describe the acquisition rather than the sample. A saturated pixel cannot be put
back on another image's footing by arithmetic, which is also why the generated images used to
check this were made dark enough that four times the exposure still does not clip.

Measured on two-channel images holding nine shapes, three of them stained. With thirty per cent
of the shape channel planted in the stain channel, the stain's enrichment inside the objects
reads 5.64; unmixed it reads 4.00, which is the planted truth to two decimals, with the object
mean at 0.064 against a background of 0.016 and the bleeding channel itself untouched. Four
images recorded at 50 and 200 ms and gains of 1 and 2 differ in mean object intensity by 71.5%
of their own mean; divided by their settings they agree to the third decimal, and the object
counts do not move, because Otsu's threshold does not care about a scale factor.

## 161. A bleed matrix is measured from single-stain controls, by a command, not by an engine

Decision 160 corrects channel bleed from a matrix a run states, and said plainly that nothing
measured the matrix. Stating it is the right shape for a run — the same matrix applies to every
image taken on that microscope setting — but a number nobody measured is a guess, and a guess in
that position quietly moves every intensity the run reports. The only honest source is a
single-stain control: a sample carrying one channel's stain and no other, photographed through
every channel. Whatever a detector reads there that is not its own stain is what it records of
that stain.

`nexus measure-bleed DIR` reads such a set as an ordinary registered imaging dataset and prints
the matrix, with the readings behind it and a line of JSON to paste into a run's `bleed_matrix`.
It is a command rather than a seventh engine kind for two reasons. A matrix is a few numbers
about an instrument, not a result about biology, so it has no report, no figure and nothing to
compare between groups; and a person has to see it and decide it is reasonable before a run
leans on it, which pasting makes explicit and a stored result would hide.

Each control is segmented in its own stained channel, and every channel is averaged inside those
objects with that channel's own background taken off, because what matters is the signal the
stain adds, not the offset the camera adds. The column for a channel is those means divided by
the stained channel's own, which is the definition of the share. Controls for one channel are
averaged after each is turned into its own column, so a dim control counts as much as a bright
one. A share under 0.5% is reported as zero: at that size it is noise, and correcting it moves
nothing but rounding.

What it refuses matters more than what it reports. A channel with no usable control is refused
rather than left at the identity, since an unmeasured column is exactly the claim this decision
exists to avoid. A control less than 1.5 times brighter inside its objects than outside them has
not stained anything, so it is left out and said so, and if that leaves a channel without a
control the whole measurement is refused. A share over the 0.5 the configuration accepts is
reported with a note that the two channels are not telling the stains apart — a matrix is not the
fix for the wrong filter.

Measured on generated three-channel controls recorded through a planted matrix with shares 0.08,
0.30, 0.05 and 0.12: read back as 0.080, 0.300, 0.050 and 0.120, and with Gaussian noise at one
per cent of full scale as 0.077, 0.300, 0.050 and 0.118. The matrix measured from two-channel
controls, handed to a run over separate study images recorded through the same bleed, brings the
stain channel's object mean from 0.124 to 0.064, which is the planted truth — the same place
decision 160's hand-written matrix landed.

## 162. Uneven illumination is divided out by a photographed flat field, not estimated from the samples

A microscope lights its field unevenly: the middle is brighter than the corners, often by tens
of per cent. That gradient multiplies whatever is in the sample, so the same object reads
brighter in the middle of one image than at the edge of another, and any intensity compared
between two positions is partly a statement about the lamp.

`flatten_background` already removes a gradient with a white top hat, and it is the wrong tool
for this. A top hat subtracts a local background, which is enough to find objects on an uneven
background and no help at all in measuring their brightness: what it leaves behind is not
proportional to what was there. Illumination is a gain, so it is divided out, not subtracted.

The gain has to be measured. An imaging dataset may now carry one `flat_field` file — a
photograph of the illumination with an even specimen in the way — and one `dark_field`, the
detector read with the light off. Neither is a sample: neither is segmented, measured or
grouped, and registration counts the gallery without them. A dark field alone is refused,
because what a pixel reads of nothing is only usable as part of a division.

The correction is `(image - dark) / (flat - dark)`, with the gain field normalised to a mean of
one per channel. Normalising is what keeps this composable: the correction changes how
brightness is spread across the field and not the overall level, so the exposure normalisation
and the bleed matrix (decision 160) still measure what they measured before, and a corrected
intensity is still comparable with an uncorrected one from the same instrument. It runs first in
the loop, before unmixing and before the exposure, because illumination acts at the moment the
light reaches the detector; focus, noise and saturation are still measured on what the detector
wrote.

A field is refused where it cannot do the job: photographed at another size, holding a number of
channels that is neither one nor the gallery's own (illumination differs between wavelengths, so
one plane cannot stand for three), averaging zero or less after the dark field comes off, or
dipping below a thousandth of its own mean anywhere in the field — dividing by that multiplies
those pixels' read noise into every image. A field that varies by less than 2% is accepted and
reported as already even, since dividing by it adds its own noise and little else.

Nothing estimates a field from the gallery itself. The usual estimate — the per-pixel median or
mean over many images — assumes objects are sparse and placed at random, which the run cannot
check, and when it is wrong the estimate carries the objects' own shadow into every corrected
image. Worse, it is exactly the kind of number that looks measured and is not. That remains
unbuilt on purpose, and the limitation now says which corrections a run actually applied.

Measured on generated images where nine identical discs sit at nine positions in a field whose
brightness falls from the middle to the corners (the gain spans 1.12 of its own mean between the
1st and 99th percentiles): the same disc reads between 0.303 and 0.487, a spread of 49.6% of the
mean, and after division 0.349 everywhere — 0.0%, with the object count unchanged at nine in
every image. With and without a dark field both come out level; a field that reads nearly zero
in the corners is refused; three channels are each corrected by their own plane.

## 163. Two figures that say whether a run needed a flat field, and what the field looked like

Decision 162 divides out uneven illumination where a dataset carries a flat field. That leaves
the question a reader actually has: did this instrument need one, and does the correction look
like the lamp or like the sample? Both are picture questions, so they are answered with pictures.

`field_position` draws every object at its distance from the middle of its own frame, as a share
of that frame's half-diagonal, against its mean intensity, with a least-squares line through
them. A flat cloud is an evenly lit instrument, or a corrected run; a slope is the lamp. The
distance is normalised by the frame so that images of different sizes can be drawn together, and
the figure is built from the objects the result already carries, so it costs nothing to store
and describes the intensities as reported — after the correction where one was applied, and
before it where none was.

The subtitle quotes the change the fitted line makes over the span of objects actually drawn,
not over the whole field: a line fitted to objects reaching two thirds of the way out says
nothing about the corner, and quoting it to the corner would be extrapolation dressed as a
measurement. It also quotes that change as a share of the mean intensity beside the correlation,
because a correlation alone misleads here. After a correction the residual spread is tiny and
still correlates, so a run can read +0.58 and mean a change of 0.0%.

`illumination_field` draws the gain itself as a grid of 24 by 24 block means, normalised to a
mean of one. A field is millions of numbers and a result is not where they belong, so the result
carries the blocks and the subtitle says so — and says that every image was divided by the full
field and not by these blocks. Nothing is lost by summarising, because the field is a file of
the dataset, which is the access to the underlying data that a sampled figure owes its reader.
Only the channel the objects were found in is drawn, since the others differ and the figure
names which one it shows.

Measured on the images of decision 162: uncorrected, the fitted line falls by 52.3% of the mean
intensity between the nearest object and the furthest, at a correlation of -0.92; corrected, by
0.0%. The field picture shows the planted radial falloff, spanning 121% of its own mean between
the dimmest and the brightest block.

Three faults found by rendering the figures and looking at them, as every figure in this project
has been: a layered specification may declare its zoom on one layer only (two layers with the
same parameter name are two signals of that name, which Vega refuses); a heatmap with no axes
needs its own bottom padding, or the last row of blocks reads as a row cut off; and the
correlation sentence above, which was accurate and misleading at once.

## 164. A covariate that changes is rows of one person, not one row with its latest value

A covariate measured more than once per person — a treatment started partway through, a marker
followed over the study — cannot be fitted as one number. Giving a person one row carrying the
value they ended on lets that value explain events that happened before it existed, which is
the oldest trap in survival analysis and reliably manufactures an effect, or hides one.

`counting_process` turns the measurements into rows: each one is at risk from the moment it was
taken until the next measurement of that person, or until their follow-up ends. The event
belongs to the last row and every earlier row is censored at its own end, so nobody is counted
twice and no day of follow-up is lost — both of which are asserted in the tests rather than
argued for here. The partial likelihood already took an entry time (decision 145), so this is
rows and bookkeeping and no new estimator.

A run names `time_varying_covariates` and the `measurement_time_column` that says when each
sample was measured, on the same clock as the time column. It needs a subject column, because
the rows of one person have to be joined before they can be put on a clock, and it refuses a
person whose rows disagree about the outcome: one person is followed once, however many times
they were measured. Measurements taken after a person's follow-up ended are dropped and counted,
because nothing can be at risk under them.

The assumption this cannot check is stated in every run that uses it: a value measured at a
moment is held at that value until the next measurement, so a covariate that truly drifted is
read as a step. The limitation added beside it is the one that matters more: if the covariate is
itself an early sign of the event — a treatment started because someone was deteriorating — the
ratio reads the sign and not a cause, and no arithmetic here can separate those.

Measured on planted data where half of 400 people become exposed at a moment of their own and
the hazard multiplies by 3 from then on: over twenty cohorts the median estimate is 3.03, the
range 2.09 to 4.22, and the 95% interval covers the truth in 17. The same data with each person
held at the value they ended on gives 1.03 to 1.20 — no effect at all, which is the point of the
rows. Through the engine, with the generator's new `survival_switch_hazard` planting the same
3-fold switch in 300 people measured four times each, three cohorts read 2.62, 2.28 and 2.89,
every interval covering the truth.

## 165. Fine and Gray's model, with intervals from resampling people rather than from the likelihood

Decision 147 drew the cumulative incidence, which answers "how many of these people reach the
event, given that other things can take them first". The hazard ratios beside it answered a
different question: they are cause-specific, describing the rate of the event among people who
have not yet had anything. Both are correct and they are not interchangeable, and a sentence
like "this doubles the risk of relapse" means the first.

`fine_gray` fits the subdistribution hazard. A person who had a competing event stays in the
risk set afterwards, carried by a weight that falls as the chance of still being under
observation falls: the censoring curve at the current time over the censoring curve at theirs.
That weight is the whole idea, and it is why the model answers the incidence's question
directly.

The intervals come from resampling people with replacement, not from the information matrix.
The model-based variance of a weighted likelihood is not the variance of its estimate; the
published answer is a sandwich, and this project would have nothing independent to check such
an implementation against, while a bootstrap can be checked by its coverage. It is slower —
each resample is a full fit — so the count is a configuration and a run that sets it to zero
gets the model-based interval with a warning saying it is narrower than it should be.

Two checks say the fit is right. With no competing events every weight is one, so the model is
Breslow's partial likelihood exactly: measured as agreeing with `cox` to twelve decimal places,
which is the identity a weighted estimator owes. With data generated by Fine and Gray's own
construction, where the covariate multiplies the subdistribution hazard by exactly 2, twelve
cohorts of 800 give a median estimate of 2.01 and an interval covering the truth every time —
covering 12 of 12 rather than about 11 suggests the bootstrap interval errs wide, which is the
direction to err. The cause-specific fit on the same data reads a median of 1.58, and the
report says in words that one is not a worse estimate of the other.

The weights are read once per person rather than once per person per event time: an earlier
version searched the censoring curve inside the loop and a 200-resample bootstrap took minutes.

## 166. A taxon test that carries the uncertainty of the reads

A count table is one reading of each sample, and a shallow one is a noisy reading. A taxon seen
twice in 500 reads and a taxon seen twice in 50,000 are not the same measurement, but once the
zeros are floored at half a read the centred log-ratio treats them alike, and the test that
follows is told nothing about how many reads stood behind each number.

`taxon_test = "monte_carlo"` is Fernandes et al.'s ALDEx2 idea: instead of transforming the
observed counts once, draw the composition that produced them from a Dirichlet with Jeffreys'
prior (the counts plus a half), centre-log-ratio each draw, and run the same two-group Welch
comparison over all of them. The p-value reported is the median across draws and the q-value the
mean of the per-draw Benjamini-Hochberg values, which is what ALDEx2 reports as the expected
corrected p. A taxon whose significance depends on which composition was drawn therefore fails,
which is the whole point. Every taxon also carries `draw_spread`, the standard deviation of the
difference across draws, so a reader can see how much of its uncertainty is counting rather than
biology.

Measured on generated cohorts of 60 to 80 samples and 150 taxa. Deeply sequenced (20,000 to
50,000 reads) the two tests agree: 58 against 59 of 60 planted differences recovered, 4 against 6
calls on taxa that did not change. Shallow (500 to 1,500 reads) the Monte Carlo test recovers 35
of 60 against 50, with no false calls against 3. Very shallow (150 to 400 reads) it recovers 17
of 60 against 41, again with none false. The median `draw_spread` is 0.28 log2 units at depth and
0.67 very shallow, so the cost of the draws tracks the depth that caused it. In none of these
runs does the Monte Carlo test call a taxon the plain one did not: the draws only take findings
away. The plain test was not badly calibrated on this generator, so this is insurance rather than
a correction, and `clr` stays the default.

It compares two groups with no covariates, because each draw goes through the two-group test;
anything else is refused. Where a subject has several samples they are pooled read for read
rather than averaged, since they are reads of one community, and the run warns that a deeper
sample of that subject therefore counts for more. The draws are seeded, so a repeated run gives
the same answer.

What it cannot do is worth stating: it propagates the uncertainty of the reads and nothing else.
A taxon the primers do not amplify, a batch that ran differently, and the error of the taxonomy
are all invisible to it.

## 167. A ring for shares of a whole, and where it is allowed

Three results answer a question of the form "what is this made of": a community divided between
taxa, a compound set divided between Bemis-Murcko skeletons, a corpus divided between journals.
Each now draws a ring — a pie chart with its middle taken out — beside the figure that carries
the same numbers as lengths.

The weakness of the shape is the reason it is fenced in. An angle is read less accurately than
a length, so two slices of a similar size cannot be ranked by eye, and nothing stacked in a ring
can be compared between groups. So: every slice carries its share in writing where it is over
4%, at most seven named slices are drawn and the rest are collected, the figure beside it keeps
the detail, and the note on the figure says what it does not say. A question about a difference
between groups goes to a bar chart, and none of the three rings is the only figure of its
result.

The part of a whole that was never named — the reads outside the commonest taxa, which are
usually most of them — is drawn last and in grey rather than given a colour of its own. A
coloured remainder invites a reader to rank it against the named slices, and since it is
typically the largest slice, it wins that comparison while meaning nothing.

## 168. A run packed into one file

Everything a run produces could already be fetched one piece at a time: the result as JSON, the
report as Markdown, each figure as a specification, as rows or as a picture, each full table as
CSV. A reader who wants to take the run to a supervisor, a reviewer or a thesis wanted all of it
at once, so `GET /api/v1/runs/{id}/export` serves the lot as a zip.

Two properties are worth the code they cost and are tested. The archive is self-contained:
every figure's data travels inside its specification, nothing points at a running server, and
the README inside says what each part is and that the report's limitations apply to all of it.
And the data entries are reproducible: every entry is stamped 1980-01-01 rather than with the
moment of the download, so the same run packs the same bytes and two people can compare their
copies. The drawn SVGs are the exception — the renderer numbers its internal identifiers
differently between calls — so the promise is made for the specifications and the rows, which
are what the pictures were drawn from, and `?pictures=false` returns an archive that is
byte-identical every time.

The archive is built by `nexus/experiments/bundle.py`, which takes the pieces rather than a
database session, so what goes into it can be tested without a server, and the dashboard's own
Export action can use the same endpoint rather than inventing a second format.

## 169. Drawing the values, not only the verdict

A volcano plot and a table of q-values say that a feature moved. Neither says whether the two
groups actually come apart in it. With enough samples a difference of a tenth of a standard
deviation is significant; a difference carried by three outliers looks the same on a volcano as
one every sample shares; and a bimodal feature — two populations inside one group — is invisible
in any summary built from a mean.

`feature_distributions` draws the strongest few features as what they are: a box of the
quartiles per group with every sample drawn beside it. Eight features, because a ninth box is
too narrow to read the quartiles off, chosen by the differential q-value among the features the
stored expression block holds. The box hides its own outliers, since the strip beside it already
draws every sample and an outlier drawn twice reads as two samples. The spread of the points is
fixed per sample rather than random, so a specification redrawn gives the same picture.

The note on the figure is the point of it as much as the picture: these features were chosen
because they differ, on these same samples, so the separation drawn is not evidence that they
separate. It is what selecting on the same data looks like. The held-out scores and the
independent cohort answer that question, and the figure says so rather than letting a reader
take a clean separation as a result.

## 170. A comparison is exported with the runs it compares

`GET /api/v1/runs/compare/export` packs a comparison the way decision 168 packs a single run:
`comparison.json`, the figure of the runs side by side, and `runs/<id>/results.json` and
`runs/<id>/report.md` for every run compared.

The runs go inside rather than being left as links, because a comparison on its own is a table
of numbers whose meaning lives in the runs: what each was configured to do, which dataset
version it saw, and what its report said about its own limits. Someone reading the archive in a
year will not have this server to fetch them from.

The README states whether the runs used the same dataset version, since that decides whether a
difference between them is a difference in method or in data, and says that metrics compared
here were measured on the same cohort, so the comparison says which did better here and not
which will do better elsewhere.

The packing is shared with the single-run bundle (`_pack` and `_figure_entries` in
`nexus/experiments/bundle.py`), so both archives carry the same fixed timestamps and the same
promise about their bytes.

## 171. How far apart, beside how sure

A p-value answers how sure we are that two groups differ. With enough samples it answers it
emphatically about a difference nobody would act on, which is why a microbiome study of a
thousand samples can return a thousand significant taxa and no finding.

The Monte Carlo taxon test now reports `sample_separation` beside the p-value: ALDEx2's effect
size. Within each draw every sample of one group is paired at random with one of the other, the
difference between the pair is divided by how far the more scattered of the two sits from its
own group's middle, and the statistic is the median of those ratios over the pairs and then over
the draws. One means the groups sit a typical sample's distance apart.

Measured on generated cohorts of 120 taxa with 8 taxa planted at a twofold change: at 20 samples
the planted taxa have a median p-value of 8e-03 and a median separation of 1.73; at 200 samples
the p-value is 2e-16 and the separation is 1.62. Ten times the data moves the p-value by
thirteen orders of magnitude and leaves the separation where it was, which is the whole claim.
Taxa that did not change sit at 0.15 at 200 samples and 0.55 at 20 — the statistic is itself
noisy in a small cohort, because the pairing inside each draw is, and the test says so rather
than pretending otherwise.

It is reported, never used as a filter. Where a run wants one number to sort by, that is still
the q-value; the separation is what says whether the difference is worth anything.

## 172. Controls at different settings, and the one setting that matters

NEXT_STEPS carried an item about measuring a bleed matrix from controls photographed at
different exposures or gains. Measured before building anything: it already works, and exactly
rather than approximately. Each column of the matrix is divided by its own stained channel's
mean, so a control photographed twice as long gives twice everything and the ratio is unchanged.
Three controls at 1x, 2x and 0.5x exposure give the same matrix as three at one setting, to
within the camera's integer steps (largest difference 2.6e-05 on a 16-bit file). That is now a
test rather than an assumption, and the exposure normalisation of decision 160 is not needed for
this path at all.

What does not cancel is saturation. A control bright enough to run off the top of its range
records a ceiling instead of the stain, so its stained channel reads smaller than it was and
every other channel's share — which is divided by it — reads larger. A control saturated in more
than 0.5% of its own object pixels is therefore left out, with a note saying to photograph it at
a shorter exposure. Measured: a control at four times the right exposure, 1.7% of object pixels
clipped, shifts a share by 0.011, which is more than the noise of the whole measurement.

Leaving it out can leave a channel with no usable control, which is already refused. That
refusal now carries the notes with it: "no usable control for channel 2" with no explanation
is the kind of message that gets answered with "but I gave you one".

## 173. A break chosen on one half of the people, tested on the other

Decision 145 added hazard ratios per period and said plainly what it could not do: a break read
off the data and then tested on the same follow-up is circular, so the p-value reported there is
of whether stated periods differ, not of whether a found break is real. `find_period_break`
answers the other question.

The people are split in two at random, seeded by `break_search_seed` so a rerun gives the same
answer. Candidate breaks are the 20th to 80th percentiles of the event times of the searched
half alone — taking them from everybody would let the tested half help choose its own break. Each
candidate is fitted on the searched half and the one whose periods disagree most is kept.
The reported ratios and p-value then come from the other half, who had no part in choosing it.

Measured on cohorts of 600 people with a hazard ratio of 5 for the first six months and 0.25
after: the break is found between 4.7 and 6.9 (median 5.4) and the test on the other half calls
the change in 20 of 20 cohorts. On cohorts whose ratio is a constant 2, it calls a change in 2 of
60. The same search done circularly — choose and test on everybody — calls one in 10 of those 60.
That contrast, 3% against 17% where nothing changes, is what the split buys, and it is in the
test suite.

What it costs is equally plain and is in the report: each half holds half the events, so both
the search and the test are weaker than one fit on the whole cohort. A stated break, where
somebody has a reason for it, remains the better instrument. This is for when nobody does.

## 174. The adjustment belongs inside the draws

Decision 166 refused covariates with the Monte Carlo taxon test, because a Welch test has
nowhere to put one. The obvious shortcut — run the draws, then adjust the result afterwards with
the ordinary linear model — would have been worse than refusing: the adjustment would be fitted
to one transform of the observed counts, which throws away the very thing the draws were for.

`monte_carlo_model` fits the same linear model the adjusted centred log-ratio test uses to every
drawn composition. A taxon now has to survive both the counting uncertainty and the adjustment.
The reported effect is the median across draws, the q-value the mean of the per-draw corrected
values, and `draw_spread` still says how much the counting moved it.

Measured on six cohorts where nothing differs between the conditions but an unbalanced batch
multiplies six taxa eightfold: the plain centred log-ratio test calls 18 of those 36 batch-driven
taxa, the drawn test unadjusted calls 17, and the drawn test adjusted for the batch calls none.
A cohort with a real difference and a balanced covariate keeps its planted taxa.

`sample_separation` is not reported when a covariate is adjusted for. It pairs samples across the
groups, and once what distinguishes the groups is partly the covariate, that pairing describes
the confounding as much as the biology. A statistic that cannot mean what its name says is left
out rather than printed with a caveat.

## 175. An image larger than memory is measured in tiles, under one threshold

A dataset is refused above 64 million pixels an image, because the gallery path reads a whole
image into an array. A slide or a stitched plate is larger than that, and the honest answer
until now was that NEXUS could not measure one.

`nexus/engines/imaging/tiling.py` measures such an image in two passes over overlapping tiles,
and `nexus measure-large-image` runs it over an uncompressed TIFF, writing the objects to a CSV.

The threshold is the whole image's. The first pass accumulates the histogram of the prepared
pixels — flattened and smoothed exactly as the whole-image path prepares them — and Otsu's
method takes only a histogram, so the cut is the one the whole image would have given. A
threshold chosen inside each tile would have been worse than useless: a tile holding only
background has two halves of noise to split, and Otsu obligingly calls the brighter half
objects. That is in the tests: on a field whose right half is empty, Otsu inside that tile
labels more than ten objects, and the tiled pass finds none there.

Every tile is read with a margin, so smoothing, the top hat and the watershed see the
neighbourhood they would have seen in the whole image, and a tile keeps only the objects whose
centre falls inside its own rectangle, so an object straddling two tiles is counted once. An
object reaching the edge of what was read — where that edge is not the image's own — is wider
than the margin and cannot be seen whole by any tile. Those are counted in
`objects_wider_than_the_margin` and left out, rather than measured as fragments. The command
says how many and suggests a wider margin.

Measured against reading the whole image, on planted fields of discs: the same objects, areas
identical or within a pixel, centres within 0.03 px, and the mean, spread, focus and
signal-to-noise equal to the whole-image figures. The threshold lands within about a
thousandth of full scale, because Otsu's criterion is nearly flat around its maximum. On a
6,000 by 6,000 plate holding 1,600 planted objects both paths find all 1,600 with the same
median area; peak memory is 1,980 MiB reading the whole image and 279 MiB in 1,024-pixel
tiles, or 189 MiB in 512-pixel tiles, at about one and a half times the time.

The reader memory-maps the file, which needs the pixels stored uncompressed. A file that
cannot be mapped is refused by name rather than quietly read whole, which would defeat the
point.

## 176. The volcano's labels are aligned on the mark, not in the encoding

A feature name at the end of the fold-change range should be written away from the frame, and
the figure said so in a comment while putting `align` inside the text layer's encoding block.
Alignment is a mark property, not a channel, so Vega-Lite dropped it with a warning in the
browser's console and every name drew with the default alignment. It is now an expression on
the mark itself, with `dx` to match, and a test asserts both the specification and the
compiled Vega.

## 177. A drawn figure is renumbered, so an export is the same bytes twice

An archive was promised reproducible only with `?pictures=false`, because two downloads of the
same run carried different SVGs. The cause was not the drawing: Vega counts the clip paths and
colour gradients it generates up from one for the lifetime of the renderer rather than of the
picture, so the second figure drawn in a process gets different identifiers from the first,
even when the two are the same figure.

Those identifiers are declared and used inside one document and nothing outside refers to
them, so `to_svg` renumbers each kind from one in the order it appears. The picture is
unchanged; only its internal names are. Checked by drawing the same four figures in two
processes in opposite orders: the same bytes each time, every reference still resolving.

The promise in the archive, the README and the tests now covers the pictures as well. That is
worth having because a reader can checksum the copy of an export kept beside a paper and show
it is the copy the paper was written from, which is the point of packing the run at all.

## 178. A run carries when it last moved, and the feed hands back a watermark

A page watching work happen had no way to ask what had changed, so it re-read every run to
notice that one had reached a new stage. `analysis_runs.updated_at` (migration 0007, schema
revision 0007) is stamped on every update of the row that goes through SQLAlchemy, which is
every path that changes a run: queued, picked up, each stage, and its end. It is indexed, and
it is not `finished_at` precisely because a long run's progress is its stage.

`GET /api/v1/runs/activity` answers with the runs that have moved since a moment and a
`watermark` to ask from next. The watermark is the hard part. A row is stamped when it is
updated and becomes visible when its transaction commits, so a watermark taken from the clock
can run ahead of a change still in flight and that change would never be reported. It is
therefore held two seconds behind the database's clock, longer than any transaction that
writes a run's state. A reader can see a change twice and must match on the run's identifier;
it cannot miss one. Losing a change silently is the failure that matters, and repeating one
costs a redraw.

When a page fills up, the watermark is the last run's own moment rather than the clock, and
`more` is true: the reader asks again at once and catches up, instead of the runs past the
limit being stepped over. The feed is bounded by the same grants as the run list, so a key
reaching no project sees nothing move.

Polling with a watermark rather than a socket: the API is stateless and served behind whatever
the deployment puts in front of it, a worker's progress is a few rows a second at most, and a
reader that misses a poll catches up on the next one. A socket would buy lower latency and
cost a connection per reader, with reconnection to get right.

## 179. The search for a break pays for itself, instead of spending half the cohort

Decision 173 answered the circularity of reading a break off the data and then testing it on
that same data by splitting the people in two: choose on one half, test on the other. Honest,
and expensive — each half holds half the events, so both steps are weak.

`period_break_for_everyone` keeps everybody for both and prices the search instead. A
proportional hazards model is fitted to the whole cohort; cohorts are then drawn from it with
the same predictors, one constant effect and no change anywhere, and the entire search is
repeated in each. The p-value is how often such a cohort searches its way to a disagreement as
large as the observed one. The break and the ratios are still estimates from the data that
chose them, and the result says so: `search_p_value` is the one to read, and
`difference_p_value` beside it is the circular one, kept because it is what the fit reports.

Measured on cohorts of 200. Where the hazard ratio is 2 throughout and never changes, the
priced search calls a change in 1 of 30, which is what a test at five per cent should do,
against 6 of 30 for choosing and testing on the same people. Where the ratio really is 5 before
month six and 0.25 after, the priced search finds it in 17 of 20, the half-split in 10 of 20,
and the circular method in 18 of 20 — the priced search recovers nearly all of the power the
circular method appears to have, while actually being entitled to it. The break it picks is
also steadier: median 5.16 over 2.48 to 7.12, against the half-split's 4.85 over 2.18 to 11.40.

Two things make the simulation the right null rather than a plausible-looking one. The
baseline is Breslow's from the same fit, so the drawn cohort has the observed cohort's shape of
risk over time. And censoring is drawn from the cohort's own censoring curve rather than copied
from the person each simulated person stands for: copying it censors everyone who had an early
event at that early moment, and the first version of this did exactly that. The cohorts then
held a fraction of the events they should have, their fits were unstable, their statistics had
a fat tail, and the test became so conservative that no cohort in thirty reached p = 0.10. That
is the failure worth remembering — a null that is wrong in a direction that looks safe.

`whole_cohort` is the default for `find_period_break` because it is both better calibrated
than the circular fit and more powerful than the split. It costs a Cox fit per candidate per
simulated cohort: about 25 seconds for 200 people and 99 simulations, and it grows faster than
the cohort does. `split_sample` remains for a cohort too large to simulate 199 times.

## 180. Notes live beside the runs

A result nobody annotated is a number without the reasoning that produced it. `notes`
(migration 0008, schema revision 0008) holds a note's words, the project it belongs to and
optionally the run inside that project, with `/api/v1/notes` to write, list, edit and delete
them.

One table, read two ways: a run's notes are those naming it, and a project's notebook is
everything in the project, its runs' notes included, because that is what the reasoning of a
study is. `project_notes_only` narrows it to the loose ones.

A note can pin a figure, and it pins the figure's *key* rather than a drawing. The figure is
redrawn from the run whenever it is shown, so a pinned figure cannot drift from the result it
came from — a saved picture would eventually illustrate a number that is no longer there. A
note about no run cannot pin a figure, because there is no run to redraw it from, and a note
cannot be about a run in another project, which would link across the boundary that access is
granted on.

## 181. What a run named is indexed, and matched only on identifiers

Clicking a gene in one result and seeing where else it turns up needs an index, because a
result is a JSON document of up to several megabytes and scanning every one of them to answer
is not a question anybody will ask twice. `run_entities` (migration 0009, schema revision
0009) holds a row per run and named thing: the identifier, what kind of thing it is, the label,
the role it had in that run, its rank there, and what a link to it rests on. The worker writes
them when a run succeeds, after the run is safely stored and in a transaction of its own, so a
fault in the index cannot lose a result. `nexus index-entities` fills it for runs that finished
before it existed, and `GET /api/v1/runs/{id}/entities` reads it.

Two limits are deliberate and are the whole reason this is trustworthy.

Identifiers are matched exactly as the data carries them, never by similarity of name. A probe
set `202436_s_at` and the symbol `CYP1B1` are very likely the same gene and this will not say
so, because asserting it needs a platform annotation that the run does not have. Every row
carries `matched_on`, so a looser match added later can be told apart from an identifier that
agreed exactly, and so a reader knows what the link rests on rather than assuming.

Only what a run reported is indexed. A biomarker run's significant features and the candidates
its model kept go in; the twenty thousand probes it tested do not, because "this gene was also
tested over there" is not a finding and would bury the ones that are. A run naming more than
five hundred things is indexed down to the five hundred it ranked highest.

Image morphometry is absent from the index on purpose: an object found in an image has no
identity outside that image, so there is nothing another run could match it to.

The links a reader is shown are bounded by the projects their key reaches. A link saying "this
gene also appears in a run you cannot open" would tell them about work they were not given.

## 182. A study is several runs in one document, and nothing in it is recalculated

A study is rarely one run: a discovery, a validation on another cohort, a look at the
literature. `GET /api/v1/reports/study?run_id=…&run_id=…` writes the one document, and
`nexus/experiments/study.py` builds it.

The rule the module is built around is that it recomputes nothing. Each run's own report is
carried inside the study, its headings pushed down one level and its title lifted into the
section heading, so what the study says about a run is what that run said. The findings in
common come from the entity index — identifiers two runs both named — and not from any fresh
comparison of their numbers. A combined document that quietly recalculated would be a new
analysis wearing a summary's clothes, and nobody reading it would know which numbers were
which.

Three things are deliberate in what it writes. A run that did not succeed is still listed, so
the study says what was attempted rather than only what worked. Where no finding is shared,
it says so in words — "these runs did not corroborate one another" is a result, and a blank
section would let a reader assume agreement. And every limit any run stated is collected at
the end, once each, with which engines said it: four runs carrying four sets of limits, none
of them shown, is exactly the failure a combined report invites.

`archive=false` answers with the Markdown alone. Otherwise it is a zip holding `study.md`,
every run's results and report under `runs/<id>/`, and every figure, each named for the run it
belongs to because two runs of one engine draw the same keys. PDF is not generated here: it is
one conversion at the edge, and the dashboard has the print styles for it.

## 183. The study's one figure is a grid of who named what, and the empty cells are the point

A study's own finding is not in any single run: it is which identifiers held up across them.
`shared_findings` in nexus/figures/specs.py draws that as one row per thing named and one
column per run, filled where that run reported it.

Every run of the study gets a column, including one that named nothing in common. Leaving
those columns out would have been easy — they are empty — and would have turned disagreement
into agreement, which is the failure this figure exists to prevent. The gaps carry as much as
the cells.

A cell says only that the run reported that identifier. It does not say how strongly, and two
runs' numbers are never compared, because the index matches identifiers and not measurements;
the subtitle and the note both say so. Colour is the kind of thing named rather than any
quantity, so a grid mixing genes and compounds cannot be read as one scale.

Two drawing details were found by rendering it. Band scales give each cell the full column, so
two filled cells side by side merge into one bar that reads as a range; `bandPaddingInner`
separates them. And the width is a step per column rather than the page's, since a study of two
runs drawn across a container is two cells half a screen wide.

The figure goes first in the study archive, ahead of every run's own, and the document keeps its
full table — the grid shows the 30 most corroborated rows, and nothing is only in the picture.

## 184. A study carries the notebook too, quoted, so nobody mistakes a person for the engine

A study is the runs plus the thinking about them, so the notes written on each run are carried
into its section, ahead of what the engine wrote.

They are quoted rather than set in the document's own voice, and the heading says "Noted by
hand, not by the engine". A reader of a combined document has to be able to tell which
sentences a machine produced and which a person typed; once they are mixed, a hunch written at
midnight reads with the authority of a measured result. Quoting also keeps a note's own
headings from breaking the study's outline, since somebody writing in the notebook is not
thinking about the document it will be pasted into.

At most twenty notes a run are carried, oldest first, so the section reads as the thinking
happened; past that the study says how many more are in the notebook rather than pasting a
whole page of reasoning into a document about results. Each note keeps the day it was written
and the figure it was pinned to.

## 185. An edited note keeps the words it replaced

A note could be edited and the old words were gone. `note_revisions` (migration 0010, schema
revision 0010) now keeps them: one row written before each edit, read back newest first at
`GET /api/v1/notes/{id}/revisions`.

A notebook is a record of reasoning, and reasoning changes. "Looks like a batch effect",
replaced three days later by "it survives the correction", is a study's argument; keeping only
the sentence somebody settled on hides the reading they abandoned, which is often the part a
reader of the study would question. The current words are deliberately not in the history —
they are the note — so a reader cannot mistake what was said for what is said.

Moving a pin with no change to the words still writes a revision, because what a note was
pinned to is part of what it said: "the separation is in the volcano" means something else once
it points at another figure.

The rows go with the note when it is deleted, by a foreign key that cascades in the database
rather than a rule in Python, since nothing in the application should be able to leave them
behind. The audit record of the deletion stays.

## 186. The separation now says how firm it is, and what the span is not

ALDEx2's effect size was reported as one number (decision 171). A Monte Carlo run now reports
`separation_low` and `separation_high` with it, the 5th and 95th percentiles of the separation
across the draws.

The span is worth more than the number in a small cohort. Measured on generated cohorts with
six taxa planted at twice their share: at ten samples a group the separation reads 0.49 with a
span of 1.82, four times the number itself, while at a hundred it reads 0.77 with a span of
0.43. The separation hardly moved and the p-value moved three orders of magnitude, which is
the behaviour decision 171 wanted from it; what the span adds is the part a reader could not
otherwise see, that in ten samples the statistic is barely estimated at all.

It is deliberately not called a confidence interval, in the field name, the description and
the run's limitations. It spans two different things: how much the drawn composition moves the
number, and how much the random pairing of samples across the groups does. Neither is the
sampling variation of a population quantity, and a reader who took it for one would state a
precision the method cannot support. Saying that in three places is not excessive for a number
whose whole purpose is to be read instead of a p-value.

Like the separation itself, the span is dropped when covariates are adjusted for inside the
draws, because pairing samples across groups describes the confounding too.

## 187. The drawn taxon test now takes more than two groups, and asks one question of them

`taxon_test: monte_carlo` refused a study of three or more groups (decision 166). It no longer
does: `monte_carlo_one_way` draws every sample's composition as before and runs the one-way
analysis of variance inside each draw, reporting the median F, the median p and the mean of
the per-draw false discovery rates.

The question it asks is "do these groups differ at all in this taxon", not which pair differs.
Over four groups there are six pairs, and answering all of them by default multiplies the
comparisons in a test whose entire purpose is caution; a study that wants a pair should ask for
that pair.

The centre-log-ratio has to be taken over the whole cohort inside each draw rather than group
by group, because the centring is over a sample's own taxa and no group's share of the cohort
should change what a sample's values mean.

Two things are reported differently. `explained_spread`, the standard deviation of the share of
variance lying between the groups, stands in for `draw_spread`: with more than two groups there
is no single difference to take a spread of. And no separation is reported at all, for the same
reason the covariate-adjusted run reports none — ALDEx2's effect size pairs a sample of one
group with a sample of another, and with four groups there is no one pairing to make.

Measured on four-group cohorts of twenty each with eight taxa planted at two and a half times
their share, it behaves exactly as it does over two groups. Read at 20,000 to 50,000 reads it
finds 9 of the plain test's 12; read at 150 to 400 reads it finds 1 of its 11. It called
nothing the plain test did not, in any cohort, and nothing at all where no taxon was planted.
It is insurance against a shallow cohort, not a better test, and `clr` stays the default.

## 188. A tiled pass measures the other channels too, where the stain is not the shape

The tiled pass read one plane (decision 175), which meant a plate too large to hold in memory
could be counted but not stained. `measure_in_tiles` now takes a second reader,
`read_channels`, called with the same rectangle and returning the other channels stacked;
each object comes back with its mean in each of them, through the same `describe_objects` the
whole-image path uses.

Two readers rather than one, because segmenting and measuring are different questions: the
objects are found in the channel that shows their shapes, and the stain is read in the channel
it was recorded in. The channels are read raw, not through the background flattening, since
flattening is a transform for finding shapes and a stain's brightness is what was recorded.

`memory_mapped_reader` now maps a stack as well as a plane and returns the reader for the
chosen channel, the shape, and a reader for the rest. `--segment-on` names the channel on the
command line and the CSV gains a column per other channel. A stack stored with the channels
last is refused rather than guessed at: channels-first is what the loader writes and what
tifffile maps, and the other order would read as thousands of channels one pixel wide.

Checked against the whole-image path on a 360 by 360 stack: every object matches to 2e-3 of
full scale. Not exactly, and the reasons are the ones the first tiled decision found — the
file holds 16-bit pixels where the whole-image path holds floats, and the tiled threshold
lands about a thousandth of full scale from the whole image's, so a boundary pixel can fall
inside one object and outside the other.

## 189. A drawn omnibus is followed by a drawn pairwise test

The follow-up after a significant one-way result (which pair differs) ran Welch's test on one
transform of the observed counts. After decision 187 that left a hole: a study could choose the
Monte Carlo test for its caution, have the omnibus refuse to call a taxon on a shallow cohort,
and then see the pair called anyway by the follow-up. The caution would have been given
straight back at the last step.

`monte_carlo_pairwise` runs the same comparison inside the drawn compositions. Every pair of
groups is tested in every draw, over the followed taxa only, with the false discovery rate
controlled over every pair and taxon of the follow-up within that draw; the median p and the
mean q are reported, as everywhere else in the drawn tests. The compositions are drawn for the
whole cohort and centre-log-ratioed together, so a pair sees the values the omnibus saw.

Measured on four groups of twenty read at 150 to 400 reads: the drawn follow-up calls fewer
pairs than the plain one, and where the plain test is sure of a pair the draws agree about
which way it goes. A pair that barely differs can read either way in the median of the draws,
which is what a shallow cohort should look like.

The engine picks the follow-up to match the omnibus it ran, rather than by a setting of its
own: a study should not be able to assemble a cautious first test and a confident second one
without noticing.

## 190. A cheap p-value for the break search, offered as a screen and not as the answer

Pricing a break search by simulation (decision 179) costs the whole search again in every
drawn cohort: about 25 seconds at 200 people and more as the cohort grows. `break_search:
approximate` reads the p-value off Miller and Siegmund's approximation for a maximally
selected statistic instead, which costs nothing.

The approximation answers for a search over the whole span between the candidates, where the
search here tries seven of them, so it can only reach further than the real search does. It is
therefore an upper bound by construction, and measurement agrees: on cohorts whose effect never
changes, against 999 simulations, it reads 0.22 against 0.098, 0.18 against 0.076, 0.39 against
0.19, 0.58 against 0.36 — roughly twice the simulated answer throughout. On cohorts with a
planted change at month six it is below 0.01, so the conservatism does not cost real findings.

Erring upward is the right direction for a p-value, and it decides how the option is described
everywhere it appears: a change it finds is worth believing, and a change it misses is not
ruled out. The report says so and names `whole_cohort` as the way to settle it. It is not the
default for the same reason.

One thing is deliberately not claimed. The far tail was not checked: the largest statistic a
null cohort produced here gave a simulated 0.076, so nothing in this measurement says what the
approximation does at p below 0.01, where a published approximation for a continuum limit is
usually least reliable. Saying "about twice, between 0.07 and 0.5" is what was measured.
Decision 203 closes that: 13,000 null cohorts put the tail within reach, and the bound holds
down to a simulated 0.002 with the margin widening rather than narrowing.

## 191. No cheaper summary of the Monte Carlo draws, because it is not needed

`docs/NEXT_STEPS.md` has carried "a cheaper summary than repeating the whole test over 128
draws" since decision 166. It was measured rather than built, and the measurement closes it.

On a 300 sample by 2,000 taxon table — larger than anything the registry has been given — the
drawn test takes 10.8 seconds at 128 draws, 2.4 at 32 and 0.7 at 8. On the cohorts of a few
dozen samples that a study usually has, it is under a second. Adjusting for a covariate, which
refits the model inside every draw, costs 0.43 seconds at 128 draws on 80 samples.

And the answer does not move. On cohorts with ten taxa planted at two and a half times their
share, read both deeply and shallowly, the set of taxa called at a false discovery rate of 0.05
is identical from 16 draws up to 512, across three seeds each. Where a call did depend on how
many compositions were drawn, it would be a call resting on which composition was drawn, which
is the thing the test exists to refuse. A test pins that.

So the cost is seconds, the default is comfortable, and anyone who wants it cheaper can lower
`monte_carlo_draws` and see for themselves. Building a shortcut would add a second code path
through the engine's most delicate test to save a few seconds nobody is waiting on.

## 192. A one-pass interval for the competing-risks model, and a correction to decision 165

`subdistribution_interval: sandwich` takes the robust variance — the information inverted
around the sum of each person's own score row — instead of refitting the model on every
resample. `sandwich_variance` and `_subdistribution_scores` in the survival analysis build it
in one pass over the failure times.

Decision 165 said the published sandwich was not worth having because there was nothing here
to check it against. There is now: the bootstrap. Checked on Fine and Gray's own construction
with a planted subdistribution ratio of two, twelve cohorts of 400 each, the sandwich covers
the truth as often as the bootstrap — 11 of 12 under light censoring, 12 of 12 under heavy —
with median widths of 0.294 against 0.290 and 0.370 against 0.348. It takes 0.05 seconds where
the bootstrap takes five to seven.

What it left out was said in the code, the configuration, the warning and the report: Fine and
Gray's variance carries a second term for the censoring curve being estimated rather than
known. Decision 217 put that term in and measured it; the bootstrap stays the default.

The same measurement corrects something decision 165 asserted and never checked. It said a
weighted likelihood's own variance understates the spread of its estimate, so model-based
intervals are "narrower than they should be". On this generator they are not: across ten
cohorts the model-based interval is the widest of the three (0.311 against 0.294 and 0.290
under light censoring, 0.384 against 0.370 and 0.348 under heavy) and covers the truth just as
often. The claim was theory stated as measurement. The wording everywhere now says what is
true — that the model's own variance carries no guarantee either way — and a test pins the
three intervals landing within a tenth of each other.

## 193. A feature screen that counts people, not samples

When a cohort has several samples of one person, the hazard ratios already counted each
person once (decision 59's `robust_covariance`), and the feature screen did not — it is a
score test over tens of thousands of features, and fitting a model per feature to correct it
was never affordable. `clustered_score_screen` makes it affordable, because at a coefficient
of zero a person's score residual is their value times their martingale residual plus the
terms that centre it, and every piece of that is a running sum down the event times. So the
corrected screen is one pass, like the screen it corrects: 0.34 seconds against 0.24 on
20,000 features over 400 samples.

The identity the tests rest on is that the residuals add up to the score the plain screen
computes, ties included. What changes is the denominator: each person's rows added together
and squared, as Lin and Wei do, rather than the expected information.

What it is worth, measured on four null cohorts of 60 people with four samples each and 300
features: the free screen called 25 to 37 per cent of the features at p<0.05, where a test
that counted people would call about 5; the clustered screen called 5 to 9. On cohorts of 120
people with one real feature planted, the clustered screen keeps it at q between 1e-5 and
1e-9 and drops the fifty-odd others the free screen reported alongside it.

The engine uses it whenever the run has a subject column with repeated samples, and the
warning now says that the curves and the log-rank still count samples, because they do.

## 194. The bias-corrected test was handed logs of logs

`bias_corrected` takes counts and logs them itself. The engine was passing it the log counts
it had already built for the group means, so every difference it reported was the log of a
log. A log of a log is still monotone, so the taxa called barely moved and no test failed;
what broke was the size of every difference, which is the number a reader acts on. On a
generated pair with four-fold planted taxa it reported 0.38 where the truth is 2.0.

The engine now passes the counts and builds the log counts for the means from the same frame.
Where a subject column means several samples of one person, those counts are pooled read for
read, as the drawn test pools them and for the same reason, rather than averaging the logs:
with a sampling fraction subtracted per sample the means and the test have to be on one scale.
`test_the_bias_corrected_difference_is_in_log2_counts` fails on the old engine and passes on
this one.

## 195. The sampling fraction as a term, so covariates and several groups can have it

One shift between two groups is a difference, and a difference needs exactly two things to
subtract, which is why the bias-corrected test refused covariates and more than two groups.
Lin and Peddada's model carries the same quantity per sample — `log count = sampling fraction
+ design effect` — and `sampling_fractions` estimates it that way: the median, over the taxa a
sample has reads for, of how far its log count sits from that taxon's median across the
cohort. Zeros are left out rather than floored, because a floor is not a measurement of a
scale. `bias_corrected_model` subtracts it and fits the engine's shared linear model;
`bias_corrected_one_way` subtracts it and runs the one-way test, with the fractions estimated
over the whole cohort at once for the reason decision 187 gives.

The reference holds the sample itself, so a fraction is only as separate as the cohort is
large: in a cohort of 40 a sample read four times as deeply shows 1.86 of those 2 log2 units,
in 640 it shows 1.99. Both are pinned in the tests.

What it buys, measured on four confounded cohorts where an unbalanced batch moves six taxa and
nothing differs between the groups: unadjusted the test calls 1 to 5 taxa, mostly the batch's;
adjusted it calls 0 or 1. Over four groups of twenty with nothing planted it calls nothing.

What it does not buy is accuracy, and the run says so in a limitation. Where three taxa
holding a quarter of the reads are raised sixfold in one group of four, the corrected test
calls 11 to 14 taxa that never changed, exactly as the centred log-ratio test does: the median
estimate of the scale undershoots the truth by about 0.15 in log2, which is small and still
larger than the spread of twenty samples. The test's reach is about designs, not about
compositionality, and claiming otherwise would have been the easy mistake here.

## 196. Draw the correction, and a band-scale fault it uncovered

A run that subtracts a sampling fraction from every sample should show what it subtracted, so
the result carries `sampling_fraction_by_sample` and a figure draws it: one point per sample
against its group, the group medians marked, a dashed line at the cohort's middle. If one
group's fractions sit apart from another's, the test has taken a whole group's scale off, and
whether that was right is the assumption the reader is being asked to make. The figure is the
place to see it.

Drawing it found a fault in a figure that has been in the project since the microbiome engine
arrived. `diversity` spread its samples with `xOffset` on the sample's own name, which is one
scale across the whole cohort, so the first group's points sat in the left of its column and
the last group's in the right, with each group's mean marked at the centre of the column and
therefore off-centre against its own points. Both figures now offset by the sample's place
within its own group. The mean was always in the right place vertically, which is the number
the figure is about; what was wrong was where the points sat under it.

## 197. The curves count people too

Decision 146 gave the hazard ratios a variance that counts each person once and decision 193
gave the feature screen one, and the curves and the log-rank were left treating every sample
as its own person, with a warning saying so. A warning is not a fix. They now take one row per
subject, which is what a curve is: a count of people still at risk.

A subject's samples have to agree about when they were followed and what happened to them.
Where they do not, this is not a repeated measurement of one follow-up and nothing here will
pick a winner, so the run is refused — in the same words the time-varying path has always
refused it in, since it is the same mistake. A subject sitting in two groups is refused
for the same reason.

Measured on twelve null cohorts of 80 people with four samples each, labelled at random per
person: the free log-rank calls four of the twelve at p<0.05 where about one in twenty is the
promise, and taking one row per person calls none, with the median p moving from 0.14 to 0.47.

What still counts samples is the competing-risks estimate, which the warning now names.

## 198. The competing-risks estimate counts people as well

Decision 197 left one exception and named it: where a run had several samples of one person,
the cumulative incidence and the Fine-Gray model still counted samples. Both are closed here.
The incidence takes one row per person, as the curves do, refusing a person whose samples name
different causes. The model takes a `groups` argument: the bootstrap resamples people and
takes all of their rows, and the sandwich adds a person's rows together before squaring them,
which is the same correction decisions 146 and 193 make elsewhere.

Measured on twelve cohorts of 300 built to Fine and Gray's own construction with a planted
ratio of two. With one sample each, grouping changes the interval by nothing at all — the same
0.321 wide, covering the truth 12 times of 12. With four samples each, the uncorrected
interval halves to 0.169 and covers 6 times of 12; counting people gives 0.336 and covers 12.
Halving an interval by measuring the same person again is the clearest version of this mistake
in the project, which is why the test keeps both halves of it.

## 199. The study from the command line

The study report was reachable only over the API, which means a key, a running server and a
URL with twenty query parameters for twenty runs. `nexus study RUN_ID... study.md` writes the
same document, and `study.zip` writes the archive. The gathering the route did moved into
`nexus/experiments/studies.py` so both call the same code: the route still owns the project
grants and the audit record, which belong to it and not to a terminal on the server.

## 200. Predicting where an object was going, where that helps

The tracker paired objects by where they were, which is why its own docstring said two
objects passing closer than they move per frame can swap identities. `predict_motion` pairs
them by where their own speed and direction would have carried them instead.

It is off by default, and the measurement is why. Counting identities swapped against the
paths the generator planted, six series of 18 discs over 12 frames: travelling straight at 8
pixels a frame, the plain tracker swaps 20 and the prediction swaps 9, over the same 134
tracks. On a random walk the prediction swaps 57 where the plain tracker swaps 39, and breaks
187 tracks into 284 — the prediction points the wrong way as often as not, and a wrong
prediction costs a link as well as a name. Both halves are tests.

A run cannot be told which kind of motion it has, but it can look: where the tracks it found
are straight (median straightness above 0.8) the run now says that predicting would swap fewer,
and where they wander and prediction was asked for anyway, it says that too.

## 201. The published mixture for the sampling fraction, built, measured, not kept

ANCOM-BC estimates the difference in sampling fraction by fitting three normals to the
per-taxon differences and taking the centre of the component the taxa that held still belong
to. This project has always used the median of those differences instead, and the open item was
to build the published estimator, on the argument that it is the first estimate here that does
not assume most taxa held still.

It was built — an expectation-maximisation over three normals, with the largest component read
as the still one, the median as the fallback — and measured against the median on cohorts of
60 samples and 200 taxa with the sampling fraction planted. Comparing the estimate with the
planted truth:

| what changed | truth | median | mixture |
| --- | --- | --- | --- |
| nothing | 0.17 | 0.17 | 0.20 |
| 30 taxa of 200 raised | 0.78 | 0.77 | 0.80 |
| 80 of 200 raised | 1.51 | 1.37 | 1.55 |
| 120 of 200 raised | 2.02 | 0.43 | 0.69 |
| 80 raised, that group also read twice as deep | 0.51 | 0.37 | 0.93 |

The mixture is better on one row, worse on two, and both collapse where a majority of the
community moved, which is the row the item was meant to fix — once most taxa have risen there
is nothing in the counts to tell that apart from a deeper read, and no estimator of this shape
recovers it. The taxa the test then calls barely move: at 30 and 80 changed both estimators
find every planted taxon with one to three false calls, and where the mixture is the worse
estimate it costs real findings (60 of 80 planted found against the median's 80, with 30 false
calls against one).

So the median stays, the mixture is not in the codebase, and this entry is here so nobody
writes it again. Two variants were measured on the way and are worse than either: taking the
narrowest component rather than the largest, and fitting only to taxa seen in every sample.
Fitting the mixture per sample rather than per pair of groups is worse still — a single sample
has a few hundred residuals, too few for three overlapping components, and the median beat it
on every cohort tried.

## 202. A probe-level study meets a gene-level one, through the platform's own annotation

The entity index matched identifiers exactly, which meant a study analysed in probe sets and
a study analysed in gene symbols shared nothing at all, however much they agreed. Measured on
one cohort carried as two studies, one in probes and one in genes: nothing shared on
identifiers, 25 of the 25 genes the gene-level study named shared once the annotation is read.

A run that worked in features now also indexes the genes its own dataset's annotation gives
for them, as extra entries beside the probe rows rather than instead of them. Three things
keep that honest. The mapping comes from the annotation the dataset carries, not from a table
this project keeps, so no run is linked through a third party's opinion the dataset's owner
never saw. Those rows carry their own `matched_on`, "gene the dataset's own annotation gives
for the feature", and an `appears_in` entry now carries the other end's too, so a reader can
see which end of a link rested on what. And the role says which probe the gene was measured
as, which is also what the study report's table shows.

A probe matching several genes is indexed under each of them: the run named the probe, and
nothing in an annotation says which of its genes carried the signal. Both the symbol and the
Entrez gene id are indexed where the annotation carries both, because a study in symbols and a
study in stable ids are both studies in genes.

## 203. The approximate break p-value, checked where decision 190 said it was not

Decision 190 offered `break_search: approximate` as an upper bound and said plainly that the
far tail was unchecked: the null cohorts measured there never produced a statistic whose
simulated p fell below 0.076, so nothing said what the formula did below 0.01, which is where
an approximation for a continuum limit is usually least reliable.

That has now been measured, by taking the null distribution of the search statistic itself
rather than pricing each cohort separately: 10,000 null cohorts of 100 people and 3,000 of 300,
each searched with the same seven candidates, and the statistic recorded. Where that empirical
distribution puts a given p, the formula reads:

| simulated p | statistic, 100 people | formula | statistic, 300 people | formula |
| --- | --- | --- | --- | --- |
| 0.100 | 5.238 | 0.200 | 5.129 | 0.209 |
| 0.050 | 6.548 | 0.114 | 6.377 | 0.123 |
| 0.020 | 8.413 | 0.050 | 8.226 | 0.055 |
| 0.010 | 9.588 | 0.030 | 9.006 | 0.039 |
| 0.005 | 11.101 | 0.015 | 10.020 | 0.024 |
| 0.002 | 12.861 | 0.007 | 10.945 | 0.016 |

The bound holds the whole way down, and the margin widens rather than narrows: about twice the
simulated p at 0.1, three times at 0.01, and three to eight times at 0.002. So the description
everywhere — a change it finds is worth believing, a change it misses is not ruled out — is
right in the tail as well, and more so. Those pairs are now a test; it asserts both that the
formula never reads below what was simulated and that it stays within a factor of ten, since a
bound that answers 1.0 to everything would also be an upper bound.

What is still not claimed here: these are exponential times with independent censoring and a
null predictor, which is the null the pricing simulation assumes rather than every null a real
cohort could be. Five less tidy nulls were tried later, in decision 232.

## 204. Following an object through a division, and saying what that claim rests on

`docs/NEXT_STEPS.md` has carried "a merge or a split, which needs a decision about what the
objects are" since the tracker landed. The decision is this: the tracker reports what the pixels
did and names the pair of tracks involved, and it never calls it biology.

The generator had to go first, because there was nothing whose answer was known: a disc can now
divide at a stated frame into two of half its area that keep its heading, so they stay beside
one another and drift apart the way two daughters do. `SyntheticImages` carries the frame each
track starts at and every (frame, parent, daughter) it drew.

The tracker's pairing is still one object to one object. What is new is what it does with the
leftovers. An object with no partner in the next frame, sitting beside one that was paired, is
read as the second half of that object where three things hold: the two parts are no further
apart than the parent was wide, each is within a step of where the parent was, and their areas
add up to the parent's within a third. The mirror case gives a track that ran into another.
Using the parent's own width rather than the step is the part that matters: a step is how far a
whole object travels, and two halves that have just parted are still inside the footprint the
whole one had. With the step as the limit, every planted division was missed.

Measured against the planted lineage, four series of six discs with two dividing in each: all 8
planted divisions found, each joined to the right track, with 19 calls for 16 events across
eight series. Where nothing divides, one call in eight series. So the recall is complete and
about one call in seven is something else — usually an object lost for a frame and found beside
a neighbour, sometimes two objects that touched and parted. That caveat is in the config
description, the report, the warning and the tests, because a division and two cells touching
are the same picture.

Off by default, and the result carries `divisions_seen` and `joins_seen` beside the tracks, each
of which now names the track it came out of or ran into.

## 205. Burned-in text under about twelve pixels, measured twice and still not found

Decision 155 left small text as a stated limit: 40 of 40 found at 18 pixels, 15 of 20 at 14,
11 of 20 at 12, none at 10 or below. `docs/NEXT_STEPS.md` has carried it since as needing "the
strokes themselves rather than the glyph shapes". Two ways of doing that were built and
measured, and neither is in the codebase.

The first replaces hollowness with thinness of stroke: a glyph too small to have a hole in it
is still drawn with a pen, so twice the deepest point inside a mark is about one stroke, and a
filled object of the same height is thicker. It is inert. Detection at 8, 10, 12, 14 and 18
pixels was unchanged, in both polarities, and so was every negative. The reason is upstream:
at 10 pixels the extreme-intensity mask keeps only slivers of each glyph, so the marks the
shape rules see are one or two pixels tall and never reach the shape rules at all.

The second works a word at a time instead: glue each glyph's slivers together along the row,
then look for components the shape of a word — a few pixels tall, several times as wide, drawn
in a thin stroke, with the ink and gaps of letters along their own row. That one finds text,
19 or 20 of 20 at every size from 8 pixels up. It also calls writing in finely grained noise
and in four of the eight galleries this project's own generator draws, which are discs on a
shaded background with no writing anywhere.

That decides it. This detector's answer refuses a DICOM, so a false alarm stops real work on an
image that was never annotated, and a quiet image is already documented as proving nothing. A
rule that finds text at 8 pixels and calls half of an ordinary image set annotated is worse
than the limit it replaces. What the measurement says is narrower than "needs the strokes":
below about 12 pixels the strokes are not in the thresholded mask to be measured, so anything
of this kind would have to drop the intensity threshold, and that is what brings the bright
tissue in. Reading the pixels properly would mean recognising characters, which is a model and
a dependency, not a rule.

## 206. Making the ordination's distances Euclidean, measured and left out

2026-12-24. Decision 153 kept the part of a dissimilarity that the negative eigenvalues hold, for
the dispersion comparison. The same question was open for the ordination, whose picture can only
draw real axes: the two published ways of closing it add a constant to the off-diagonal, Lingoes
(1971) to the squared distances and Cailliez (1983) to the distances themselves, and both make
every axis real by construction.

Both were built and measured on Bray-Curtis, over every shape of cohort this project can make:
smooth communities (40 x 150, 60 x 400), sparse shallow tables down to 200 reads over 2,000 taxa,
two to four communities sharing no taxa at all, and a transect where each taxon peaks at one point
along a gradient, which is the arch that classical scaling is known for.

The negative share never reached 2 per cent. It was 0.5 and 0.9 per cent on ordinary cohorts, 1.6
at the sparsest, 0.2 to 0.4 on the transects, and indistinguishable from zero on the shallow
tables. Both corrections removed it. Neither changed the picture: the rank correlation between the
distances the flat map draws and the real ones agreed with the uncorrected map to three decimal
places in every cohort (0.899 / 0.899, 0.725 / 0.725, 0.986 / 0.986, and so on). What they did
change is the headline, lowering the share the first two axes explain by two to five points
(35.9 to 33.1, 90.9 to 88.7), because the constant adds a dimension's worth of spread that the
first axes have to share.

So neither goes in. The engine already reports the negative share on every run and warns past a
threshold, and that is the honest handling of a flat picture of a non-Euclidean distance: say how
much is missing rather than add a constant that hides it without moving a point. Cailliez' constant
is also five times Lingoes' throughout and distorts marginally more, which is worth knowing if this
is ever reopened on a distance that does produce a large negative share.

## 207. An object wider than a tile's margin is read again, not just counted

2026-12-24. The tiled pass (decision 175) reads an image in tiles with a margin around each, so an
object near a tile's edge is still seen whole. One wider than the margin was counted and left out,
and the run said so. That is safe but it loses exactly the objects a study is usually most
interested in, and the fix is cheap: read the object again in a window grown around one of its own
pixels, doubling the reach until it fits, under the same whole-image threshold as every other pass.
A megapixel, or four tiles' worth where the tiles are larger, is as much as one object may be read
in; past that it is reported as before.

Measured against the whole image on fields of 14 discs 80 pixels across, tiled at 256 with a margin
of 16, over three seeds: the plain pass measured 10, 10 and 11 of 14 and the second look measured
all 14, every area matching the whole image's to within a fiftieth. On crowds of 60 discs close
enough to touch, the plain pass measured 57 and 53 and the second look 61 and 60.

Two things were found and fixed on the way:

- **A part of a cut object was being reported as a whole one.** Where objects that touch are
  divided, the division can leave a sliver along the window's edge, and the rest of the object then
  touches nothing. The old rule asked whether an object's own pixels reached a side of the window,
  so it kept that rest as if it were whole: in the first field measured, one disc of 5,021 pixels
  was reported as an object of 2,629. What counts as cut off is now the patch of foreground, not
  the part, so anything sharing foreground with a pixel on a side that is not the image's own is
  cut off. That is why the plain pass above measures 10 where it used to claim 11.
- **The seed pixel is taken from the middle of the part, not the first pixel found.** A pixel on
  the boundary can fall below the threshold once the smoothing around it comes from a different
  window, and the object is then not found in the grown window at all.

What it costs is a crowd divided differently: in the wider window the division can land elsewhere,
and the seed can end up in a thin piece. Where that piece is smaller than the part that was cut
off, the object is reported instead of measured. Where it is not, it is measured, and one extra
piece in sixty discs appeared that way at a margin a third of an object's width. None appears at a
margin wider than the objects, which is what the margin is for and what the run still advises.

## 208. A stack with the channels last is read, not refused

2026-12-24. The tiled reader memory-maps a TIFF and expected the channels first, refusing anything
else, because a three-axis array on its own cannot say which axis is which: an image 2,000 pixels
wide with three channels and an image three pixels wide with 2,000 of them have the same shape. A
TIFF does say, though. Its axes are named, and the samples of one pixel are the S axis, which comes
last. So the reader asks the file: where the axes end in S the channels are moved to the front and
everything downstream is unchanged. A file that names no axis at all is still refused, with the
same advice.

Checked by writing one stack both ways, segmenting on the first channel and measuring the stain in
the second: the areas and the per-channel means agree exactly between the two files. Reading a
channel of a channels-last file strides through memory rather than running along it, which is
slower per tile and still reads only the tile.

## 209. Reading a tiled, compressed or pyramidal scan through the file's own tiles

2026-12-24. The tiled pass could only read a file a memory map can hold: uncompressed and
contiguous. That leaves out most of what a slide scanner writes, since those files are tiled and
compressed, and it is exactly the case tiling exists for. `page_reader` reads such a file by asking
the page where each of its own tiles or strips sits in the file, decoding only the ones a rectangle
covers, and laying them into the rectangle. The last tile or strip of an image holds only the rows
that are left, so it is laid into a full-sized chunk and nothing past the image's edge is read.
Sixteen decoded chunks are kept, because the margins mean neighbouring rectangles ask for the same
tile again.

It reads the full-resolution level of a pyramid, not a smaller one: a scanner's own halvings are
there to look at, and measuring one of them would quietly report half the resolution's answer.
A file storing each channel as its own plane is refused, with what to do about it, rather than
read as if the planes were rows.

Checked against the whole image on a 1,000 by 1,100 field of 20 discs, written three ways: tiled
and zlib-compressed, striped and compressed, and as a pyramid with two halvings. All three give
the same objects and the same areas, to within the pixel the accumulated histogram's threshold can
differ by. On a flat uncompressed file it also costs nothing measurable against the memory map
(0.45 seconds against 0.44), because the work is in the segmentation either way. The memory map
stays the first thing tried, since it reads a stack of channels that this does not.

It is a context manager: the file stays open while the rectangles are read.

## 210. The other alert catalogues RDKit ships, offered but never applied by themselves

2026-12-24. Runs apply PAINS, BRENK and NIH. RDKit also ships ZINC and seven ChEMBL ones, which are
the screening or purchasing rules of one organisation each: Glaxo's hard filters, Pfizer's LINT,
Inpharmatica's, the NIH repository's MLSMR, SureChEMBL's patent filters, BMS's, Dundee's, and what
a supplier will not sell. They were measured on 2,000 compounds of the NCI collection, which RDKit
ships and which is varied real chemistry rather than anything this project generated.

Two of them are not new catalogues at all. RDKit's CHEMBL_BMS raises the same alerts as NIH, filter
for filter, on every compound tried, and CHEMBL_Dundee flags the same compounds as BRENK. A run
naming NIH and CHEMBL_BMS would report the same alert twice as if two catalogues agreed, so
CHEMBL_BMS is deliberately not offered and the reason is written where the names are.

The rest are offered and off by default. What they flag, on those 2,000 compounds: PAINS 6 per
cent, ZINC 10, Glaxo 21, NIH 26, SureChEMBL 38, Inpharmatica 38, LINT 58, BRENK 63, MLSMR 69. The
three applied now already flag 66 per cent of that collection between them, and MLSMR alone adds
259 compounds they miss. A catalogue that flags two of every three compounds in a real library is
a policy, not a finding, so a run that asks for one gets a warning saying exactly that, with the
measured range in it. None of them is ever a filter: an alert is reported beside its catalogue and
nothing is dropped for having one.

## 211. Strands checked against each other, and a sheet planted to check them with

2026-12-24. Decision 115 checked each stated helix against the coordinates. Strands were left,
and measuring the obvious counterpart of the helix rule said why: a span from one residue to the
next but one puts most stated strand residues in an extended band and a good share of helix
residues in it too, which is no separation at all. What makes a strand a strand is not its own
shape, it is that it lies alongside another one. That is the check here.

`unpaired_strands` takes each stated strand and asks whether any other stated strand of the same
chain runs beside it: alpha carbons facing one another at 4.0 to 6.2 angstrom, three or more in a
row, and their partners following in order rather than merely being nearby. The register is the
part that matters. Two strands crossing at a right angle come within the distance at one point and
pair at none, and a test holds that case.

The generator had no sheet in it to measure against, so it now builds one. `hairpins` places that
many segments as a pair of strands 4.8 angstrom apart with their pleats out of phase, joined by a
two-residue turn that keeps every step a bond length, and followed by a loop so the second strand
does not read as one stretch with whatever comes next.

Measured on six chains of five segments: with two hairpins each, all 24 planted strands are called
paired, and with none, not one of the 12 stated strands is, at a displacement of half an angstrom.
At a full angstrom of displacement the recall falls to 12 of 24, because the jitter is then a fifth
of the spacing the rule looks for. Deposited coordinates are far better than that, but the number
is here because it is the generator this was judged on, and the run says the rule was measured on
generated chains.

What the run reports is deliberately mild: a strand pairs with another in a different chain as
often as not, and only one chain is read, so an unpaired strand is a stretch to look at and never
a fault in the file.

## 212. The order the conditions were measured in, where a run names it

2026-12-24. Decision 158 compared three or more conditions measured in the same subjects. It asked
one question: do the conditions differ at all. A drift with time and a difference between treatments
answer that question the same way, which was written into the limitations and left there.

`condition_order` names the conditions in the order they were measured, and the difference is then
split in two. The trend is a contrast: each subject contributes one number, the sum of their
measurements weighted by the condition's place in the order, and the test is a one-sample t on
those numbers. A contrast has one variance and nothing to be unequal with, so it needs no
sphericity correction, unlike the comparison it comes from. What is left of the difference is
tested the corrected way on the same error term, over one degree of freedom fewer. Each taxon
carries `trend_p_value`, `beyond_trend_p_value` and the share of the difference the straight line
accounts for.

Measured on cohorts of 24 subjects over four conditions, 60 taxa with eight planted, three seeds
each. Where the planted taxa drift steadily along the order: all eight are found by the overall
test, all eight by the trend, none beyond it, and the line accounts for 94 to 98 per cent of the
difference. Where one condition alone differs: all eight found by the overall test, at most one by
the trend, all eight beyond it, and the line accounts for 2 to 4 per cent. Where nothing was
planted, neither test calls more than 3 per cent of 200 taxa at one per cent. That separation is
the whole point of the split, and it is the test.

The order is named rather than taken from how the groups happen to be listed, because the groups of
a run are listed as the first, the second and then the rest, which is not the order of anything. The
run's warning says in words that the order is the run's own assertion and not something the counts
carry, and reading a drift back to front gives the same p-value with the sign reversed, which a
test holds. A carry-over from one condition into the next is still not modelled.

## 213. Pairing every sample for the separation, so the span holds one thing

2026-12-24. Decision 186 reported the 5th and 95th percentiles of the separation across the draws
and said plainly that the span is not a confidence interval, because it holds two things at once:
the uncertainty of the drawn composition and the randomness of pairing samples across the groups.
Separating them was left open. It needed the pairing to stop being random, which means pairing
every sample with every other.

`separation_pairing: exhaustive` does that. The ratio is the same, the pairs are all of them, and
the spread across the draws then holds the drawn composition alone.

Measured on generated cohorts, 120 taxa with eight planted, 128 draws. At 15 samples a group the
median span over the planted taxa falls from 1.06 to 0.52, and over the unchanged taxa from 1.18 to
0.44. At 40 a group it falls from 0.63 to 0.38, and from 0.74 to 0.23. The separation itself does
not move: -0.23 against -0.25, and -0.52 against -0.52. So about half of what the span used to say
was the pairing, and at small cohorts rather more than half.

It is not the default, because the sampled pairing is what ALDEx2 does and a number named after a
published statistic should be that statistic unless a run asks otherwise. The work is every pair
times every taxon times every draw, so it is offered up to 2,500 cross-group pairs, fifty samples a
group; past that the run says in words that it paired at random instead. Where it is used the run
says that too, and the limitation now carries both halves of the measurement.

## 214. Generating real permuted folds, and looking for them where the score was good

2026-12-24. Decision 116 built the permutation search and decision 124 refined its seeds, but the
only permuted pair ever tried was hand-built: two random walks with the halves swapped, which the
search matched at 0.95 against 0.6 for an ordered alignment. The generator built none, so nothing
said how the search behaves on a fold made of helices and strands, cut at an arbitrary element
boundary, with coordinate noise on both copies.

`SyntheticStructureConfig.permuted_members` now builds them. For each family, that many extra
members are cut between two elements and joined the other way round: the same shape, visited in
another order, with the stated helix and strand records moved to their new residue numbers and the
sequence rolled with the chain. `SyntheticStructures.permutation_cuts` records where each was
joined, and `known_permutations.json` is written beside `known_truth.json`.

The first measurement on those found something the hand-built pair could not. The gate only ran the
search where the ordered alignment had already failed, `score < min_tm_score`, and on real folds it
does not fail: over 48 permuted pairs at 0.3 A displacement the ordered alignment scored 0.71 and
never dropped below 0.5, so the search was never run and not one permutation was reported. The
rotated score on the same pairs is 0.92. A permutation went unnoticed exactly where the two chains
are most plainly the same fold.

What separates them cheaply is not the score but how much of the chain the ordered alignment used.
A same-fold pair that is not permuted pairs up end to end, 1.00 of the shorter chain over 24 pairs
at both 0.3 and 0.8 A. A permuted pair leaves a fifth to two fifths out, 0.60 to 0.80. So the gate
is now the failed score or more than a tenth of the shorter chain left out, and the share is
already counted.

The gain requirement, 0.1, is what keeps that from inventing permutations, and it was measured on
the case that matters: 24 pairs of the same fold that are not permuted gave a gain of -0.04 to
-0.07, never positive. Cutting a chain that does not need cutting makes the match worse. Through
the engine, 20 of 20 truly permuted pairs are reported and 0 of 4 unpermuted ones, at both noise
levels, with the cut named within about three residues. Before the change, 0 of 20.

The cost is why it is still not simply run on every pair: 0.25 s against 0.01 s at 70 residues,
2.58 s against 0.22 s at 400, the length limit. Twenty-four same-fold pairs took 7.6 s against 0.4.
On real proteins the share left out will cross a tenth more often than it does between generated
members of the same length, so the search will run more often there; the gain requirement, not the
gate, is what decides what gets reported.

Still not claimed: the generator makes no linker where a real permutant has one, and leaves the old
termini unjoined. The shapes are therefore the same shape, which is the easy end of the problem.

## 215. An ORCID is a better handle for an author than a name

2026-12-24. The author counts and the co-authorship groups matched people by name. Decision 103
said what that costs: two spellings are two people, two people with one name are one author, and
full names only narrow it. PubMed carries an ORCID for some authors, in `Author/Identifier` with
`Source="ORCID"`, so where it is there the question of who someone is has already been answered by
the person themselves.

`LiteratureRecord.author_orcids` lines up with the author list, blank where there is none, and
`record.people` now returns `orcid:0000-...` for an author who gave one and the full name for the
rest. That is the only place identity is decided, so the author counts, the co-authorship groups
and the duplicate check all follow from it.

The parser reads the id however it is written: a bare sixteen digits, a hyphenated id, or an
`https://orcid.org/` URL, all normalised to the hyphenated form. An identifier from another registry
is passed over, and so is an id that is not sixteen characters. Where nobody in a record gave one
the column is empty rather than a row of separators.

It is an addition, not a replacement, and the run says so: the report states how many records carry
at least one and how many author slots that covers, and the limitation now reads that most of a
corpus still rests on names. BibTeX and RIS exports carry no ORCID, so an imported corpus is
unchanged.

What it does, measured on records built for it: two people of one name stay two people and are no
longer joined, and one person whose name is spelled two ways is joined where a name match would
have missed them. Both are cases a name cannot get right in either direction.

## 216. A rescale slope the file states, and one it does not

2026-12-24. Two faults in the DICOM reader, both found by writing the files that would show them.

A negative rescale slope turns the stored range back to front, so a file that states no window had
its fallback window computed as `(0, -65535)` and was refused for having no width. The two bounds
are now ordered. The mapping stays monotone in the stored value, which is what a measurement needs;
the discs in the test file are still brighter than the background.

A rescale slope of 0 was read as 1, because the slope was fetched as `float(... or 1)` and 0 is
falsy. An absent slope is 1 by the standard, but a stated 0 is a statement: it maps every value to
the intercept, and reading it as 1 is a guess about what the writer meant. It is now refused with
that said.

Neither file is common. Both are the kind where a reader quietly produces numbers that look fine,
which is worse than a refusal.

## 217. The sandwich carries Fine and Gray's censoring term, and it is small

Decision 192 added the one-pass sandwich for the subdistribution model and said plainly what it
left out: Fine and Gray's variance has a second term for the censoring curve being an estimate
rather than the truth. That term is now in, following the Cox-censoring version in technical
report 61 from the Medical College of Wisconsin (2013), specialised to the Kaplan-Meier censoring
curve used here, where the covariate part of their influence term drops out and what is left is
the at-risk count. Only people who had a competing event carry a weight that depends on the
curve, so only their rows feed the term, and it is spent on whoever was censored.

Measured on Fine and Gray's own construction, 300 people, 200 cohorts a row, against the spread
of the fits themselves:

| competing-event share | censored | spread of the fits | without the term | with it |
| --- | --- | --- | --- | --- |
| 32% | 19% | 0.0844 | 0.0894, covers 95.0% | 0.0893, covers 95.0% |
| 20% | 48% | 0.1121 | 0.1082, covers 95.5% | 0.1082, covers 95.5% |
| 11% | 69% | 0.1414 | 0.1390, covers 96.5% | 0.1389, covers 96.5% |
| 19% | 71% | 0.1816 | 0.1845, covers 95.5% | 0.1844, covers 95.5% |
| 18% | 77% | 0.2452 | 0.2481, covers 93.9% | 0.2480, covers 93.9% |
| 10% | 86% | 0.2992 | 0.2795, covers 92.9% | 0.2795, covers 92.9% |

So the honest summary is that the term belongs there and nobody was being misled without it: it
moves the standard error in the third decimal and changes no coverage figure at 200 cohorts a row.
It is on by default because it is the published estimator and the cost is one more pass of the
same shape — 0.016 to 0.036 seconds at 800 people, against five to seven seconds for the
bootstrap. `censoring_term=False` gives the old number back.

What the measurement did show is where the term stops being small. Censoring here is independent
of the predictor, and the term's rows are about 2% of the score rows; make the censoring clock
lean on the predictor and they double to about 4%, with the standard error moving by about 1%.
That is the direction the method says it should move, and it is a test
(`test_censoring_that_leans_on_the_predictor_makes_the_term_bigger`). A predictor that moves the
censoring also breaks the single curve these weights rest on, so the real answer there is a
censoring model with covariates in it, which is the next step rather than this one.

## 218. A censoring model behind the subdistribution weights, because one curve bends the estimate

Measuring decision 217 turned up the question underneath it. The weights in a Fine-Gray fit rest
on a censoring curve, and until now that was one Kaplan-Meier curve for the whole cohort, which
assumes being censored has nothing to do with the covariates. Where that fails, the problem is not
the interval but the estimate.

Measured on Fine and Gray's own construction with a planted subdistribution ratio of 2, 400 people,
120 cohorts a row, censoring drawn from an exponential clock whose mean is `exp(k · predictor)`:

| censoring clock | censored | one shared curve | a censoring model |
| --- | --- | --- | --- |
| independent of the predictor | 48% | 2.008 (bias +0.004 ± 0.009) | 2.009 (+0.004 ± 0.009) |
| `k = 1` | 49% | 2.112 (+0.054 ± 0.009) | 2.015 (+0.007 ± 0.009) |
| `k = 2` | 49% | 2.152 (+0.073 ± 0.009) | 2.016 (+0.008 ± 0.010) |
| `k = -2` | 49% | 1.761 (−0.127 ± 0.011) | 2.016 (+0.008 ± 0.011) |

The bend is six to twelve standard errors of the mean, so it is the estimate moving and not noise.
`censoring_model="cox"` gives each person their own curve, `exp(-Λ̂₀(t)·exp(γᵀX))` from a Cox model
of being censored, and the weight becomes that curve at the failure time over the same curve at
their own time. The spread of the estimate barely moves (0.101 against 0.105 at `k = 2`), and where
censoring is independent the two agree, which is what makes it safe to offer at all.

Three things it does not get: its intervals have to be bootstrapped, because the one-pass variance
of decision 217 accounts for one shared curve being estimated and not for a censoring model's own
uncertainty — that pairing is refused rather than quietly reported. A censoring model can be wrong
in its own right, and nothing here checks it. And it still needs the covariates to be the whole
reason, which is the same assumption as before, one step further out.

To make the setting findable by somebody who does not know they need it, every subdistribution run
now fits a Cox model of the censoring and says which covariates it depends on at p below 0.01,
naming the setting. On a cohort where nothing leans, the run says nothing.

## 219. A track that comes back out of another object, instead of a false division

Decision 204 said plainly what the division detector could not do: two objects that touched and
parted look exactly like one that divided, because in the frame where it happens the positions and
the areas are the same. That sentence was never measured, because the generator had no way to plant
a touch. It does now — `touching_pairs` sends pairs of discs at one another shoulder to shoulder, so
they overlap for a few frames and part, and `SyntheticImages.touches` records which pairs and when.

Measured first, on 8 series of 12 frames with 15 planted touches and nothing dividing:

| segmentation | divisions called | tracks carried through |
| --- | --- | --- |
| watershed split off, rule off | 13 | 0 |
| watershed split off, rule on | 1 | 14 |
| watershed split on (the default), either way | 2 | 0 |

Two things in that table. The first is that **the real defence against this is the segmentation, not
the tracker**: where the watershed splits touching objects, which is the default, a pair that touches
is still two objects and nothing has to be told apart afterwards — 2 false calls in 15 touches
rather than 13.

The second is the rule, for the cases it does merge. What tells a touch from a division is not the
frame it happens in but what came before: a pair comes out at the areas that went in, while a
division's daughters are each a part of their parent. So a track that runs into another one is
remembered for `TOUCH_MEMORY = 6` frames, and an object appearing beside its absorber at the area it
went in with is read as that track carrying on, not as a new daughter. Its frames skip the ones it
spent out of sight, which the report and the `paused_frames` field both say.

The cost, measured on 16 planted divisions with nothing touching: one of them read as a track coming
back rather than a division, against 16 of 16 called before. So the trade is twelve false divisions
removed for one true one lost, which is why it is on whenever divisions are followed rather than a
setting of its own. A pair that touches and never parts is still two objects becoming one, and a
pair whose areas change while they are merged is still a division as far as this can tell. Both are
said in the run's own words.

## 220. A carry-over term for a crossover, and the design it needs

Decision 158 built the repeated-measures comparison over three or more conditions and said what it
left: a crossover whose periods are not independent, where what one condition left behind is still
there in the next. `crossover(frames, periods)` in the microbiome analysis fits subject, condition
and the condition of the period before by least squares per taxon; `MicrobiomeConfig.period_column`
names the column saying which period of their own sequence each sample is.

Two checks that it is the same comparison underneath. Without the carry-over term its F agrees with
`repeated_measures` to 1e-14 — the uncorrected one, since this model has no sphericity correction.
And with nothing carried over, the condition effect reads the same either way.

What the term buys, measured against a planted effect of exactly 1.0 over 12 cohorts of 20 subjects
and 4 conditions:

| carry-over planted | ignoring it | with the term |
| --- | --- | --- |
| none | 1.016 | 1.025 |
| 0.8 | 0.826 | 1.025 |
| 1.5 | 0.660 | 1.025 |

So ignoring a carry-over pulls the condition effect towards nothing by about half the carry-over's
own size, and the term removes that. End to end on a generated crossover with a carry-over of 0.8
planted: 8 of the 10 planted taxa called against 7 without the periods, and the carry-over itself
called in 8 of the 12 taxa the run reports.

The part worth knowing before designing a study. The term is only estimable where subjects took the
conditions in different orders, and one order for everybody is refused by name. But estimable is not
the same as useful: in a **rotation of one order** every condition follows the same one for all but
the first subject, and `carry_over_confounding` measures 0.82 of a condition accounted for by what
came before it, against 0.12 to 0.43 for sequences drawn per subject. On those cohorts a rotation
called a planted effect in **1%** of the taxa where drawn sequences called it in **52%**. The run
says so above 0.6 rather than refusing, because the number is the honest thing to report.

The generator gained `drawn_sequences` and `carry_over` to make the measurement possible at all,
and every crossover it writes now carries a `period` column. Only the condition immediately before
is carried: an effect lasting two periods, or one that depends on the condition it lands in, is not
modelled, and the run's limitations say so.

## 221. Checking the censoring model the weights came from

Decision 218 offered `censoring_model="cox"` so that a study where being censored depends on the
covariates gets a censoring curve per person. That model carries an assumption of its own, and
nothing was checking it: one coefficient per covariate says the *censoring* hazard ratio holds
still over the follow-up. `censoring_hazards(...)` in the survival analysis turns decision 115's
Grambsch-Therneau check on that fit, and the engine runs it whenever it weighted by a censoring
model, reporting it as `subdistribution.censoring_check` beside `subdistribution.censoring_model`.

Measured over twelve cohorts of 400 with a subdistribution ratio of 2 planted, censoring drawn
from `exp(k z)`:

| censoring | check calls p<0.05 | shared curve reads | censoring model reads |
| --- | --- | --- | --- |
| independent | 1 of 12 | 1.955 | 1.955 |
| leaning, same way throughout (k=1) | 1 of 12 | 2.119 | 2.019 |
| leaning, reversing at t=0.6 (k=1) | 12 of 12 | 1.940 | 2.015 |
| leaning, reversing at t=0.6 (k=1.5) | 12 of 12 | 1.792 | 1.921 |
| leaning after t=0.5 only (k=2) | 12 of 12 | 1.821 | 1.870 |
| leaning before t=0.5 only (k=2) | 12 of 12 | 1.723 | 1.902 |

So the check is quiet where the model holds and certain where it does not, and the last three rows
are the reason it is worth reporting: a censoring model is not a free pass. Where its own ratio
moved, the weighted estimate is still off — 1.87 and 1.90 against a planted 2.00 — better than the
shared curve but not fixed. The warning says that in words rather than implying the setting settled
the matter, and the report's paragraph says which way the check came out.

Nothing is checked for a shared Kaplan-Meier curve, because it assumes nothing about covariates to
check. The check is `None` where fewer than two people were censored, or where the censoring model
cannot be fitted at all.

## 222. A flat field read off the images, and the two ways it goes wrong

Decision 162 divides each image by a flat field the dataset carries. Most datasets carry none, and
the usual answer — the per-pixel median over the set — was left unbuilt because it assumes the
objects are sparse and move about. `estimate_flat_field` builds it now, with the measurement that
says where it holds.

First, the generator had nothing to measure against: its shading was an additive background slope,
not lighting. `illumination_falloff` multiplies the whole image, objects included, by a radial
vignette, which is what a lens does and what a flat field undoes.

What the estimate recovers, against a field spanning 1.00 in the middle to 0.60 at the corners,
as rms error over the frame:

| gallery | crowding | rms | worst |
| --- | --- | --- | --- |
| 8 images, 25 objects | 0.000 | 0.015 | 0.158 |
| 16 images, 25 objects | 0.000 | 0.005 | 0.037 |
| 40 images, 25 objects | 0.000 | 0.005 | 0.031 |
| 40 images, 120 objects | 0.000 | 0.068 | 0.373 |
| 40 images, 300 objects | 0.034 | 0.099 | 0.431 |
| 40 images, discs of radius 16 | 0.207 | 0.273 | 0.594 |
| objects clustered in the middle | 0.066 | 0.679 | 3.049 |
| objects that never move | 0.118 | 0.319 | 1.061 |

So it is worth having where the objects are sparse and move, and catastrophic where they are not:
a field made of their shadow reads three times the true gain. The crowding column is the guard —
the share of blocks bright in more than half the images — and it separates the two cleanly: 0.000
on every gallery the estimate recovered, 0.034 or more on every one it did not. `CROWDED = 0.02`
sits between them, and below `LEAST_IMAGES_TO_ESTIMATE = 16` images the median is noisier than the
unevenness it is meant to measure. Past either, nothing is corrected and the run says which guard
it was and to photograph a blank field of view instead.

End to end through the engine, discs near the edge of the frame against discs near the middle:
uncorrected 0.878, estimated field 1.041, where 1.000 is right. The 4 per cent left over is the
second failure, and it cannot be guarded against: **the estimate cannot tell the lighting from a
background that is uneven in its own right.** With the lighting already even, dividing by the
estimate moves the same ratio from 0.990 to 1.046 — it makes a correct measurement worse. That is
reported in the warnings, in the report's own paragraph and in the unevenness figure, which for an
estimated field is the size of the correction rather than a measurement of the instrument.

The estimate is taken over 64 by 64 block means rather than pixels, so that no image is held whole
(decision 157): a field is smooth, and the block version measured as well as the full-resolution
one wherever either can be trusted (0.0050 against 0.0053 rms at 40 images). It costs a second read
of the files and, measured, 21 MB of peak memory on 20 images of 512 squared, which 20 planes alone
would be 42 MB of.

## 223. Following an object's size through the moments

Decision 149 let a run name which moment of a time series to measure, and said what was missing:
following a measurement through the moments, which "needs a longitudinal model rather than a
reader". The tracker already carries each object's area in every frame it was seen in, so the
model is a small one. `Track.area_per_frame` fits that series by least squares and
`growth_over_frames` takes a one-sample t over those rates. The result carries
`ObjectTrack.area_per_frame_px` and an `ImagingResult.growth` summary; the generator grows or
shrinks each disc by `growth_per_frame` pixels of radius a frame, so there is a planted answer.

**The track is the unit, not the frame.** A track's areas are one object measured again and again;
counting them as independent observations would call a rate real in any cohort large enough. Below
`LEAST_FRAMES_FOR_GROWTH = 5` frames no rate is fitted at all, and the fit uses the frame numbers
rather than their order, so the frames a track spent inside another object (decision 219) cost it
only those moments.

Measured over four series each way, 12 discs of radius 9 over 14 frames, against the area a disc
of that radius actually gains:

| drawn | truth | measured median | called p<0.05 |
| --- | --- | --- | --- |
| +0.3 px of radius a frame | +20.6 px² | +19.8 | 8 of 8 |
| +0.6 | +48.6 | +46.3 | 8 of 8 |
| -0.3 | -13.3 | -13.2 | 8 of 8 |
| nothing | 0 | -0.02 | 0 of 8 |

Over 24 galleries with nothing growing, nothing was called and the largest median rate was 0.19
pixels of area a frame.

The trap, found by measuring the null twice: with objects touching the edge of the frame **kept**,
the same nothing-growing galleries were called in 2 of 8, because an object drifting out of view
shrinks as it goes and that is a perfectly good straight line. Leaving them out takes it to 0 of 24.
`exclude_border_objects` is already on by default; where it is off and a rate is reported, the run
says in the warnings and in the report that the rate holds objects leaving the frame.

What this does not do is tell growth from a changing threshold: a series that dims as it is
photographed loses pixels at the edge of every object, and this reads it as shrinking. That is why
the flat field and the exposure normalisation come first in the same run.

## 224. Drawing the growth rather than only reporting it

Decision 223 reports one rate per object and a test over those rates. `object_growth` in
`nexus/figures/specs.py` draws the thing the rate was fitted to: each track's area against the
frames it was seen in, one line per object, coloured by its own rate. That is the only way to see
whether a rate is a steady change, a jump between two frames, or one strange moment — the same
reason the proportional-hazards check carries its residual points (decision 115).

For it, `ObjectTrack` now carries `areas` and `seen_in` beside the rows and columns it already
carried. A rate drawn from a summary would be a line through numbers nobody can see.

Two details settled by looking at it rendered rather than by reasoning. The frame axis is forced to
whole numbers (`tickMinStep: 1`), because a frame is counted and an axis offering 7.5 points at a
moment that does not exist. And the colour scale only diverges where the objects actually go both
ways: a legend with a colour for shrinking objects, in a run where nothing shrank, is a claim about
the data.

While counting for this, the figure total in `docs/NEXT_STEPS.md` was found stale at 18; there are
41.

## 225. The one-pass interval, offered with a censoring model

Decision 218 refused `subdistribution_interval="sandwich"` together with `censoring_model="cox"`,
because decision 217's censoring term is written for one shared Kaplan-Meier curve. That left the
censoring-model path with a bootstrap as its only interval, at five to seven seconds against the
sandwich's 0.05.

The refusal was never measured. Measured now, on Fine and Gray's own construction with a planted
subdistribution ratio of 2 and censoring drawn on a clock that leans on the predictor, the term
turns out to be as small here as it is under a shared curve — standard errors over eight cohorts of
400:

| censoring | bootstrap | one pass, no censoring term |
| --- | --- | --- |
| independent | 0.0928 | 0.0945 |
| leaning, k = +1 | 0.1041 | 0.1020 |
| leaning, k = −1 | 0.1147 | 0.1156 |

And what matters more than the width, coverage over 60 cohorts of 300 a row, against a nominal 95
per cent:

| censoring | one pass covers | its width | bootstrap covers | its width |
| --- | --- | --- | --- | --- |
| independent | 57 of 60 | 0.423 | 20 of 20 | 0.427 |
| leaning, k = +1 | 58 of 60 | 0.445 | 19 of 20 | 0.452 |
| leaning, k = −1 | 57 of 60 | 0.524 | 20 of 20 | 0.528 |
| leaning, k = +2 | 59 of 60 | 0.489 | 20 of 20 | 0.516 |

231 of 240, which is 96 per cent, at the bootstrap's own width. So the pair is now allowed, with
the censoring term left out rather than approximated, and the run says that in the warnings: what
is missing is the part accounting for the censoring model being fitted, and the bootstrap, which
refits that model on every resample, is the slower answer this was checked against.

`sandwich_variance` still raises where a caller asks for the censoring term with a censoring model,
because that term would be the wrong arithmetic rather than a missing one. Only `fine_gray` knows
to leave it out, and it does so by name.

## 226. A carry-over that outlasts one period

Decision 220 holds what the period immediately before left behind, and named what it did not: an
effect that lasts two periods. `crossover(..., carry_over_periods=2)` and
`MicrobiomeConfig.carry_over_periods` hold the condition two places back as well, and the generator
gained `second_carry_over` so there is a planted answer.

Measured against a planted condition effect of 1.00, 20 subjects over 5 conditions, ten cohorts a
row, as the median over the planted taxa:

| planted carry-over | no term | one period | two periods |
| --- | --- | --- | --- |
| none | 0.990 | 1.007 | 0.996 |
| 0.8 for one period | 0.850 | 1.007 | 0.996 |
| 0.8 then 0.5 | 0.778 | 0.910 | 0.996 |
| 0.8 then 0.8 | 0.734 | 0.852 | 0.996 |
| nothing, then 0.8 two periods later | 0.874 | 0.852 | 0.996 |

The last row is the one worth keeping: where the lingering effect skips a period, the one-period
term does not merely fall short, it reads the same as the model with nothing in it, because it is
holding the wrong period constant.

What it costs, on cohorts where nothing lingers past one period, as the spread of the condition
effect over twelve cohorts:

| cohort | one period | two periods |
| --- | --- | --- |
| 20 subjects, 4 conditions | 0.134 | 0.146 |
| 10 subjects, 4 conditions | 0.201 | 0.243 |
| 8 subjects, 5 conditions | 0.203 | 0.220 |
| 12 subjects, 3 conditions | 0.163 | **0.618** |

Three conditions is why this is refused below four rather than merely warned about: only each
subject's last period has a condition two places back, so the term is estimated from almost
nothing and the estimate falls apart. Everywhere else the cost is a tenth to a fifth of the spread,
which is why it is asked for rather than assumed.

End to end on a generated crossover with both periods planted: one period finds 8 of the 10 planted
taxa and two find 9. What is still not modelled is an effect that depends on the condition it is
carried into, which needs a term per pair and the samples to estimate it.

## 227. A carry-over that depends on where it lands, closed without code

Decision 226 left one thing: a carry-over whose size depends on the condition it is carried into,
which would mean a term per ordered pair of conditions rather than one per preceding condition.
Built as a measurement and not kept.

The design says why before the estimates do. Twenty subjects over five conditions is 100 rows. The
model without pair terms has 29 columns and rank 29. Adding the 20 pair terms that any subject
actually meets gives 49 columns and **rank 44**: five short, which is the number of conditions.
The pair terms landing in a condition add up to that condition's own column, so the condition
effect and the pair terms are not separable in any crossover of this shape. A least-squares
routine does not refuse that; it returns the minimum-norm answer, which splits the effect between
collinear columns.

Which is exactly what the measurement shows, as the mean over twelve cohorts against a planted
condition effect of 1.00:

| planted carry-over | one term per preceding condition | a term per pair |
| --- | --- | --- |
| none | 1.001 (spread 0.100) | 0.904 (spread 0.176) |
| 0.8 into every condition | 1.001 | 0.904 |
| nothing, except 1.6 landing in one condition | 1.078 | 0.904 |
| 0.4 everywhere, 1.2 more landing in one | 1.059 | 0.904 |

The pair model reads 0.904 whatever is planted, including when nothing is, with nearly double the
spread. It is not a worse estimator of the carry-over; it is not an estimator of the condition at
all. The simple term, meanwhile, overstates the condition by 6 to 8 per cent where the carry-over
really does depend on where it lands — a bias worth naming in the limitations, which already say
this is not modelled, and far better than a number that looks fitted and is half arbitrary.

What would answer it is a design, not a model: replicate each ordered pair across subjects, which
means more periods than a study of this kind usually runs.

## 228. The spread test holds a categorical covariate still

The notes said for two days that adjusting a spread for a covariate was a question about what a
difference in spread would mean rather than a missing method. Half of that was right and half was
an excuse. A covariate held by different shares of each group does not change how spread either
group is; it moves **where** its samples sit, and samples sitting away from a pooled group centre
read as spread. That is not a question of meaning, it is a confound, and PERMDISP already had the
machinery to hold it still because a paired design needs the same thing.

`dispersion(..., strata=, cell_centres=)`: labels are drawn within the covariate's levels, and
where every group-and-level cell holds at least `LEAST_IN_A_CELL = 3` samples, each sample's
distance is measured to the centre of its own cell rather than its group's. A cell of two sits
either side of its own middle and reads as no spread at all, which is why there is a floor and why
a run below it keeps the group's centre and says so. The engine stratifies an unpaired run by its
categorical covariates; a paired run already draws within subjects, which holds a covariate of
theirs still as well as stratifying would, and the two cannot both be done, so `dispersion` raises
rather than choosing.

Measured on generated cohorts of 60 samples with **nothing planted** and the covariate moving where
samples sit, 40 cohorts a row:

| covariate | free draw, group centres | drawn within it | and a centre per cell |
| --- | --- | --- | --- |
| balanced | 0/24 called | 0/24 | — |
| 0.9 against 0.1 | 6/40 | 1/40 | 1/40 |
| 0.95 against 0.05 | 9/40 | 3/40 | 2/40 |

End to end through the engine, on cohorts where a batch lifts half the taxa and is held by 0.95 of
one condition: **5 of 24 runs called a difference in spread where nothing differed, and none did
once the batch was held still.**

The cost is real and is stated rather than buried. Where the covariate is balanced, holding it
still costs nothing: a mild planted difference was called 35 times in 40 free and 38 held. Where it
is unbalanced 0.9 to 0.1, the same planted difference was called 37 times free and 27 held — but
part of that 37 is the confound being counted as the finding, and what is left after stratifying is
genuinely less to compare, because most of the group contrast now sits inside strata holding few
samples. A covariate that nearly determines the group leaves little to say about spread, and the
report says that rather than implying the setting settled it.

Not done, and not an oversight: a **numeric** covariate cannot be stratified. Cutting it into bins
to make strata would invent a shape for it, so a run with numeric covariates alone keeps a free
draw, and `adjusted_for` is empty, which is how a reader can tell.

## 229. The spread gets a picture

Decision 228 changed what the spread test measures, and the run still only quoted two numbers for
it. A reader cannot tell a group genuinely more spread from a group holding three outliers, and
after 228 they cannot see whether a covariate was doing the work either. `group_spread` in
nexus/figures/specs.py draws every sample's distance to the centre it was tested against, one band
per group, with the group's mean as a black tick: the same shape as the diversity figure, because
the question has the same shape.

`Dispersion.samples` carries those distances, which the result did not hold before — the means
alone cannot be drawn. They come free: the test already computes them for its statistic, so
`dispersion` returns them rather than throwing them away. Nothing is sampled; the test itself only
runs up to 1,500 samples.

Where a covariate is held still the points are coloured by its level, which is the one thing worth
asking of this picture that the axis does not answer: whether one level sits further out than the
other. Where none is, the colour would only repeat the x axis, so it is by group with the legend
dropped. Rendered both ways and looked at.

The note says what the picture leaves out: the distances are on the real axes of the ordination, so
a cohort whose dissimilarity sits partly on imaginary axes has some of its spread missing from the
drawing even when the test kept it.

## 230. A microscope's own file read for its scale, beside images that lost it

The imaging notes said a vendor format "has to be exported first", which is true and was being
treated as the end of the matter. The export is the problem: a CZI knows its pixel size, and the
TIFFs people export from it usually do not, so the measurements come out in pixels and someone
types a number into a metadata column from memory.

Two pieces. `_from_czi` in nexus/datasets/imagescale.py reads the pixel size out of a CZI without
reading a pixel: the file's own segment states where the metadata segment starts, that segment
holds XML, and `Scaling/Items/Distance[@Id="X"]/Value` is a length in metres. It is about sixty
lines of `struct.unpack` against the published ZISRAW layout, and it needs no new dependency —
`czifile` would have brought `imagecodecs` with it, which is a decoder for pixels this never
reads.

Second, the new file role `scale_source`: one vendor file registered beside a gallery, at most
one, like a flat field. An image that states no scale of its own takes the sidecar's; an image
that states one keeps it, and a disagreement over 1% is warned about by name and number. The
metadata column still beats both, because a person wrote it for this dataset.

**What this is not**: it has been checked against files written byte for byte to the published
layout, not against a file off a microscope. Nobody here has one. So the reader refuses rather
than guesses at every step — a metadata segment that is not where the file says, a size it cannot
read, a value that is not a number, and a pixel outside 0.1 nm to 1 mm, which is the guard against
a writer that put metres where micrometres were expected and would otherwise multiply every
measurement by a million. A refusal leaves the images exactly as they were.

ND2 and LIF are not read. Their layouts are not published in the same way, and a second format
guessed at is a second way to carry a wrong number into a measurement.

## 231. A strand's partner in another chain

Decision 211 judged a stated strand on whether another strand of **the same chain** runs beside it
in register, and said in its own warning that a strand commonly pairs with one in another chain
and only one chain was read. The second half was not true of the data, only of the code: the
loader has always returned every chain of a file, and the check simply never looked at the
siblings.

`unpaired_strands(chain, neighbours)` now tries the other chains of the same structure after its
own, and returns how many strands found their partner only next door. `_in_register` takes two
arrays of coordinates instead of one array and two spans, which is what let a strand be compared
with one that is not in its own chain at all. The engine groups the chains it kept by structure
and hands each one its siblings.

Measuring it needed a two-chain file, so the generator learned to write one:
`split_members` writes a member's coordinates as chains A and B, cut between two elements, with
the sheet records naming both chains the way a deposited sheet spanning two chains does. Nothing
about the shape changes, which is the point — the same hairpin is read twice, once whole and once
cut in half.

Over six families, each written both ways, the twelve split chains hold **7 strands that look
lone when their own chain is read alone, 6 of which are one half of a hairpin whose other half is
now the sibling's first strand**. One is genuinely unpaired. The whole chains are unchanged, which
is the regression this had to avoid: with no neighbours the answer is what decision 211 gave.

A run now says both things, because they mean different things: a strand pairing with nothing
anywhere in its structure is a stretch to look at, and a strand pairing across chains is an
ordinary sheet that a chain read on its own would have called lone. What is still true, and still
said, is that a sheet can be completed by a chain the dataset does not hold.


## 232. The break search's bound, on clocks that are not exponential

Decision 203 checked the analytic break p-value deep into its tail and ended by naming what it
had not tried: exponential times with independent censoring is the null the formula assumes, not
every null a cohort could be. Five others, 3,000 cohorts of 200 people each, against the same
exponential baseline:

| null | simulated 0.10 | 0.05 | 0.02 | 0.01 |
| --- | --- | --- | --- | --- |
| exponential times | 0.194 | 0.114 | 0.058 | 0.042 |
| a hazard climbing with the clock (Weibull, shape 2.5) | 0.196 | 0.117 | 0.057 | 0.030 |
| a hazard falling with it (shape 0.6) | 0.198 | 0.112 | 0.052 | 0.029 |
| two kinds of person, fast and slow, in equal numbers | 0.203 | 0.113 | 0.053 | 0.030 |
| censoring leaning on the predictor | 0.199 | 0.124 | 0.051 | 0.027 |
| times recorded to the nearest month | **0.321** | **0.198** | **0.104** | **0.074** |

Every figure is the formula read at the statistic where that null's own simulated tail sits, so
the bound holds everywhere it was tried, by two to four times.

Two things worth taking from it. The **shape of the hazard barely matters**: climbing, falling and
a mixture of two populations all land within a few thousandths of the exponential row, which is
what a statistic built on a score process ought to do and had not been checked. And **coarse
recording makes the test markedly more conservative** — times rounded to the nearest month put
the formula at 0.32 where the simulation says 0.10, because tied event times collapse the
candidate grid the search chooses from and the statistic it reaches is smaller. That is safe but
not free: a real change in a cohort recorded by the month is likelier to be missed than one
recorded by the day, and the config now says so.

Still not tried: a predictor that itself drifts with the clock. That is not a null in the usual
sense, since the model is then wrong rather than the effect absent, and decision 164 already has
the warning for it.

## 233. A file that holds its channels and its moments in one stack

A multi-channel time lapse is written as one stack of plain pages: every moment of the first
channel, then every moment of the second. Until now NEXUS could read channels against depths
(decision 159) but not channels against moments, and the difference was not a missing feature so
much as a wrong answer waiting to happen: nothing in the manifest said the two axes were there,
`read_planes` handed the tracker all sixteen pages of an eight-moment two-channel file, and every
object was followed twice, once in each stain, with each run cut in half where the stack steps
from the last moment of one channel to the first moment of the next.

Measured on three generated lapses of ten discs in three fields, against the planted tracks:
every plane read as a frame reports **70, 72 and 66 tracks against 36, 37 and 38 planted**, while
the moments of one channel report **37, 37 and 38**. The median step reads 3.87 against 3.81 and
the straightness 0.96 against 0.98, so the measurements look entirely reasonable either way. The
count is the only thing that gives it away, and only against a planted answer. That contrast is
the test.

`Imaging.moments_per_channel` states how many moments each channel holds, `plane_order` says which
axis runs first as it already did for depths, and `time_index` says which moment the still
measurements describe. The moments are not flattened and cannot be: a mean of a moving object is a
smear, which the manifest has refused since decision 133. So the loader reads the channels of the
stated moment and nothing else, and object tracking reads every moment of the channel the run
segments on, which `ImagingResult.frames_channel` records and the report names in words.

Four things are refused rather than guessed at: depths and moments stated together (three axes in
one stack, which nothing here reads), `moments_per_channel` without `planes_are: channel`, a lapse
with no `time_index`, and a projection beside it, since the channels of one moment are read as
channels and there is nothing left to flatten. A `time_index` past the end of the file is refused
by name.

The generator writes one with `interleaved_stain`, which records the stain as a channel of its own
at every moment rather than as a colour plane. Not checked against a file off a microscope, like
the CZI reader of decision 230: what is checked is the layout, and the arithmetic that follows it.

## 234. decontam's combined score, closed without code

decontam offers four ways to use its two pieces of evidence: the prevalence test against the
blanks, the frequency test against the DNA concentration, either of them, or both together
(Fisher's method over the two p-values). NEXUS reports the two separately, and decision 138 gave
an argument for that rather than a measurement: they fail in different ways. Here is the
measurement.

What was missing to make it fair was a contaminant that reaches only some of the cohort. The
generator planted the kit in every sample, which is what a reagent gives, and the prevalence test
can see nothing there — so any comparison was between one working screen and one blind one.
`SyntheticMicrobiomeConfig.contaminated_share` now lands the contamination in that fraction of the
samples, drawn at random, as handling does.

Eight cohorts of 80 samples and 150 taxa a row, five planted contaminants each, p below 0.1,
reading **found of 40 / falsely called**:

| lands in | prevalence | frequency | either | combined | both | share of reads |
| --- | --- | --- | --- | --- | --- | --- |
| every sample | 0 | 31 | 31 | 31 | 0 | **40 / 0** |
| 70% | 1 | 19 | 19 | 15 | 1 | **40 / 0** |
| 50% | 7 | 10 | **12** | 11 | 5 | **40 / 0** |
| 30% | 11 | 1 | 11 | 9 | 1 | **40 / 0** |

Three things come out of it. The two screens genuinely do swap places: the frequency test carries
a reagent contaminant and loses a sporadic one, and the prevalence test the other way round, which
is the argument for having both. **The combined score is never the best rule** — at every level
the plain minimum of the two matches or beats it, because Fisher's method spends half its weight
on whichever screen is blind in that regime. Requiring both is worse again, and at the one regime
that matters most, reagent contamination, it finds nothing at all.

The third is the one worth remembering: the **share of the reads**, which is not a decontam test
and not a p-value, finds every planted contaminant at every level with no false call among 1,160
chances. It is in the engine already, beside the two scores. So the honest handling is what is
there: report the pieces of evidence separately and let a reader see which one is speaking. A
single fused number would have hidden exactly the regime it came from.

Not claimed: the share of the reads is this clean because the generator's blanks hold the
contaminants and nothing else, which is what a blank should hold and is not what every real blank
holds. Against a real study's controls the ranking of these rules could differ.

## 235. A picture of the contamination screen

Decision 234's measurement said the share of a blank's reads finds every planted contaminant where
the two published tests each find some, and the obvious next question is whether that holds on a
reader's own study rather than on this generator. Nothing in the run let them check: the result
carried the taxa that were flagged and nothing about the taxa that were not, so there was no way
to see how far apart the two sit.

`MicrobiomeResult.contamination_screen` now carries every taxon the blanks could score, flagged or
not, up to 2,000 of them, and `contamination_screen` in `nexus/figures/specs.py` draws each one's
share of a blank against its share of a sample on logarithmic axes, with equal shares as a dashed
line. A contaminant sits above that line whether it is in every sample or in a few, which is the
property the prevalence test does not have. **43 figures.**

A taxon in neither the samples nor the blanks is drawn at the screen's own floor of 1e-06, because
a logarithmic axis cannot place a zero. That is labelled on the figure rather than quietly done.

Found by rendering, as usual: a logarithmic axis draws a gridline at every minor tick, so six
decades came out as a grey mesh with the points lost in it. One line a decade, passed as explicit
axis values.

## 236. The comparison against a featureless model needed a margin

Four of the day's null sweeps turned up the same thing: with the activity shuffled, so that nothing
about a compound's structure relates to it, one permutation in twelve was reported as a model that
had learnt something. Chasing it down, the run scored −0.006 where a model with no features at all
scored −0.024. Both are below zero, which in r² means worse than predicting the training mean, and
the engine called the difference between them a finding.

The rule was `mean > baseline` with no margin, beside `mean > max(shuffled) + 0.05` for the shuffle
comparison, which does have one. The two now share `CLEARLY_BETTER = 0.05` in the activity engine.

What it costs: nothing measurable. On a planted cohort the model scores 0.557 against a baseline of
−0.267, and on the classification task 0.984 against 0.500, so the margin is nowhere near the real
findings. The permutation that used to claim one no longer does, and that cohort is now a test.

Worth saying plainly, because it is the reason the fault lived this long: the flag was only ever
checked on a target with a real relationship and on one shuffled cohort that failed both
comparisons. It took sweeping the settings against many null cohorts to find a cohort that failed
one comparison and squeaked past the other.

## 237. Every refusal a config promises is now run once

A branch-coverage pass over the whole suite (1,504 tests, 94 per cent of branches) showed 27 lines
in the config validators that no test ever reached. All but one were `raise` statements: refusals
the configs promise and nothing checked. A refusal nobody runs can be broken by an edit and stay
broken, which is the same class of fault as decision 220's dropped branch — the configs are simply
accepted and the engine does something nobody asked for.

`tests/unit/test_refusals.py` now runs each of them once, as a table per config: the activity
engine's featureless request, the biomarker engine's repeated models and covariates, the imaging
engine's half-named group comparison, one-channel bleed matrix and plane projection without a plane,
the microbiome engine's condition order and covariate and factor and gradient clashes, and the
survival engine's repeated competing values, breaks, groups and time-varying covariates. Four
manifest-level refusals went into `tests/unit/test_manifest.py`, where the manifest tests already
live: a structure set holding a file that is not a structure, a gallery carrying a measurement
block, a non-gallery carrying an imaging block, and a microbiome table whose scale is not counts.

**One of the 27 was unreachable.** The multi-channel time lapse added in decision 233 refused a
projection beside it, but the general rule a few lines above — planes that are channels are not
flattened by a projection — always fires first, because a lapse cannot also carry depths. The
specific refusal is deleted and the general one, which says the right thing anyway, now speaks for
both. Decision 233's claim that a projection is refused still holds; it is refused somewhere else.

## 238. A legend says only what the picture holds

Decision 224 narrowed one figure's colour scale so that a run where nothing shrank was not offered
a colour for shrinking. The same fault was in five more, and it was found by asking every figure
the question at once: for each colour scale with a written-out domain, are all of those names
actually in the data behind the picture?

Five were offering a colour nothing used. The survival assumption plot offered "no, the ratio
moved" where nothing moved; the sample quality plot offered "unusual profile" where every sample
was ordinary; the compound property space offered one, two and three rule-of-five violations where
everything passed; the activity fit offered "outside it" where every compound was inside the
domain; and the differential taxa plot offered "reported in blank controls" where there were no
blanks. A colour for a state that did not happen reads as a state nobody noticed.

`_shown(domain, colours, values, field)` in `nexus/figures/specs.py` keeps the pairs whose name
appears in the rows and drops the rest, so a category keeps its own colour wherever it appears and
the legend shrinks to what is drawn. With no rows at all it keeps everything, because an empty
picture is not evidence that a state is impossible.

The check that found it is worth keeping as a habit rather than a test: walk a figure's spec for
colour scales with a listed domain, and compare that domain against the distinct values of the
field in `data.values`. It runs over every figure of every finished run in a few seconds.

## 239. A picture of the design, not only a number for it

The quality block has carried Cramér's V between batch and group since the biomarker engine
landed, and the run warns above 0.6. A number between 0 and 1 is a poor way to say "batch 1 is
your controls and batch 2 is your cases", which is what a reader needs to see before believing
anything the run reports.

`group_balance` draws one bar per batch, stacked by group, with the association in the subtitle.
It needs `QualityReport.group_batch_counts`, a crosstab of batch against the named group, **zero
cells kept** — a batch holding none of one group is exactly the thing worth seeing. It is offered
between `feature_distributions` and `sample_quality` for a discovery run, and only where two or
more batches are named. **44 figures.**

The old next-steps line asked for a fourth ring chart "where a cohort's samples fall between groups
and batches" and answered itself: a stacked bar answers it better than an angle. That is what this
is; the line is struck.

Three drawing choices, each from looking at it rendered. The bars get one step of width each
(56 px) rather than the container, because three batches across a page are slabs. The band padding
is set, or the bars touch and read as a histogram of a continuous thing. And the top of the scale
is pushed past the tallest bar by 8 per cent, because a whole-number tick step nices the domain to
the tallest bar exactly and draws it flush against the frame, which reads as a bar cut off.

## 240. Who may reach what, checked route by route

The access tests covered seven endpoints by name for the no-key case and a handful of project
grants. There are 41 routes. The same reading that found the untested refusals (decision 237) asked
the same question here: which doors has nobody tried?

Two tests now answer it. The first walks **the app's own route table** — every path and method in
its OpenAPI document, with path parameters filled in — and asserts each one answers 401 with no
key, except the two probes. Walking the table rather than listing paths means a route added later
is covered without anyone remembering to add it here, and the assertion is that authentication
comes first: a caller with no key must not learn whether what they asked for exists, and must not
have their body validated either. 39 pairs of route and method pass it.

The second makes a project, two runs and a note, then tries every door into them with a writer key
that has no grant to that project: the run, its results, report, figures, a single figure, a table,
its entities, its export, a rerun, the note, the note's history, an edit and a delete, and the
comparison, comparison export and study routes. All 15 are refused with 403, which is what the
engine notes have claimed since the entity index landed and what nothing checked in one place.

**Nothing was found open.** Two shapes of bounded answer were, and are now pinned because they
differ: asking for the notes of a run you cannot see comes back empty, while asking for the runs of
a project you cannot see is refused outright. Neither says whether the thing exists, which is the
property that matters; left as they are rather than churning the API for symmetry.

## 241. Two figures that were legible in the spec and not on the page

Found by rendering all 41 demo figures and going through them by eye, which is the only check
that has ever caught a fault of this kind.

`cluster_tree` drew its leaves as filled points in the pale grey used for a compound that joined
no cluster, at size 36 on a white panel. The thirty compounds on their own were effectively
invisible while the legend promised the category. They are now outlined in the ink colour at 0.6
units, which makes every leaf findable without changing what the colour means.

`survival_curves` took its legend from the layer stack, and the band underneath each curve is
drawn at 0.14 opacity, so the swatches came out as pale squares to be matched against solid
lines. Suppressing the legend on the band and the censoring ticks removed it altogether, because
the line layer inherits its colour from the shared encoding and contributes nothing of its own.
The fix is on the shared legend instead: `symbolOpacity` 1 with a stroke symbol, so the swatch is
a line segment in the line's own colour.

Both are now pinned by unit tests, since nothing else would notice either coming back.

## 242. A map of distances is drawn to the data's own shape, not the container's

The ordination, the distance map and the two projections put two axes in the same units and then
tell the reader, in the note, that only the distances between points mean anything. Every one of
them was drawn `width: "container"` with a fixed height of 320, so the panel stretched one axis
against the other by whatever the screen happened to be. In the demo cohort the microbiome
ordination came out 1.4 times wider per unit than it was tall, which inflates the separation
along axis 1 — the axis a reader is most likely to take as the finding.

`_isometric(spec, values, across, up)` now gives those four figures a fixed 640-pixel width, a
height that matches the data's own aspect, and explicit domains with a 6% margin. A very flat
cloud shows more of its short axis rather than being squashed into a letterbox (floor 200
pixels), and a very tall one widens instead of running off the page (ceiling 520).

The cost is that these four stop filling their container. That is the right way round: a bar
chart can be any width without lying, and a map of distances cannot. A unit test pins pixels per
unit equal on both axes to within a hundredth.

## 243. Three more things the rendered figures showed and the specifications did not

The volcano drew its false discovery line from the smallest fold change to the largest, so the
line stopped short of both edges of the panel. A threshold holds everywhere, and one that stops
reads as one that only applies where it was drawn. It is a rule across the panel now, by the
`x: {"value": 0}` / `x2: {"value": "width"}` pattern that `diversity` already needed.

The volcano also wrote every name at the same offset above its point, so two features with
nearly the same q-value had their names on top of each other — which is exactly the pair a
reader most wants to tell apart. Names now alternate above and below by rank in q, which pulls
neighbours apart without moving any point. It is deterministic, so the same run draws the same
picture. That adds an `Under` column to the figure's exported rows, as `Label` already does.

`substitution_effects` left its x domain to Vega, which fits the data exactly, so the widest
standard-deviation rule ended on the frame line and read as one that had run off the edge. The
new `_roomy` helper gives a quantitative domain 5% of its own span at each end. This is the same
fault decision 239 found at the top of a bar chart; `_roomy` is where any further case should go.

## 244. A diagonal that is not at 45 degrees is not a line of agreement

Decision 242 fixed the maps whose two axes hold the same units. The same reasoning reaches
further: any figure with a diagonal reference line is asking the reader to compare a distance up
against a distance across, and all three of ours were drawn `width: "container"` with a height of
320, so the line came out at roughly 24 degrees.

`activity_fit` was the worst of them, because its line is labelled a perfect prediction and the
whole figure is about distance from it. It now shares one domain between measured and predicted
and is drawn square, which also makes visible what was hidden before: the predictions span less
than the measurements, so the cloud is flatter than the line. That is the honest picture of an r2
of 0.395. `roc_curve` and `calibration` are drawn square too, so the chance line is at 45 degrees
and the area under the curve can be read as an area.

`differential_taxa` gained a `_roomy` domain for the same reason `substitution_effects` did: its
bars run both ways from zero, so neither end is anchored and the longest one landed on the frame.

## 245. Points drawn half outside their panel, and a figure in the wrong palette

`hazard_over_time` draws a point per event, and a point sits on its value rather than beside it,
so the earliest event and the lowest residual were cut in half by the frame. Both axes of its
facet now carry 8 pixels of scale padding. The clipped points were not a small number in this
cohort: one residual at 54 months was invisible as a point and read as a smudge on the axis.

`feature_distributions` was drawn in `palette.MANY`, the blue and orange reserved for the
many-cluster case, so the same two groups were teal and amber in every other figure of the
report and blue and orange in this one. It uses `_range_for` now, like the rest. Its colour
domain was also in the data's own order while its x axis was alphabetical, which put case on the
left and case second in the legend; sorting the domain fixes both at once and, by accident of
the usual group names, makes case teal here as it is in the survival curves.

Its subtitle also ran two sentences together, because the scale description it quotes does not
end in a full stop and nothing added one.

## 246. A stacked histogram is not two distributions

`object_sizes` drew both groups as one stack. The lower group reads fine; the upper one does
not, because each of its bars starts where the lower group's ended, so its outline is the sum of
two distributions rather than its own shape. In the demo cohort that hid the thing the figure
exists to show, which is whether the objects in one group are larger.

The obvious fix does not work: `xOffset` needs a band scale and this axis is binned, so asking
for it silently leaves the bars on top of one another at 0.75 opacity, which is worse — the
overlap reads as a third category. Each group gets a panel instead, sharing both scales, so the
two are read off the same ruler with their own baselines. The note says so in words.

Two things learnt in passing. A facet child left at `width: "container"` makes Vega ignore the
facet's `columns`, so a facet child here gets a width of its own. And `object_sizes` was picking
its group colours by the order the objects happened to arrive in, with no domain named; it is
sorted and named now, as `feature_distributions` was in decision 245.

## 247. A log axis niced to whole decades can bury the whole measurement

`image_quality` plots focus against signal to noise over the images of a set, and its subtitle
says plainly that neither has an absolute scale, so the figure is only about which images of
this set are worse than which. The focus axis is logarithmic, and a log scale nices its domain
out to whole powers of ten. In the demo set the focus runs from 0.00235 to 0.00251, so the panel
spanned 0.001 to 0.01 and every image sat in one vertical line a few pixels wide. The only thing
the figure was for was invisible.

`nice: False` with pixel padding instead. The same set now shows what it had to say: focus and
signal to noise trade off against each other, and the case images are the sharper and noisier
ones. Its lowest point was also drawn half outside the frame, which the padding fixes, and its
group colours were taken in the order the images arrived rather than from a named domain.

Worth remembering beside decision 235's log-gridline note: on a log axis, check the domain as
well as the ticks, because `nice` is on by default and a set inside one decade loses everything.

## 248. The network pictures counted groups that were not in them

`_network` sized its colour range from every group the run found, not from the groups whose
nodes are actually drawn. In the demo compound set five scaffolds exist and two of them hold a
pair above the similarity threshold, so a picture of four points was given the eight-colour
Okabe and Ito scheme and came out blue and orange while the rest of the report was teal and
amber. The same figure named no colour domain at all, so which scaffold got which colour
depended on the order the nodes happened to arrive in.

Both now come from the drawn nodes, sorted by `_cluster_order` as the distance map already does.
This is decision 238's rule one level up: there the fault was a legend entry nothing used, here
it was the whole scheme being chosen for things that are not in the picture.

The three networks also all labelled their legend "Group" while their entries read "scaffold 3"
and "cluster 1". `_network` takes a `group_name` now: Scaffold, Cluster, and for the literature
network, which splits terms into rising and steady, "Over the years".

## 249. A histogram of one value, and a legend arguing with its own entries

`sequence_lengths` drew a histogram of a set in which every sequence is 150 residues. One bin
covering the whole domain is a solid rectangle of teal filling the panel, which looks like a
rendering fault and says nothing. It draws nothing now when the shortest and longest sequence
are the same length; the lengths are in the run's own table either way, and a set with no spread
has no distribution to show.

The structure comparison's map was titled "Fold" and labelled its points "Cluster 1", "Cluster
2" and "Own fold", so one picture used two words for one thing. The engine says Fold throughout
now, which also agrees with the lone structures it already called "Own fold".

## 250. A group keeps its colour across a report

Six colour scales were still written `{"range": [ACCENT, CONTRAST, MUTED]}` with no domain, so
Vega handed the colours out in whatever order the rows happened to arrive in. A reader going
through one run's figures could find the case group teal in the ordination and amber in the
diversity plot, with nothing to warn them. `_named(values, field)` builds the domain from the
rows, sorted by `_cluster_order` so batch 10 follows batch 9, and takes only as many colours as
there are groups. It is now on the projection, the ordination, the diversity plots and the
sample-quality panel, beside the figures that already had it.

Two more from the same pass. The diversity figure titled itself from the result's own field
name, so one of them read "Observed_taxa diversity by group" with the underscore in it;
`_said` does what the name needed. And it had no scale padding, so the highest and lowest
samples were drawn half outside the frame, as the Schoenfeld panels were in decision 245.

The precision-recall curve is drawn square, for the reason the ROC curve beside it is: two
pictures of the same model over the same 0 to 1, at two different shapes, read as two different
kinds of thing.

## 251. The synthetic protein families are all one length, which is why a figure had nothing to draw

Decision 249 stopped `sequence_lengths` drawing a histogram of a set with no spread. That was
the right call for the picture, but it left the demonstration without the figure, and the reason
was the generator rather than the figure: `generate_proteins` mutated every member of a family
at a fixed length, so twenty sequences were all exactly 150 residues. Real families differ by
insertions and deletions, and the figure's own subtitle warns that a local alignment between
sequences of very different length scores well on a short shared stretch — a warning this data
could never trigger.

`SyntheticProteinConfig.length_spread` draws each member's length around the family's and trims
or extends it. It defaults to 0 and nothing is drawn from the generator when it is 0, so every
cohort made before this is byte for byte what it was; a test pins that both ways. The demo asks
for 25, and its sequences now run 126 to 213 residues with a median of 159.

Both count histograms also offered half a sequence and half an object on their axes, which
`tickMinStep: 1` settles.

## 252. The same pass over the written reports, which nobody had read end to end either

Reading all 41 figures found twenty faults, so the reports got the same treatment: all ten that
`nexus demo` writes, dumped to disk and read line by line. Six faults, none of them wrong
arithmetic, all of them a sentence that misleads the person reading it.

A model with one term said "Over all 1 terms together", and the hazard figure's subtitle said
the same. `many(count, thing, plural="")` in `nexus/engines/reporting.py` is the general fix for
a count beside a noun; `_over` in the survival engine handles this one, because "together" is
wrong for a single term whatever the plural does.

Seventeen lines across five reports ended in a bare colon, because a setting holding an empty
list rendered as nothing after the `-`. A setting that holds nothing now says `none`. Zero still
prints as `0`: zero is a setting, not an absence.

The imaging report said eight measures differed where two did, counting the comparisons instead
of the ones that passed, and its table was in whatever order the measures were defined in, so
the two that passed were the first and the fourth rows with nothing marking them. The table is
sorted by q now and the sentence says so. The measure-differences figure's note no longer
hardcodes "eight" either.

The survival report wrote `None.` for an empty warnings list where the other seven engines write
`- None` through `bullets()`. A study report concatenates engine reports, so that difference was
visible in one document.

## 253. The terminal tool's own help, which is the only description of it anybody reads

The same reading applied to `nexus --help` and every command under it. 51 of 79 arguments carried
no help at all, so `nexus synth --help` listed `--features` and `--subjects` and said nothing
about what either counts, and the positional `output` was never described anywhere. Every
argument has a line now, and each command repeats its one-line summary as a description, so the
help of a single command stands on its own instead of only making sense in the top-level list.

`--length-spread` was missing from `synth-proteins` as well: decision 251 added it to the
generator and to the demonstration, but a person at the terminal could not ask for it.

The test walks the parser rather than listing the commands, as decision 240's API sweep walks the
OpenAPI document, so a command added later is covered without anyone remembering this. It fails
on the parser as it stood before this change, which is how I know it is checking something.

## 254. A page size the route answers 422 to, and 34 filters that said nothing

Reading the API's own documentation the way the reports and the command help were read. Every
route had a summary or a docstring already, but 34 query parameters had no description at all,
so the OpenAPI document listed `?modality`, `?since` and `?project_notes_only` as bare names. They
are written now, mostly from the sentence the route's docstring already carried.

The reading also found a contract that contradicts itself. `Limit` is declared as
`Query(ge=1, le=100)`, and two routes default to 200: the activity feed, which a watching page
wants in one go, and a run's entities. FastAPI does not check a default against its own
constraints, so both routes answered a caller who asked for 200 with a 422 while handing 200 rows
to a caller who asked for nothing. Those two take `WideLimit`, capped at 200, rather than keeping a
hundred-row ceiling they default straight past; nothing that worked before stops working.

Both tests walk the OpenAPI document. The page-size one asks of every parameter at once whether
its default is a value it accepts, which is the sort of question worth asking in one place rather
than route by route.

## 255. The settings a person fills in, 79 of which said nothing

`SurvivalConfig` describes all 25 of its fields. The other eighteen configuration schemas between
them had 79 fields with no description at all, so the API's own documentation offered
`permutations`, `dispersion` and `affected_taxa` as bare names with a range and no meaning. These
are what somebody types to ask for a run, and a misread setting is a wrong answer rather than an
error, so they are the last place in the project that should be guessing games.

All 79 are written now, in the voice the survival config already used: what the setting does, in
the units it is in, and for a seed, that the same one gives the same answer. Reading each one
against its use also caught a description I had written wrongly a minute earlier —
`max_objects_per_image` sounded like a refusal, and what it really does is keep the largest
objects and warn that the image hit the limit.

The test walks the package for classes whose name ends in `Config`, so an engine added later is
covered. It deliberately does not swallow an import error: a module of this package that will not
import is worth failing on.

## 256. Seventeen terms of twenty rising, in a corpus where nothing rose

The option sweeps of decision 236 covered the four engines that call a finding with a p-value.
The literature engine makes a claim of its own that no p-value guards: a term is reported as
rising when its share of the records went up by at least five percentage points from the split
year. A share taken over thirty records moves five points when one record moves.

Measured, on corpora whose years are drawn independently of their words, so that nothing is truly
rising: **60 records, a median of 17 terms reported rising out of a vocabulary of 20**; 120
records, 11; 300 records, 7 or 8; 800 records, 1 or 2. The report called this list "Terms that
rose", and at a plausible corpus size it was a list of almost every term in it.

A term is now reported as rising only if the change is at least five points **and** its records
before and after the split differ by more than the counts alone would give: Fisher's exact test on
the 2x2, corrected over every term counted, reported at q below 0.05. Both, not either, because
the change has to be large enough to mean something to a reader as well as unlikely. `TermCount`
carries the p and q, and the rising table shows the q.

Re-measured on the same null corpora: **0 rising terms at every size** (one cohort of 96 produced
one). Priced against a planted rise of 80 percentage points: still called in 8 of 8 cohorts at 60,
120 and 300 records. A moderate planted rise of 40 points is called 3 of 8 at 60 records and 8 of 8
from 120 up, which is the honest answer — in sixty records a thirty-point move is not
distinguishable from the counts.

The imaging engine was swept the same way in the same sitting and came out clean: 48 accepted
combinations of smoothing, background flattening, border exclusion, object parting and flat-field
estimation, over 6 cohorts with nothing planted, called 20 of 2,304 comparisons at q below 0.05,
which is under the 5% the correction promises. No combination called more than 2, and all 20 trace
to one cohort and the shape measures. Nothing to fix there.

## 257. The same-fold warning covered one of the two ways residues are paired

Sweeping the structure engine's thresholds against cohorts of unrelated generated folds, the
same way the imaging and literature engines were swept. At the defaults nothing is called, which
is what `test_unrelated_folds_are_not_called_the_same` already pins. Raise `max_rmsd` from 3 to 6
and sequence pairing calls 2 of 12 reported pairs the same fold; structural pairing calls some in
every one of the 48 combinations tried.

The engine already says the right thing about this — a warning that the 0.5 threshold was
calibrated on whole domains and that at this length part of one chain superposes onto part of
another without the folds being related. It only said it for `pairing="structure"`. The threshold
it is about is the TM-score, which both pairings are judged on, so it is said for both now.

The thresholds themselves are unchanged. 0.5 is the published convention and the engine applies
it correctly; moving it to suit a generator would be fitting the measurement to the data.

What the sweep really measured is the generator, and it is worth writing down: the TM-score of an
unrelated pair does not fall as these chains get longer. 48 residues gives a median of 0.33 and
168 residues 0.43, with 11 to 17 per cent of unrelated pairs at or above 0.5 at every length,
because every fold is built from the same kind of straight segment. Real unrelated proteins sit
near 0.17 and fall with length. So this generator is a weak null for fold identity, and a test
that leans on it is pinning the default thresholds rather than the discrimination.

## 258. A column headed "Agrees" that was answering a different question

The activity engine reports what a single substitution did to the measured activity, and marked
each substitution consistent when `abs(mean_change) > sd_change`. The field's description said
"so the pairs agree in direction" and the property's docstring said "Every pair moved the same
way". Neither is what that arithmetic asks. Three pairs rising by 0.1, 0.1 and 3.0 all moved the
same way and are not called consistent; two rising by 2.0 and 2.2 beside one falling by 0.1 are.

Measured on 840 substitutions taken from shuffled activities, so that nothing connects a structure
to its number: 62 were called consistent and 51 had all their pairs moving one way, but they are
not the same 51 — **18 of the 62 held a pair that moved against the mean, and 7 whose pairs all
agreed were not called**. So nearly a third of the claims in that column were not the claim the
column promised.

Both questions are worth asking, so both are reported. `Transformation` and `SubstitutionEffect`
gain `same_direction`, the count of pairs that moved the way the mean did, and the report's table
carries "Same way" beside a column now headed "Mean over spread", with a sentence saying they are
different questions and a substitution can pass one and fail the other. The rule itself is
unchanged: an effect bigger than its own spread is the more useful of the two, it was only
described as the other.

The same shuffled measurement says the flag is not noise: 62 of 840 substitutions, 7 per cent,
were called consistent with no structure-activity relationship in the data at all.

## 259. Every yes-or-no a run answers now says what it checked

Decision 258's fault was only findable because the claim had been written down and could be read
against the code. Twenty-eight boolean fields exist across the result schemas and a dozen of them
said nothing at all, so there was nothing to read against: `inside_domain`, `outlier`,
`passes_veber`, `same_scaffold`, `same_fold`, `suspect`, `applied` and three `converged` flags.

Each is written now, from its implementation rather than its name, and each says what the
threshold is and what the answer does not mean. `same_fold` is "the TM-score reached
min_tm_score, or where no TM-score could be taken, the RMSD stayed under max_rmsd. A convention
about a number, not a judgment about the two proteins." `outlier` names Iglewicz and Hoaglin's
3.5 and says it is a sample to look at, not one to drop. `inside_domain` says the model has seen
chemistry like this, not that the prediction is right.

The schema sweep from decision 255 covers both now: every configuration field, and every boolean
in any schema the package defines.

## 260. Seven runs whose figures could no longer be drawn

Counting the figures in the database for the sixth audit pass, seven microbiome runs from the 22nd
and 23rd of December raised `KeyError: 'test'`. `DiversityComparison.test` was added later with a
default of "Welch t-test", and a result stored before it exists simply has no such key. The figure
read `comparison['test']` directly out of the stored dictionary, and the line beside it already
read `comparison.get('unit', 'sample')`, so the care was there and had been applied to one field
of the two.

This is not only an old-data problem. The dashboard, the run export and the study archive all draw
from the stored result, so those seven runs were a server error waiting for somebody to open them.

Read with a default now, with a note saying why. Asked of every field in every engine's result at
once — drop one key the schema gives a default to, redraw, see what raises — this was the only one:
the other seven candidates the sweep offered turned out to be required fields whose names happen to
be defaulted in some other model. All 386 succeeded runs in the development database now draw, 1,289
figures in total, none failing.

## 261. A permutant carries a linker, and the cut it names is the linker's first residue

Decision 214 measured circular permutations on a generator that only rearranged a parent's
residues: the two chains held the same atoms in a different order, the old termini were left
unjoined, and nothing in between belonged to neither half. That is the easy end of the problem. A
real permutant is made by joining the old termini with a short stretch and cutting elsewhere, so it
is longer than its parent and carries residues that pair with nothing.

`SyntheticStructureConfig.permutation_linker` (default 0, at most 50) now builds that stretch:
interior points of a straight line between the old C and N termini, with the parent's residue order
carried through an `order` array so a linker residue can be told from a rearranged one when the
sequence is written. At 0 the generator does exactly what it did before, byte for byte, which is
what keeps every earlier cohort and every earlier measurement standing.

Two things were measured over ten seeds at each of linker 3, 6 and 12, against a parent with no
linker:

- Every permutant is still found. The coverage gate of decision 214 opens on all of them; the
  extra residues make the ordered alignment worse, not better, so nothing is lost.
- The residue the engine names sits **four residues late** wherever there is a linker at all,
  against one residue early with none. The offset does not grow with the linker, so it is the
  alignment's window and not the linker being swallowed.

The truth the generator records is the linker's FIRST residue, not the rearranged second half's.
Nothing in a coordinate file marks a linker as a linker, so the first residue that stops following
the parent's order is all an aligner can see, and it is the only cut worth asking the engine for.

What is still not claimed: these are generated folds joined by a straight line. A deposited
permuted pair still has to be fetched and tried.

## 262. A list cut to a cap says it was cut, and a screen that doubts everything says that too

The contamination screen had never been run on blanks holding no kit, because the generator writes
blanks only beside planted contaminants. Two nulls were built by hand, six cohorts each, over nine
threshold combinations: blanks drawn from the samples' own mean composition at a blank's depth, and
blanks holding a few hundred reads spread evenly, which is what a clean blank really looks like.

At the defaults the first kind doubts 4 to 14 taxa of 120, a few per cent, which is the price of a
screen meant to warn rather than to decide. The second doubts more than 40% of the table at every
combination tried. That is not a fault in the rule: a handful of reads spread over many taxa really
is a large share of a blank and a small share of a sample, and decontam behaves the same way. It is
a fault in what the run then says.

Two things were wrong with what it said.

- `suspected_contaminants` and `concentration_suspects` were cut to 50 in the result itself with
  nothing recording the cut. A run that doubted 57 taxa reported exactly 50, and the report's
  table was the whole of what a reader could see. The counts before the cap are now carried as
  `suspected_contaminant_count` and `concentration_suspect_count`, both field descriptions say the
  list is capped, and each report paragraph names the real number and says the table holds the most
  doubtful of them. The differential-abundance table has said this since it was written; these two
  had not.
- Nothing distinguished a screen that found five suspects from one that doubted half the table.
  Past a quarter of the taxa the blanks could score (`_SCREEN_DOUBTS_TOO_MUCH`), the run now warns
  that a blank read too shallowly looks like this as much as a dirty kit does, and says to compare
  the depths before reading the list as contamination.

Also fixed: the comment about uneven read depth sat above `_REPORTED_CONTAMINANTS` instead of
`_UNEVEN_DEPTH`, five lines below, so both constants read as something they are not.

## 263. Every list a run cuts to a cap now says how long it really was

Decision 262 found one list cut in silence. The same question was then asked of every cap in every
engine: when the result keeps only the first N, does anything downstream know N was not all of
them? Three answers were already right and four were not.

Right already: the imaging objects (`reported_objects` beside `object_count`) and tracks
(`track_count`, "tracks found, before the reporting cap"), the microbiome differential table (which
says in the report that at most 50 rows are shown and keeps the whole table in differential.csv),
and the literature co-author groups (`coauthor_group_count`).

Fixed here:

- **The activity cliff sentence was counting the rows of a list already cut to 25.** A run with 203
  pairs moving the activity by more than the threshold said "25 pairs move activity by more than
  0.5". That is a wrong sentence, not a missing one, and an ordinary generated cohort of six series
  reaches it. `MatchedPairs.cliffs_found` and `substitutions_found` now carry the totals, and both
  paragraphs name them.
- The literature term links and look-alike duplicate groups were capped with no total and no field
  description. `duplicate_group_count` now carries the total, the duplicates paragraph says when
  the list was cut, and the co-occurrence paragraph names how many pairs there were.
- A survival curve's steps are capped at 400, which a cohort of a few hundred subjects reaches.
  The drawn curve simply stopped early. `GroupCurve.step_count` carries the number of times the
  estimate changes, and the field description says the curve stops early where the cap bit.

The pattern worth keeping: a cap is a reporting decision, and a reporting decision that the reader
cannot see is indistinguishable from a measurement.

## 264. A long study's curve is thinned over the whole follow-up, not cut off part way

Decision 263 recorded that a survival curve past 400 changes stopped early. Carrying the count was
the smallest honest fix; it was not the right one. A curve that ends at the 400th of 1,361 changes
is wrong over the rest of the follow-up, and a reader of the figure cannot see that it ended early
rather than flattened out.

`_kept_places(total, cap)` now spreads the kept changes evenly with `np.linspace`, keeping the
first and the last. The curve then covers the whole study and loses detail in the middle instead of
losing the end. Measured against the estimate at every time it really changes: **the worst gap is
0.0032 at 900 subjects (609 changes) and 0.0038 at 2,000 subjects (1,361 changes)**, against a
truncated curve, which simply had nothing to say past its cut. Censoring marks are thinned the same
way.

Thinning is only acceptable if the full thing is still reachable, so the engine now writes
`curves.csv` — every change of every curve, group by group — served at
`/api/v1/runs/{run_id}/tables/curves.csv` as the biomarker engine's differential.csv is. A run
whose curve was thinned says so in a warning, the report's "Each group" section points at the
table, and the figure's subtitle names the thinned curves. The result's `step_count` says how many
changes there were.

The rule this follows, from the project's own brief: a visualisation may sample, but it must say
so and must preserve access to the underlying data.

## 265. The objects a result carries are taken from every image, not from the first few

The same question as decision 264, asked of the imaging engine: the objects arrive image by image
and the result kept the first 2,000 of them. Measured on 30 images of 120 objects (3,707 objects in
all), **those 2,000 came from 16 of the 30 images and the other 14 were absent from the result
entirely**. Every object-level figure — the size histogram, the brightness against position in the
frame — is drawn from that list, so in a grouped study a figure could be of one group's images
alone, while the count beside it said 3,707.

`_thinned_objects` now steps evenly through the whole set, which gives each image a share in
proportion to its objects: all 30 images keep 50 to 76 places. `object_sizes` does the same with
its own 5,000 limit and names the real total in its title, and the field description, the report's
Set section and the figure's subtitle all say the drawn objects are a sample taken evenly across
the set. `field_position` had already been written this way, which is where the pattern came from.

Worth stating plainly, because it is the reason this was survivable: **the per-image measures and
every comparison between groups are computed on all of the objects.** The cap was only ever about
what a result document carries, and no finding moved. What was wrong was that a reader of the
figures was looking at the first images and had no way to tell.

## 266. The outlier flag is calibrated, and the correlated pairs say what they were chosen among

Two small things in the biomarker engine, both from asking what a claim rests on.

The sample quality report calls a sample an outlier by the modified z-score over 3.5 (Iglewicz and
Hoaglin), which is a published rule correctly applied, but it had never been run against a cohort
with nothing odd in it. Measured over 12 cohorts of each size, nothing planted: **0 of 240 samples
flagged at 20 samples, 0 of 720 at 60, 3 of 2,400 at 200** (0.1%). Against a sample shifted by half
a log2 unit it fires in 10 of 12 cohorts, and by a whole unit in 12 of 12. So the flag is quiet
where it should be and finds what it is for; nothing changed but the measurement is now a test.

`CorrelationResult` carried `features_considered` and said nothing about it anywhere. The pairs are
the most correlated among the 200 most variable features, which reads as the strongest pairs in the
dataset and is not the same claim. Both fields now say so, including that a pair elsewhere can be
stronger and that nothing there was tested against a null.

## 267. The closest pairs say how many pairs there were

The last cap of decision 263's sweep, found by reading the regenerated demo reports rather than the
code: the compound report's "Closest pairs" section said only "at most 50 rows are shown", with no
sentence of its own, and `CompoundResult.neighbours` is itself cut at the run's
`report_neighbours` (500 by default). So a set with 4,000 pairs above the similarity threshold
reported 500 and showed 50, and nothing anywhere said which number was which.

`neighbour_count` carries the pairs above the threshold, the field descriptions say the list is
capped, and the section now opens with how many pairs passed out of how many were compared, naming
the cap where it bit.

This closes the capped-list family: the four engines with a cap on a result list now carry the
total beside it, and the three that already did are unchanged.

## 268. The commands that need the network, and the provenance fallbacks, are covered by fakes

The sixth audit named `apps/cli.py` (86%) and `nexus/experiments/provenance.py` (85%) as the lowest
covered modules. Reading the lines no test reached, as decision 237 did for the
validators, they turn out to be two kinds of thing.

Six command handlers — PubMed, ChEMBL, GEO, MGnify, PDB and the reference import — can only run
where a connector's host is reachable, which the test machine's network did not allow. Each of them
reads attributes off the fetch result and prints a summary; a renamed attribute would have shown up
as a crash in front of whoever ran the command, with no test between. `tests/unit/
test_cli_fetch_handlers.py` stubs the fetch function and checks what is printed: the counts, the
things left out, the licence line, the per-entry detail, and the "and N more" when an import
skipped more entries than it lists. The fetch itself stays covered by the connector tests.

The provenance fallbacks are the other kind: no git on the machine, a git that fails, a package
that is not installed. All three are reached by monkeypatching, and all three must leave a run
alone rather than raise, because a run that loses its result to a missing `git` has lost it to
nothing.

`apps/cli.py` is at 93% and `nexus/experiments/provenance.py` at 100%. What is left in the CLI is
mostly single lines in handlers that write files and print one number.

## 269. The deployment settings describe themselves too

Decision 255 wrote a description for every field of every `*Config` model and a test that walks the
package to keep it that way. `Settings` is a configuration model in everything but its name, so the
sweep never looked at it: ten of its fields were bare, including both rate limits, the storage
quota, the hosts the API answers to, the origins a browser may call it from, and what `enable_gpu`
does with each of its three values.

These are the fields somebody deploying this reads, and three of them refuse things in ways a name
alone does not say: the wildcard is not accepted in `allowed_hosts` or `cors_origins`, `0` turns
the rate limit off but is refused for `ml_n_jobs`, and `production` refuses the development
database password. All ten are written now, and the test takes `_models("Config") +
_models("Settings")`, so the same gap cannot reopen under another name.

Left alone on purpose: `ComputeReport` and `GpuInfo`, whose fields are facts about the machine with
names that say what they are (`cpu_count`, `memory_free_mib`). A description there would restate the
name, which is the house style's definition of noise.

## 270. The E-value is honest, measured against sequences with no shared ancestry

The similarity search reports a Karlin-Altschul E-value with BLAST's published parameters for
BLOSUM62 at gap costs 11 and 1, over a search space that includes every pair compared. That is the
right formula applied to the right alignment (Smith-Waterman, local), but whether the number it
gives is the number of chance hits it claims had only ever been checked on one cohort with a window
from 1 to 30.

Measured on 10 cohorts of 60 sequences of 200 residues, drawn from the amino-acid composition of
real proteins and sharing no ancestry: **0.0 hits at E <= 0.1, 0.4 at E <= 1, and 5.3 at E <= 10**.
At 100 residues, 0.2 and 2.8; at 400, 0.2 and 5.2. So the E-value is a bound that errs low by
roughly half, consistently across lengths, which is the direction a reader wants and is what the
field description now says. The test's window is narrowed from 1-30 to 3-15 with the measurement
beside it, and it also pins that E <= 1 calls at most two pairs of sixty unrelated sequences.

## 271. A cluster says how much of it actually met the linking rule

Sequence clusters are single linkage at 30% identity and 70% coverage of both sequences. The
limitations have always said single linkage can chain proteins together, but a reader holding one
result could not tell whether a particular group was a family or a chain: `clusters` was a list of
names and nothing else.

Measured on ladders of six sequences each 42% mutated from the one before, so neighbours clear the
identity rule and the ends share nothing. Over four seeds the engine reported **one cluster of all
six every time, with 9 of its 15 pairs meeting the rule and the weakest pair in it at 0% to 27%
identity** — in one seed two members of the same cluster had no significant match between them at
all. The control is the generated families: 6 of 6 pairs linked in every cluster of four, over
three cohorts, so a real family is linked all ways round.

`ClusterLinkage` now rides beside `clusters`, one entry per group in the same order, with
`pairs`, `pairs_linked`, `pairs_unmatched` and `weakest_identity`; the report names those numbers
after each group. `chained_clusters` counts the groups holding a pair with no significant match,
and a warning names the worst of them.

Why `pairs_unmatched` rather than a share of linked pairs: the first version warned below half the
pairs linked, and the measured ladder sits at 9 of 15, which is over half and still a chain whose
ends share nothing. A pair with no match at all is the sharp fact — single linkage reached those
two through somebody else — and it needs no threshold to be chosen.

## 272. The same question asked of the other two single-linkage clusterings

Three engines cluster with single linkage, so decision 271's finding was asked of the other two.

**Compounds: clean, and already honest.** The default is Taylor-Butina, where every member is a
neighbour of its cluster's centre and a chain cannot form, which the docstring, the config, the
methods line and a limitation all say; single linkage is offered as a named alternative with the
chaining written into the field description; and average linkage reports each cluster's height.
Nothing to change.

**Structures: the same gap.** `cluster(pairs, names)` joins chains called the same fold under the
TM-score threshold, and nothing downstream said how much of a group was mutually matched. Measured
on five planted families of three, paired by shape, over four seeds: a cluster spanning several
families at every seed, and at seed 0 **all fifteen chains in one cluster with 49 of their 105
pairs called the same fold.** Part of that is the generator, whose unrelated folds are more alike
than real ones (decision 257), and the thresholds are unchanged for the reason given there. But a
reader of one result could not tell a family from a chain.

`ClusterLinkage` and `pairs_within` moved to `nexus/engines/clustering.py`, where the clusterings
themselves live, and the protein engine's richer version is now `SequenceClusterLinkage`, which adds
the unmatched pair count and the weakest identity. The structure result carries `cluster_linkage`
and `chained_clusters`, the report names the numbers beside each cluster, and a run warns, naming
the loosest group. The control is the recovered-folds test: a planted family is called the same
fold all ways round, so the warning stays quiet.

## 273. A co-authorship group is a chain of teams, and the run said the wrong reason

The fourth single linkage in the project is the literature engine's co-authorship groups: records
are joined when they share at least `minimum_shared_authors` authors, and the components are
reported. The report called them "Teams with more than one record in this corpus".

Measured on 40 records drawing five authors each from a pool of sixty, exact names, no namesakes:
**one group of 30 to 35 records, with 37 to 44 of its 435 to 595 record pairs sharing authors**, over
three seeds. Seven per cent of a "team" had authors in common. A six-record chain built by hand,
each record sharing two authors with the next and none with the one after, comes out as one group
with 5 of its 15 pairs linked.

There was already a warning when the largest group holds a tenth of the corpus, which is the right
thing to flag, but it gave the wrong reason: "it is probably several teams joined through common
names". Common names are one way this happens and were not happening at all in the measurement —
chaining through genuinely shared authors is the mechanism, and namesakes only make it easier. The
warning now gives both pair counts and names both mechanisms without choosing between them, which
also keeps it honest on the opposite case: a corpus of a hundred copies of one record is a complete
graph, 4,950 of 4,950 pairs, and calling that a chain would be as wrong as the old wording.

`coauthorships()` returns the members and the two pair counts; `coauthor_groups()` stays as the
two-field view so the tests that pin the grouping itself are untouched. `CoauthorGroup` carries
`record_pairs` and `record_pairs_sharing_authors`, and the report has a column for them.

## 274. The smallest cohort the biomarker engine accepts, and what it said about it

A new reading pass: run each engine on the smallest input its validators accept and read the result.
The biomarker engine takes eight subjects, so four of each class, which leaves **two held-out
samples**. Two faults came out of that one run.

**A permutation importance measured on two samples.** Every feature was reported at exactly 0.000
with a spread of 0.000, which reads as "this feature does not matter" when the truth is that nothing
could be measured: the importance is an AUROC lost, and an AUROC over one sample of each class takes
three values. The engine had already decided the floor for this — `MIN_CLASS_SIZE_FOR_AUROC = 5`,
used for subgroup AUROCs — and simply never applied it here. `FeatureImportance.permutation_importance`
and `permutation_sd` are now `float | None`, the report prints `n/a` and says once why, and the
figure already skipped missing values. Held-out metrics themselves are untouched: they are reported
beside their sample count and the confusion matrix, so a reader can see what two samples bought.

**"1 samples have an unusual median expression".** Decision 252 fixed this family where it showed up
in the demo reports; the rest were only reachable on inputs nobody had run. Found the lot with
`grep -rnE 'f"\{[^}]+\} [a-z]+s (have|are|were|was|has|do|...)'`, which is a bare count as the
subject of a verb: **26 sentences across ten modules**, every one of them wrong at a count of one.
`many()` only fixes the noun, so `agree(count, singular, plural)` is new beside it, and both now live
in `nexus/core/text.py` because two of the sentences are in a connector and a dataset validator,
which have no business importing an engine's reporting module. `nexus/engines/reporting.py`
re-exports them.

A test in `tests/unit/test_geo.py` had the old wording written into it ("1 samples named in the
header were left out"), which is the proof that the family reaches real output rather than only
hypothetical input.

## 275. The rest of the engines on their smallest input, and a grep that reads output

Decision 274's pass carried on through the other engines: one protein family of two sequences of
twenty residues, one fold of two chains, one compound, two images of one object, eight microbiome
samples of ten taxa. Three were refused by a validator, which is the right answer and is what a
minimum is for; the rest ran.

The cheap check on top of reading them is to grep the OUTPUT rather than the source:
`grep -rnE "\b1 [a-z]+s\b" *.md` over the generated reports. It finds what is actually wrong for a
reader instead of what might be, and it caught fourteen more sentences the source grep had missed,
because a count is not always the subject of a verb: "1 significant matches among 1 compared pairs,
forming 1 clusters" in the sequence report, "1 compounds, 0 pairs compared" and "1 distinct
Bemis-Murcko scaffolds" in the compound one, "0 of 1 matched pairs are within the threshold" in the
structure one. Eight more were fixed from the source by the same reading: lone strands, competing
events, negative controls read, time series tracked, "1 compounds is too few to model", and the
tested features left in the CSV.

The false positives of that grep are worth knowing: "above 1 means", "where 0 is no association and
1 means", and "1 passes Lipinski's rule", which is correct English. Filter them and read the rest.

Where a count was never 1 in the demo data the sentence had stood wrong since it was written,
which is the point of running the smallest input: the fault is not in the arithmetic, it is in
never having seen the sentence.

## 276. A count with no denominator, found by the same pass

The smallest microbiome study warned "Rarefaction to 4030 reads discarded 49195 reads in total",
which is a number a reader cannot place: it is 60% of that table and would be 0.6% of another, and
the sentence reads the same either way. It now gives the total and the share, and says where the
depth came from — the shallowest sample's own depth when the configuration leaves it unset, which
is the thing worth knowing, because one sample read far less deeply than the rest costs every other
sample its reads.

Six more count-and-noun sentences came out of widening the verb list of decision 274's grep past
`have|are|were` to `came|appears|ran|held`, in the microbiome, imaging and record-loading modules.
The lesson for the next pass is that the grep is a way of finding candidates, not a way of finishing:
reading the smallest run's output is what makes the list complete.

## 277. Families built to their own plan, which makes the fold generator a usable null

Decision 257 measured that this generator is a weak null for fold identity: unrelated folds sat at
a median TM-score of 0.33 to 0.43 and did not fall as the chains got longer, where real unrelated
proteins sit near 0.17 and do fall. The reason was in the generator, not the engine — every family
was the same number of elements of the same length, each turned to point back at the chain's centre,
so two "unrelated" folds were two arrangements of the same parts.

`SyntheticStructureConfig.vary_shapes` (default off) gives each family its own plan: its own number
of elements, its own element length, and one of three packings — `globular`, which points each
element back at the centre as before, `extended`, which carries on the way the chain is already
going and comes out long and thin, and `layered`, which alternates across the chain's axis into a
flat stack. The plan is **walked by family index rather than drawn**, because two families that drew
the same plan would be the thing the setting exists to avoid.

Measured over six seeds at each of three sizes, four families of two members, residues paired by
shape, 168 pairs compared each time. **Unrelated pairs at or above the 0.5 threshold, one plan
against own plan: 47 against 4 at four elements, 27 against 0 at seven, 14 against 0 at ten.**
Median unrelated TM-score falls from 0.496 to 0.333, 0.412 to 0.215, and 0.403 to 0.238. The
control is what makes it worth keeping: **planted families are called 24 of 24 either way**, with
the median same-fold score going up, not down (0.905 to 0.938, 0.955 to 0.964, 0.969 to 0.973).

So the thresholds stay as they are — 0.5 is the published convention and it now has evidence behind
it on this generator — and `test_families_built_to_their_own_plan_are_told_apart` pins the
discrimination that decision 257 said could not be pinned. At 0 the generator is unchanged, which
the sha256 test for the permutation linker already guarantees, so every earlier measurement stands.

With the null in hand, the threshold sweep decision 257 had to skip was run (see TEST_RESULTS):
45 of 54 accepted combinations call nothing, and the nine that do are every combination with
`min_tm_score=0.4`, which is below the convention. The defaults come out clean.

Left open: four elements is still the hard size, where one unrelated pair in forty-two reaches the
threshold. A short chain superposing part of itself onto part of another is the case the
short-chain warning already names.

## 278. The compound seed now changes the compounds

Asking decision 277's question of the other generators — are the things called unrelated really
unrelated — found the compound generator honest on that count and dishonest on another. Within a
series the median Tanimoto is 0.514 and between series 0.109, with a between-series maximum of
0.379 and **not one of 540 cross-series pairs reaching the within-series median**, over three
seeds. Two scaffolds here really are two chemistries.

Over three seeds, and that is the fault: **the three seeds gave the same 36 molecules.** The seed
fed the activity noise only; the substituents were walked by `series * members + member`, so every
compound measurement taken "over several seeds" had varied the numbers beside the molecules and
nothing else. The field said "same seed, same compounds", which reads as the opposite.

The walk now starts at `seed % len(pairs)`, so a seed is a set of structures. Seed 0 starts at the
beginning and is the generator exactly as it was, which is what keeps every earlier measurement
standing.

Four tests in `tests/scientific/test_activity.py` had been resting on the one cohort, and all four
are now either measured across cohorts or pinned to seed 0 with the numbers written down:

- The planted logP relationship is recovered on **6 of 8 cohorts at 36 compounds and 8 of 8 at 72**,
  with `log_p` the top feature on all sixteen. The test takes 72 now; 36 was never enough.
- A permuted target lands a hair above the featureless model on **2 of 8 cohorts** and well below on
  the rest, margins +0.006 to -0.556. `found_signal` was False on all eight, which is the claim
  that has to hold everywhere, and the hair case is pinned to seed 0.
- A model scored on chemistry it was not fitted on scores worse than it did at home on **5 of 6
  pairs of cohorts**. What held on all six, and is what the test leans on: the order transfers
  (Pearson +0.38 to +0.77), one scaffold is shared, and most of the second set sits outside the
  domain. Both fixtures are seed 0.
- The classifier refusal needed a threshold inside the training range and above the other set's
  top: 6.2, which leaves three of 24 active, the fewest three folds can be built from.

## 279. A test that asks every generator whether its seed does anything

Decision 278's fault was invisible to the suite, so the question is now asked of all nine seed
fields at once in `tests/unit/test_generator_seeds.py`: the expression, microbiome and protein
generators each separate the biology from the cohort drawn against it, and the compound, image and
structure ones carry a single seed.

The point the first attempt missed: **hash the subject matter, not everything written.** A digest
over the whole directory passed with the old compound walk in place, because the simulated activity
column differed even though the molecules did not. Each row now names the files that hold the
subject — the expression matrix, the taxon table, the FASTA, the images, the chains — and the
compound row compares the SMILES themselves. Put the old walk back and the compound row fails,
which is how the test was checked.

## 280. What the consistency column is worth, by the pairs behind it

Re-running the substitution sweep on real chemistry, now that a seed is a cohort, changed its
answer. The old figure was 62 of 840 substitutions called consistent on a shuffled target, 7%, and
it came from twelve shuffles of one set of molecules. Over genuine chemistries the share is 17% at
48 compounds a series, 21% at 120 and 33% at 180 — it goes **up** with the size of the cohort,
which is the opposite of what more data should do to a false claim.

Broken down by the pairs behind each substitution, over 24 generated chemistries with the activity
shuffled, it is not mysterious: **31% of three-pair substitutions were called consistent, 28% at
four, 14% at five, 7 to 22% at six to nine, and 0 of 25 at ten or more.** Noise alone passes
`abs(mean) > sd` 22.5% of the time at three draws, 13.9% at four, 5.8% at six, 1.1% at ten and
never at twenty, so the rule is weak at three by arithmetic, and a little weaker still here because
pairs sharing a compound are not independent draws. What rises with the cohort is the number of
substitutions sitting at the floor `minimum_pairs` allows, not the quality of any one of them.

The rule stays — decision 259 already put `same_direction` beside it, and both answers are worth
having — but the engine now prices it. The report says under the table that a yes on three pairs is
close to a coin toss, with the measured shares, and the field description and the property's own
docstring carry the same numbers. A claim a reader cannot weigh is worse than no claim, and the
pair count was already in the table beside it.

## 281. A fold that cannot be scored says so, instead of turning the run into nan

Re-running the shuffled-target sweep on real chemistry (decision 278's seeds) came out clean on the
regression side: **nothing called a finding in any of 36 runs**, six combinations of estimator and
feature set over six dead cohorts, mean scores from -2.270 to -0.118. The classification side did
not, and on the way to measuring it a plainer fault turned up.

Two of eight dead cohorts reported `The model scores nan, a model with no features scores 0.500`.
The cause is in `score_predictions`: an AUROC needs both classes, and a fold whose held-out
compounds are all one class returns nan, which `np.mean` then spreads over the run's mean, lowest
and highest. Splitting folds by Bemis-Murcko scaffold is what brings it about — a scaffold's
compounds can sit on one side of the threshold together — so it is not a rare accident on a
realistic cohort.

The mean, lowest and highest are now taken over the folds that could be scored, and `Performance`
carries `folds_scored` and `folds_unscorable` beside them. A run with one unscorable fold says
"1 fold of 5 held out compounds that were all one class, so no auroc could be taken there", names
scaffold splitting as the reason, prints "not scored" in that row of the fold table, and adds "over
the 4 of 5 folds that could be scored" to the summary line. Where no fold can be scored the warning
says there is nothing to read as performance either way, and `beats_baseline` and `beats_shuffled`
are false rather than a comparison against nan, which used to come out false by accident.

The classification false-positive rate is a separate question and is written up in TEST_RESULTS
rather than fixed here: at the engine's own settings a dead target was called a finding in 2 of 8
cohorts, where regression managed 0 of 36. The next thing to measure is whether three shuffled
repeats is enough of a control for a statistic as variable as an AUROC over five scaffold folds.

## 282. The shuffled control is reported as a span, because three repeats is thin

Decision 281 left the classification false-positive rate open. Measured: a single shuffled-label
AUROC over five scaffold folds on 48 compounds ran from **0.20 to 0.79** across twenty repeats, on
every one of eight cohorts whose labels carried nothing. `beats_shuffled` asks whether the model
beats the HIGHEST repeat by 0.05, so the verdict depends on how many shuffles were drawn.
Resampling those twenty, a dead target is called a finding **20% of the time at three repeats, 13%
at five, 7% at ten and 4% at twenty**.

Three is the default. Rather than pick a new one for everybody and triple the cost of every run,
the engine now says what the control was: `Performance.shuffled_lowest` and `.shuffled_highest`
beside the mean, the span in the report's performance bullets, and a warning where the repeats span
more than `CLEARLY_BETTER`, the margin they are compared by. The margin is the natural yardstick
here — if the control moves further than the amount that decides the verdict, the verdict is about
which shuffle landed highest — so no new constant was invented. The warning carries the four
measured rates so a reader can decide whether to raise `shuffled_repeats`.

Found on the way: `shuffled_scores` averaged a fold with no AUROC into its repeat, the same fault
as decision 281 and in the same shape. A repeat is now the mean over its scorable folds, and a
repeat with none is dropped rather than carried as nan — which had been poisoning `max(shuffled)`
and could make `beats_shuffled` false for a reason nobody could see.

## 283. A fold with no score carries None, not nan, because a result has to be JSON

Decision 281 left the nan in place and worked around it. That was not enough: `FoldScore.score` is
part of the stored result, and **`json.dumps(result, allow_nan=False)` raises on it**, which is why
the figure layer already guards with that flag.

What actually happened on the way to storage is worse than an unreadable document. Pydantic writes
a nan as `null`, which the worker's own comment says, so a run with one unscorable fold stored a
fold whose score was `null` with nothing saying why — and where the mean itself was nan, the stored
`Performance` had `mean`, `lowest` and `highest` all `null` against fields typed `float`. **Reading
that run back raises three validation errors**, so the API, the dashboard and the figures could not
load it at all. A result that cannot be read is a run lost, not a run with a gap in it.

`score_predictions` now returns `None` where an AUROC cannot be taken, `FoldScore.score` is
`float | None`, and the report prints "not scored" for it. The test for an unscorable fold now
dumps the whole result with `allow_nan=False` as part of its assertions, so the hole cannot reopen
quietly.

Where no fold at all can be scored the run is refused rather than reported, because a result with
no score in it is nothing a reader can use. Reaching that on generated data takes an arrangement
where every fold's held-out compounds are one class while every training part still holds both —
two whole scaffolds entirely above the threshold, say — and the existing "a training fold holds
only one class" refusal catches the near misses first, so the test reaches it by making the scoring
function return None. `Performance.mean` is therefore always a number, and the `scored` property
decision 281 added is gone again: it could only ever have answered for an in-memory result, since a
stored one with a null mean does not load.

The same question was asked of the other engines that average a per-fold score. The biomarker engine
is clean and was already careful: `grouped_folds` refuses before splitting when a class has fewer
subjects than folds, and refuses again if any split comes out single-class, so `roc_auc_score` is
never handed one class. The per-row nans in the microbiome and linear-model tables are deliberate
and gated by a `testable` mask, which is the right pattern: a row that could not be tested, in a
table whose other rows were.

## 284. Every result is checked against the schema that has to read it back

Decision 283 fixed the one engine where a nan was known to arise. The general question — which
other `float` field in which other result could receive one — cannot be answered by reading the
code, so the check moved to the place every result passes through. `stored_form` in
`nexus/experiments/worker.py` takes the result the engine produced, serialises it the way the
worker stores it, and validates that document against the result's own schema before the run is
written. Where it does not read back, the run fails with the field count and pydantic's own message
instead of being stored as something nobody can open.

It costs one validation per run and it covers every engine written from here on, including ones
that do not exist yet, which is the argument for putting it at the boundary rather than in each
engine. `tests/unit/test_worker_results.py` covers the three cases: a result that reads back is
returned as stored, a nan in a field typed `float` is refused, and a nan in a field that allows
nothing is stored as nothing — which is the shape the fix in decision 283 took.

## 285. The imaging ratio that could not be taken, and the comparison that could not be run

Reading the lines no test reaches in the four lowest-covered modules landed on
`signal_to_noise`, which returned `float("nan")` where a plane held no foreground or no background
and `float("inf")` where the background had no spread. After decision 283 that is a run nothing can
read, so both now return `None` and `ImageQuality.signal_to_noise` is optional.

**The `inf` guard had never fired, and could not.** The standard deviation of identical floats is
not zero — on a plane whose background is an even 0.3 it comes out around 5e-17 — so `spread == 0.0`
was False and the ratio came out as **1.08e16, a number with no meaning, reported to the reader as a
measurement**. The floor is now the machine's own epsilon, `np.finfo(np.float64).eps * max(1,
|background mean|)`, which is a property of the arithmetic rather than a threshold anyone chose. The
tiled path in `tiling.py` carried the same `== 0.0` test and now carries the same floor.

Following the missing ratio through the engine found two more faults of the same family:

- `_compare` called `float()` on every image's value, so a measure one image did not carry raised
  `TypeError` and killed the run. Images without the measure are now left out of both sides rather
  than counted as zero, a side with fewer than two left takes the measure out of the test, and
  `MeasureComparison.images_compared` says how many were behind it.
- `MeasureComparison.p_value` and `q_value` were set to `float("nan")` for a measure the test could
  not be run on — the case the engine already warned about in words. That nan reached the stored
  result, so a grouped imaging run with an untestable measure was one of the runs decision 283
  describes, and it reached the figure spec too, **where `apps/dashboard/figures.py` refuses a spec
  holding a nan**: the chart simply did not render. Both are optional now, the chart draws such a
  measure in grey as "not tested" with its own line in the subtitle, and the test compiles the spec
  through `vl_convert` after a strict `json.dumps`.

The lesson generalises past this engine: `== 0.0` on a measured spread is not a guard, and a nan put
in a result to mean "not measurable" is a run that cannot be opened. Where a number cannot be taken,
the field says nothing instead.

## 286. The same question asked of every nan in the codebase

`grep -rn 'float("nan")\|float("inf")' nexus apps` finds 30 places. Most are working values inside a
calculation, where a nan is the right answer and never leaves the function. The ones that matter are
those handed to a result field typed `float`, because of decision 283: pydantic writes them as null
and the run then cannot be read back.

Found and fixed in the survival engine, which had the largest share:

- `HazardEffect.statistic` and `.p_value` were nan wherever the standard error came out at zero —
  the same condition that already left `lower` and `upper` as None, so the pattern was half applied
  in one model. Four sites, now None.
- `AssumptionCheck.global_statistic` and `.global_p_value` were nan where there was nothing to test,
  and `ProportionalHazards` carried them as `float` through to the result.
- The hazard-ratio figure defaulted a missing p-value to nan — `float(effect.get("p_value",
  float("nan")))` — which put a nan in the spec that the dashboard's strict check refuses, so the
  whole chart went missing rather than one tooltip. A term with no p-value now sorts last and draws
  without one.

Left alone deliberately: `KaplanMeier.median` is nan where a curve never reaches a half, and the
observed-over-expected ratios are nan where a group expected no events, but both are properties
computed on the way to a report rather than fields of a stored result; the microbiome tables' nans
are per-row and gated by a `testable` mask, which is the pattern to copy. The worker's check from
decision 284 is what makes the remaining ones safe: anything that does reach a result and cannot be
read back now fails loudly at the boundary rather than quietly in storage.

## 287. A share of nothing printed with a minus sign

Reading the ten demo reports again after the day's engine work, two of them carried the sentence
"-0.0% of the eigenvalue total is negative". The arithmetic was right and the sign was not:
`-values[values < 0].sum()` negates the sum of an empty selection, and in floating point that is
negative zero, which carries its sign all the way through the division and into the report.

It only shows where a set of distances is exactly flat, with no negative eigenvalue at all, which
is the best case rather than a strange one: the protein sequence map and the structure comparison
map both land there on the demo data. The simplex in
`tests/unit/test_ordination.py::test_structure_a_plane_cannot_hold_shows_in_the_axes` was already
such a case, and its assertion was `pytest.approx(0.0, abs=1e-9)`, which a negative zero passes.

Two changes. `principal_coordinates` in `nexus/engines/ordination.py` returns a plain `0.0` where
nothing is negative, rather than the negation of an empty sum. And since a reader being told that
0.0% of something is negative learns nothing, `_eigenvalue_note` in `nexus/figures/specs.py` now
writes "No eigenvalue is negative, so the page holds the distances as they are." in that case; both
ordination figures share it, which also ends the slight difference in wording that had grown
between them.

The new tests are `test_the_negative_share_of_a_flat_arrangement_is_not_a_negative_zero` and
`test_a_map_losing_nothing_says_so_instead_of_printing_minus_zero`. The first is pinned to the
simplex rather than to a ring: a ring of four points keeps a negative eigenvalue of about 1e-16,
whose share is a small positive number, so the ring never showed the fault.

## 288. A run that does not repeat

Provenance is only worth keeping if the same input gives the same answer, and nothing had ever
asked whether it does. So every kind was run a second time on the dataset version and configuration
it had already run on, and the two stored results were compared field by field.

Nine of the ten repeat exactly. `compound_activity` did not: 39 fields differed, all of them in the
last two or three digits — `performance.mean` −0.45439528166915083 against −0.45439528166915055,
every fold score, both domain scores, all five extra metrics, and the shuffled control's mean,
lowest and highest.

The cause is in `nexus/engines/biomarkers/modelling.py`, which gets it right: after fitting a
forest it sets `n_jobs=1`, on the grounds that starting threads costs more than predicting a few
hundred samples. The activity engine never did, so its forest predicted on every core, and
scikit-learn accumulates each thread's trees into one array as the threads finish. Addition in
floating point is not associative, so the order the threads happen to finish in moves the last
digits of every prediction, and from there every score computed on them.

Measured in one process, `evaluate` twice over gave identical predictions and identical fold
scores, and two fits of the same data gave identical trees: the wobble is between processes, not
within one, which is what a thread-ordering difference looks like.

`fit_estimator` in `nexus/engines/activity/analysis.py` now fits and then takes the model off its
threads, for the fold models and the final one alike. With it, two fresh runs of all ten kinds are
identical field for field; with the one line disabled again, the same comparison gives the same 39
fields. Nothing is lost: the threads are still used for the fitting, which is the expensive half.

What it changed for a reader: nothing. Masking the run id, the activity report was byte-identical
over eight repeats before the fix, and no boolean in the result ever differed, because every number
a report prints is rounded well above the digit that moved. The reason to fix it is that a stored
result is served through the API and compared between runs, where "nearly the same" is not the same.

## 289. Checking that what is stored is still there

Every run-scoped endpoint was asked for every stored run: 516 runs, the six per-run endpoints and
every figure of each in all three formats, 6,732 answers. All but ten were 200. The ten were five
runs answering 500 on `/report` and `/export`, with `Stored object <digest> is missing`.

They are old runs, all from 2026-12-22, and the objects are genuinely gone rather than misnamed.
What made it worth more than deleting five rows is how quiet it was: the runs still answer on
`/`, `/results`, `/figures` and `/entities`, every figure still draws, and the dashboard shows
them like any other run. The result lives in the database and only the report lives in the object
store, so losing the store's half shows up nowhere until a reader asks for it.

So `nexus check-storage` now exists, over a new `audit_storage` in `nexus/core/integrity.py`. It
walks every stored object the database names — dataset files, run reports, the CSV tables behind a
result, and trained models — and checks each is present and that its content still hashes to the
digest it is keyed by. `--quick` skips reading the content, which is the slow half. It reports what
each broken object belonged to, and because objects are keyed by content, how many records name the
same one.

Run here it found 18, not the 5 the API walk showed: the five reports, four dataset files, and
**nine trained models**, three each from three runs of 2026-12-22. The models are the ones that
matter — an external-validation run loads a stored model — and nothing anywhere said they were
gone.

`verified_path` in the store split into `existing_path`, which checks the object is there, and
`verified_path`, which also reads it; the fast half is what `--quick` uses, and the hashed half now
compares against the path's own name rather than re-matching the key.

A missing object stays a 500 at the API. A 404 would tell the reader there is no such report, when
in fact the report existed and its bytes are gone; that is a fault on this side, and it should read
like one.

## 290. A refusal that names the column but not the ones that exist

The reading passes have been through the figures, the reports, the command help, the API
documentation, the settings and every claim. The refusals had not been read, so all 161 of them in
`nexus` and `apps` were pulled out by walking the syntax tree for calls to the error classes and
read as one list.

Most are specific and say what to do. One family did not: **"The metadata has no column 'x'"**,
sixteen places across the microbiome, survival and imaging engines. It tells a reader what they
typed, which they know, and nothing about what is there. The table route next door had it right
all along: "This run has no table named 'x'. It has: ...".

`no_such_column` in `nexus/core/text.py` writes that sentence once: the name asked for, the nearest
matches from `difflib` where there is one, and the columns that exist, twelve of them and a count
of the rest. It takes `purpose` for the sites that said what the column was wanted for ("to test as
a gradient", "to cross"), `where` for a table that is not the metadata, and a list of names for the
one site that collects every missing covariate before refusing.

So a run that asks for `batchh` now reads: `The metadata has no column 'batchh'. Did you mean
'batch'? It has: batch, condition, event, subject_id, time_to_event.`

It lives in `core/text.py` rather than `engines/reporting.py` because it is a refusal rather than a
report block, and the imaging engine's version takes the union of the images' own metadata keys
rather than a frame's columns.

## 291. Every engine says which schema its result is written with

Decision 284 put a guard at the boundary: the worker serialises each result and validates it
against `type(result)` before storing the run. That catches a result that cannot be read back, but
it can only ask the question while the engine is running, because nothing anywhere said which schema
a stored result belongs to. Re-reading an old run meant guessing, and re-rendering its report was
the only way to find out.

So `Engine` now declares `result_type` beside `kind`, `modality` and `config_type`, and all twelve
engines fill it in. Two things follow.

The worker compares the result it is handed against the kind's declared type, so an engine returning
a different model than it declares is refused rather than stored: a reader loading that run would
reach for the wrong schema and the run would look fine until someone opened it. A kind no engine
answers for keeps the old behaviour, since there is nothing to compare against.

And `nexus check-storage` now reads every stored result back through its engine's schema beside
checking the objects. Here that is 516 results, of which **one** no longer fits: the
`compound_activity` run of 2026-12-22 that pre-dates the applicability domain. The command names it
and says plainly that a result stored before a field existed cannot be read by today's code, that
the report written at the time is stored beside it, and that its provenance names the code version.
It does not fail on it, because that is schema evolution rather than damage; it fails only on a
missing object.

Three tests hold the declarations honest: every engine declares a pydantic model, the model it
declares is one its `run` actually constructs (read off the source, which covers all twelve in
hundredths of a second), and no two engines share a schema, which would make a stored result
ambiguous to read back.

## 292. Every setting run twice, to find out whether it reaches the result

Nothing had ever asked the simplest question about a configuration: does changing it change the
answer? A setting that reaches nothing is either dead code or a promise to the reader that the
engine does not keep, and no test catches it, because a test names the setting it is about.

So all **158 configuration fields** across the twelve engines were swept. For each one the engine
ran twice on the same cohort, once at the default and once at a value the validator accepts, and
the two results were flattened and diffed field by field. Where a field needs company to mean
anything — `monte_carlo_draws` needs the drawn test, `break_simulations` needs a period break to
search for — the pair ran with that company in both halves, so the diff is the field's own doing.

Every field that a cohort can exercise moves the result. The sweep's own lesson is that a field
which moves nothing usually says more about the cohort than the code, and each one had to be
chased down before it could be dismissed: `equal_depth=False` where the groups were already read
to the same depth, `minimum_depth=1` where no sample was near the floor, `max_e_value=1e-20` where
the worst hit was 1e-43, `use_flat_field=False` where the dataset carries no flat field,
`exclude_border_objects=False` where the generator draws no object touching the border, and
`bootstrap_samples`/`permutation_repeats` on a cohort the model separates perfectly, where the
interval is `None` by design and every permutation importance is exactly zero. Each was re-run in
the direction that fires, and each then moved the result.

Two real faults came out of it, and they are decisions 293 and 294. The sweep itself is not a test:
it takes about an hour and most of its value is in choosing the values, which a stored list would
let go stale. It is recorded in `docs/TEST_RESULTS.md` so the next pass knows what was asked.

## 293. A one-sided contrast died inside the metrics

`ExternalValidationConfig` lets a cohort name the contrast its own way: another group writes
`smoker`/`non-smoker` where the model was fitted on `case`/`control`. Each side falls back to the
model's own name when it is not given. Name only one of them, with the name the model already uses
for the other side, and both sides read as the same class — every sample lands as a positive, and
the run died at `recall, specificity = tp / (tp + fn), tn / (tn + fp)` with a bare
`ZeroDivisionError: division by zero`. Nothing in that said what the caller had done.

The engine now refuses it by name, saying which value both sides read as and whether both were given
or one was taken from the model, and that the fix is to name both classes or neither.
`prepare` carries the same refusal as a backstop for any other caller, since it is the function that
turns two class names into labels; both engines refuse earlier in their own words, so the backstop is
tested directly rather than through a run.

Worth keeping: this was reachable only because the two names come from two places. A validator can
check the pair it is given, and `BiomarkerConfig` does, but it cannot see the half that arrives from
a stored model.

## 294. A deviation limit that decides nothing now says so

`StructureConfig.max_rmsd` reads, in full, "Angstrom. Pairs above this are reported but not treated
as the same fold." Under the default pairing it decides nothing whatever: residues paired by shape
have a TM-score, and `same_fold` is `score >= min_tm_score if score is not None else deviation <=
max_rmsd`. Only a sequence pairing reaches the deviation. Setting it to 1.0 angstrom on chains
paired by shape moved not one field of the result, and nothing anywhere said why.

The description now says which pairing reads it, as `min_tm_score`'s already did. More usefully, a
run that was given a value away from the default while pairing by shape says in its warnings that
the setting decided nothing, names the threshold that did, and says which pairing would have let the
deviation decide. A reader who has to discover that by changing a number and watching nothing happen
has been let down twice.

## 295. An independent-set run that drew nothing, and a distance nobody could measure

Three faults in `compound_activity_validation`, all found by reading the lines the suite never
reaches after decision 292's sweep, and all in one path.

**The predictions were built and thrown away.** The engine passes `predictions=prediction_rows(...)`
into `ActivityValidationResult`, which never declared the field. Pydantic ignores what a model does
not declare, so the rows went nowhere, and `figures_for` — which asks for `activity_fit` with a
title of its own, "Measured against predicted, on an independent compound set" — found an empty list
and drew nothing. An independent-set run has had **no figure at all** since the figure layer was
written. The field exists now; the scatter draws, and on the generated pair it shows exactly what
decision 128's measurement said in numbers: every prediction within a tenth of 5.7 whatever the
compound really is, r² −1.39, the order transferring and the scale not.

**A model fitted on more than 2,000 compounds broke the run.** The model stores its training
structures only up to `STORED_STRUCTURES`; past that `training_smiles` is None, and `_domain` filled
`median_similarity` and `lowest_similarity` with `float("nan")` against fields typed `float`. That is
the family of decision 281: the nan reaches the database as null and fails the schema that has to
read it back, so `stored_form` refuses the whole run. Validating such a model could not complete. The
fields are `float | None` now, the report says the distance was not measured rather than printing
"n/a" beside a count of nothing, and the fix follows the shape that family settled on. The earlier
sweep grepped for `float("nan")` and missed this one, because it reads the value through a helper two
calls away from the field it lands in.

**An unknown distance was drawn as a distant one.** `prediction_rows` guards the prediction with
`np.isfinite` and not the similarity, and `activity_fit` read `inside_domain` as a plain boolean, so
every compound of such a run was coloured and counted "outside the domain, where a prediction is
extrapolation". That is a claim about chemistry nobody measured. `nearest_similarity` and
`inside_domain` are optional now, the figure has a third category in the reserved grey, and its
subtitle says the model carries no training structures rather than counting compounds into a domain
it cannot see.
