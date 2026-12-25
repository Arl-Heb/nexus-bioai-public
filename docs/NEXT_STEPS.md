# Next steps

Read `docs/ARCHITECTURE_DECISIONS.md` before changing the design, and confirm that the project is
healthy:

```bash
docker compose up -d --wait && uv sync && uv run alembic upgrade head && uv run pytest
```

## 1. Verify on the workstation

Not checked yet:

- `docker compose up -d --wait` starts PostgreSQL 17.
- `uv run pytest` and `uv run nexus demo` pass on the workstation's operating system.
- `uv run nexus doctor` lists the RTX 4070 Ti.
- The CI workflow passes on GitHub.

## 2. Finish Phase 3 and 4

- Batch effects inside each training fold: done (decision 114), `remove_batch_effect`. The open
  question about a new cohort is answered the conservative way: it is scored uncorrected and the
  validation warns, because correcting a cohort the model never saw would invent the offsets.
- Combining the alignment's seeds: done (decision 124). The best refined pairings are intersected
  and the agreement refined again. TM-align's fragment-pair search was then built and measured
  and is not in the codebase (decision 137): it improved 3 of 66 pairs by at most 0.0085 TM and
  doubled the running time. Revisit it on real chains, not on the generator's.
- Checking a stated helix against the coordinates: done (decision 115). Each stated helix is
  judged on its own and the run names the weakest stretch. Strands are still not checked, and
  measuring it (2026-12-23) says why: on the synthetic chains the i to i+2 span, which is the
  obvious counterpart of the helix rule, puts 40 to 72 per cent of stated strand residues in
  an extended band and 0 to 40 per cent of helix residues in the same band. That is not a
  separation worth acting on, and the generator's jitter is part of the reason, so the rule
  cannot be judged until it is run against real deposited chains. The check worth building was
  the other one, and it is done, 2026-12-24 (decision 211): a stated strand is judged on whether
  another strand of the same chain runs beside it, in register, and the generator now plants
  hairpins to measure that against. A partner in another chain of the same structure is found
  too, 2026-12-24 (decision 231): the loader always returned every chain and the check simply did
  not look, and the generator now writes a member as two chains to measure it. What is left is
  running it on deposited chains.
- Circular permutations: done (decision 116), `find_circular_permutations`. The generator builds
  permuted members since 2026-12-24 (`permuted_members`, decision 214), which found that the
  search was never being run on them: an ordered alignment of a real permuted fold still scores
  0.71, above the threshold that used to gate the search. The gate now also opens where the
  ordered alignment left a tenth of the shorter chain out, and 20 of 20 permuted pairs are
  reported against 0 before. What remains is a deposited permuted pair, which needs
  files.rcsb.org.
- Let a search run against a real reference such as UniProt or Pfam. This needs a connector that
  downloads it under its own licence and registers it as an ordinary dataset version; the search
  engine itself already takes any registered protein dataset.

## 3. First real dataset

Measured compound activity is done: `nexus fetch-chembl` writes a ChEMBL activity table and the
activity engine finds a real signal in it (2026-12-23). What the four candidate sources
allow is written down in `docs/DATA_SOURCES.md`. What remains, in the order their terms make easy:

- Real PDB entries: done, `nexus fetch-pdb`. Comparing five globins showed the sequence-guided
  superposition recovering the fold down to 25% identity and failing below it (decision 54). The
  structural alignment that answers that is now in (decision 78); running it on the same five
  globins needs a machine that can reach `files.rcsb.org`, and is the first thing to do there.
- A GEO study: done, `nexus fetch-geo`. GSE121812 runs end to end (decision 56), and GSE23087
  against GSE133924 gives a subtler contrast, smokers against non-smokers, with external validation
  on real data (decisions 57 and 58). An independent cohort is done too: GSE87072, a tobacco
  company's PBMC study with no shared subjects, on which the lung model scores 0.519 against its
  internal 0.929 while the same pipeline trained on blood itself reaches 1.0 (decision 61). What
  that is done too: genes rather than probes (decision 62) made GSE7895 usable, a Boston University
  bronchial epithelium cohort on an older array, where the same model scores 0.995 while calling
  every person a never-smoker (decision 64). What remains here:

  - A threshold that travels: done (decision 65). A model carries the prevalence it was fitted on,
    and a new cohort is also scored at the quantile of its own scores that matches it, without its
    labels, and its scores are mapped onto the distribution the model produced on unseen training
    data, which brought the airway cohort's Brier score from 0.704 to 0.097 (decision 66). Both rest
    on the cohorts holding a similar mixture of people; neither can be checked without labels, and
    a cohort that genuinely differs in composition will be mis-thresholded by exactly that
    difference. Saying so in the report is all that can be done, and is done.
  - RNA-seq against microarray: done (decision 126). Still refused by default; with
    `match_distribution` the cohort's values are mapped onto the training cohort's distribution
    by rank. What remains is running it on two real cohorts of one contrast measured both ways.
  - Gene identifiers beyond the symbol: done (decision 113). The connector writes each probe's
    Entrez gene id and `feature_space=entrez_gene` analyses in them. What remains is running it on
    the real cohorts, which needs a machine that reaches the GEO archive; a study fetched before
    this change has to be fetched again to carry the ids.
- PubChem, last, because each record carries its contributor's own terms rather than one licence for
  the dataset, so it is worth building only when a compound set is wanted that ChEMBL does not have.

The registry, the engines and the reports now all take real data; nothing in the platform is
synthetic-only any more except the generators, which stay for testing.

## Microbiome engine, further work

- ~~Compare against blank controls~~ Done, 2026-12-23 (decision 136): `blank_value`. What is
  left is running it on a real study's controls; PRJEB21497 ran blanks, and whether they were
  deposited has still not been checked.
- ~~decontam's frequency method~~ Done, 2026-12-23 (decision 138): `concentration_column` fits
  each taxon's share of the reads against the sample's DNA concentration. What remains of
  ~~decontam's combined score~~ Closed without code, 2026-12-24 (decision
  234), and now with numbers rather than an argument. The generator gained `contaminated_share`,
  which lands the kit in a fraction of the samples as handling does, because until then the
  prevalence test was blind by construction and no comparison was fair. Over 8 cohorts a row: the
  two screens genuinely swap places, Fisher's method is never the best rule at any level, and the
  share of the reads finds every planted contaminant everywhere with no false call. Running this on a
  real study needs a deposited concentration column, which few series carry.
- Covariates are carried by the taxon, separation and diversity tests (decisions 112 and 125).
  ~~The dispersion test is not adjusted~~ Done, 2026-12-24 (decision 228): a categorical
  covariate is held still, by drawing labels within its levels and measuring each sample's
  distance to the centre of its own group and level where that cell holds at least three samples.
  It was a confound, not a question of meaning: 5 of 24 generated runs with nothing planted called
  a difference in spread where a batch was held by 0.95 of one condition, and none did after. A
  numeric covariate still cannot be stratified, and a run carrying only those keeps a free draw.
- Test the one lead, Lactobacillus higher beside gastric cancer (decision 75), in a third study.
- ~~A paired design over more than two conditions~~ Done, 2026-12-23 (decision 158): the
  repeated-measures analysis of variance with the Greenhouse-Geisser correction, with the paired
  test as the follow-up between each pair of conditions. The order the conditions were measured
  in is done too, 2026-12-24 (decision 212): `condition_order` names it and the difference is
  split into a trend along that order, tested as a contrast, and what is left beyond the line.
  ~~A carry-over term for a crossover whose periods are not independent~~ Done, 2026-12-24
  (decision 220): `period_column` names each sample's period, and the comparison carries what the
  period before left behind. Measured: ignoring it reads a planted effect of 1.00 as 0.83 where
  the carry-over was 0.8 and 0.66 where it was 1.5. ~~An effect that lasts two periods~~ Done,
  2026-12-24 (decision 226): `carry_over_periods: 2` holds the condition two places back too,
  which reads a planted 1.00 as 1.00 where one period reads 0.85. Refused below four conditions,
  where the term is estimated from almost nothing. ~~An effect that depends on the condition it is
  carried into~~ Closed without code, 2026-12-24 (decision 227): a term per ordered pair leaves
  the design five columns short of full rank, so the condition effect and the pair terms are not
  separable and least squares splits them silently — it read 0.90 against a planted 1.00
  whatever was planted, including nothing. The simple term overstates by 6 to 8 per cent where
  the carry-over does depend on where it lands, which the limitations say.
- ~~Continuous variables~~ Done, 2026-12-23 (decision 131): `gradient_columns`. More than one
  factor at a time is the remaining half: the machinery (`_added_term`) now supports it, and
  a second grouping is named by `factor_columns` (decision 132), and `test_interactions`
  crosses each factor with the comparison and compares the groups inside each level when the
  interaction says they disagree (decision 140). Crossing two factors with each other is done
  too, 2026-12-23 (decision 152): `cross_factors: ["site*diet"]`. What is left is a three-way
  crossing, which needs a reason beyond completeness: with four factors allowed, the number of
  terms grows faster than the samples to estimate them.
- ~~A dispersion comparison that keeps the part of the dissimilarity the negative eigenvalues
  hold~~ Done, 2026-12-23 (decision 153): `dispersion_space: with_negative`, checked against
  Gower's identity. The positive axes stay the default and every run reports the share the
  negative ones hold. The same question for the ordination is closed without code, 2026-12-24
  (decision 206): Lingoes' and Cailliez' constants were built and measured, and on Bray-Curtis
  the negative share never reached 2 per cent, the corrected map ranked distances exactly as the
  uncorrected one did, and the only thing that moved was the headline explained fraction, down
  two to five points. Reporting the share is the honest handling; a constant hides it instead.
- ~~Aggregate taxa to a rank~~ Done, 2026-12-23 (decision 154): `aggregate_rank`, reading the
  lineage a name carries. What is left is the other half, checking a name against a reference:
  it needs a copy of one (SILVA or GTDB), which is a download of gigabytes and a licence to
  read before anything else.
- ~~A bias-corrected taxon test~~ Done, 2026-12-23 (decision 134): `taxon_test:
  bias_corrected`, the median-estimator form of ANCOM-BC, and 2026-12-24 (decision 195) for
  covariates and more than two groups, which carry the fraction per sample. The published
  three-component mixture for the same quantity is closed without code, 2026-12-24 (decision
  201): it was built and measured against the median on planted cohorts, and it is better on
  one case, worse on two, and collapses with the median once a majority of the community has
  moved. That last case is unidentifiable rather than badly estimated, so nothing of this shape
  will fix it.
- ~~ALDEx2's Monte Carlo over the Dirichlet posterior~~ Done, 2026-12-23 (decision 166):
  `taxon_test: monte_carlo`, with covariates since decision 174, which fits the adjusted model
  inside every draw, and more than two groups since decision 187, which runs the one-way test
  inside every draw. Which pair differs is drawn too (decision 189), so the follow-up matches
  the test it follows. The cheaper summary of the draws is closed without code (decision 191):
  128 draws is 10.8 seconds on 300 samples by 2,000 taxa and under a second on an ordinary
  cohort, and the taxa called are the same from 16 draws upward. ALDEx2's effect size is now reported (decision 171) with the
  5th and 95th percentiles of its own spread across the draws (decision 186). The two things
  that span holds are separated too, 2026-12-24 (decision 213): `separation_pairing:
  exhaustive` pairs every sample with every other, which halves the span and leaves the
  separation where it was, so about half of it was the pairing. Offered up to fifty samples a
  group, since the work is every pair times every taxon times every draw.

## Compound engine, further work

- ~~Measure whether three shuffled-label repeats are control enough~~ Measured, 2026-12-25
  (decision 282): they are not, and the engine now reports the span and warns. What is still open
  is whether to raise the default, which costs a full cross-validation per repeat; the answer
  probably belongs with a real activity set rather than generated compounds.
- ~~Re-run the shuffled-target sweep (2026-12-24) on genuinely different chemistry.~~ Done,
  2026-12-25 (decision 281). The
  substitution-consistency half of this was done the same day (decision 280) and it did change the
  answer, so the other is worth the time. It was taken before the compound seed moved the
  substituent walk, so its "six cohorts" were one set of molecules with the target permuted a
  different way each time (decision 278). The null holds, but how the engine behaves on other
  chemistry is still unmeasured.

- ~~Standardise structures before analysis~~ Done, 2026-12-22: `chem.standardise` strips salts
  and solvates, neutralises charges and picks a canonical tautomer, the engine's `standardise`
  config turns it off, and the validator warns where two records are the same structure once it
  has run. This line was left unstruck by mistake until 2026-12-24.
- ~~The vendor collection catalogues RDKit also ships~~ Done, 2026-12-24 (decision 210): ZINC and
  six of the ChEMBL ones can be named in `alert_catalogues`, none of them on by default, and a run
  that asks for one is told what share of a real library that kind of catalogue flags. CHEMBL_BMS
  is not offered because it is the NIH set under another name, filter for filter. What is left is
  a catalogue that is not in RDKit, which would mean carrying someone's substructure list.
- ~~Train an activity model where a dataset carries measured values, with fingerprints or
  descriptors as features and scaffold-grouped splits~~ Done, 2026-12-22, as the activity engine:
  `folds_by_scaffold` never splits a scaffold between training and test, every evaluation is
  repeated with shuffled labels, and an independent set can be held out entirely. This line was
  left unstruck until 2026-12-24; what is left is a real measured set to run it on, which needs
  ChEMBL.
- ~~Draw the compound tree~~ Done, 2026-12-23 (decision 151): the dendrogram is drawn from the
  stored joins, with the cut marked and singletons muted. The Newick string is still there for
  a phylogenetics viewer. Left open: naming more than forty-five leaves, which needs a way to
  scroll or collapse a branch rather than a bigger picture.
- ~~Matched molecular pairs~~ Done, in the activity engine (`matched_pairs`): a substitution
  is reported with what it did to the measured activity over every pair that makes it. The
  compound engine itself does not report pairs, because without measured values there is
  nothing for a substitution to have changed.

## Imaging engine, further work

- ~~Read the scale from the formats microscopes write natively~~ CZI done, 2026-12-24
  (decision 230): a `scale_source` file registered beside a gallery is read for its pixel size and
  nothing else, which gives back what the export to TIFF lost. Checked against files written to
  the published layout, not against one off a microscope, so it refuses rather than guesses at
  every step. ND2 and LIF are still not read: their layouts are not published in the same way.
- ~~Telling a time series from a depth stack~~ Done, 2026-12-23 (decision 133):
  `imaging.planes_are`.
- ~~Measuring a time series as a time series~~ Done, 2026-12-23 (decision 139):
  `track_objects` follows each object from frame to frame and reports its speed, displacement
  and straightness. The crossing half is done, 2026-12-24 (decision 200):
  `predict_motion` pairs objects by where their own speed would have carried them, which
  halves the identities swapped where they travel straight and costs where they wander, so it
  is asked for rather than assumed. A division is done too, 2026-12-24 (decision 204):
  `follow_divisions` reads an object that became two, or two that became one, off the areas
  and the parent's own width, and the generator divides discs so there is a planted answer to
  check against. Every planted division came back and about one call in seven is something
  else, which the run says. ~~Telling a division from two objects that touched and parted~~ Done,
  2026-12-24 (decision 219): the generator plants touching pairs, and a track that comes out of
  the object it ran into at the area it went in with is carried on rather than called a daughter.
  Measured: 13 false divisions in 15 touches down to 1, at one true division in sixteen; and the
  watershed split, which is the default, keeps the number at 2 on its own. What is left is a pair
  whose areas change while they are merged, which needs a stain that marks dividing objects or a
  model of what the objects are.
- ~~Read NIfTI~~ Done, 2026-12-23 (decision 142): `.nii` and `.nii.gz`, with the scale taken
  from the voxel size only where the header states its unit, and a four-dimensional file
  refused rather than flattened. What is left is a time series as NIfTI, which needs a way to
  say that a file's fourth axis is the one to follow, done 2026-12-23 (decision 149):
  `imaging.time_index` names the moment to measure and the run says which it was. ~~Following a
  measurement through the moments~~ Done, 2026-12-24 (decision 223): each track's area is fitted
  against the frames it was seen in, one rate per object, and the run tests those rates. Measured:
  a planted 20.6 pixels of area a frame reads 19.8, and nothing growing is called in none of 24
  galleries. What is left is telling growth from an instrument that dims as it photographs, which
  the flat field and the exposure normalisation answer before this is read.
- ~~Read a DICOM series as one volume~~ Done, 2026-12-23 (decision 148):
  `imaging.dicom_series` groups the files by series and orders the slices by where they sit,
  with the instance number and the file name as stated fallbacks. What is left is using the
  slice spacing for a measurement along the stack, which needs a reason to measure one.
- ~~Read the pixels for burned-in text~~ Done, 2026-12-23 (decision 155). Text smaller than
  about twelve pixels is closed without code, 2026-12-24 (decision 205): measuring the stroke
  instead of the hollowness changes nothing, because below that size the thresholded mask holds
  only slivers of each glyph, and a word-level rule that does find text at eight pixels also
  calls writing in four of eight galleries with none. A false alarm here refuses a DICOM, so
  that trade is the wrong way round. What is left is text at an angle, which no rule here looks
  for, and character recognition, which is a model rather than a rule.
- ~~Correct one channel bleeding into another, and record exposure and gain~~ Done, 2026-12-23
  (decision 160): `bleed_matrix` unmixes the channels from a matrix measured on single-stain
  controls, `exposure_ms` and `gain` metadata columns are reported per image and divided out by
  `normalise_exposure`, and a run whose groups were photographed differently says so. ~~Measuring the matrix
  itself~~ Done too, 2026-12-23 (decision 161): `nexus measure-bleed` reads a registered set of
  single-stain controls and prints the matrix to paste into a run. ~~Flat-field correction~~ Done too,
  2026-12-23 (decision 162): a registered `flat_field` file, and a `dark_field` beside it, are
  divided out per channel before anything else, and two figures show the
  field and whether a run needed it (decision 163). ~~Estimating a field where the dataset carries
  none~~ Done, 2026-12-24 (decision 222): `estimate_flat_field` takes the per-block median over
  the set, refuses it where the objects crowd the frame or never move, and says that what it
  divides out is the lighting together with whatever else held still. Measured: discs at the edge
  of the frame read 12 per cent dim and the estimate puts them back to within 4;
  Measuring a bleed matrix on controls photographed at different settings needed nothing: the
  setting cancels in the arithmetic, measured and tested in decision 172. Saturation does not
  cancel, so a clipped control is left out.
- ~~More than three channels~~ Done, 2026-12-23 (decision 156): `planes_are: channel` plus
  `channel_names`. ~~A file that holds channels and depths at once~~ Done too, 2026-12-23
  (decision 159): `depths_per_channel` and `plane_order` name both axes, the projection
  flattens the depths of each channel, and a plane count that does not divide is refused. ~~A file
  that holds channels and moments at once~~ Done too, 2026-12-24 (decision 233):
  `moments_per_channel` names the second axis, `time_index` says which moment the still
  measurements describe, and tracking follows the moments of the channel the run segments on. It
  was a wrong answer rather than a missing feature: read as plain frames, a two-channel lapse
  reported 70, 72 and 66 tracks where 36, 37 and 38 objects were planted, each one followed once
  per stain, while the step and the straightness looked reasonable throughout. The generator
  writes one with `interleaved_stain`. What is left is a file holding channels, depths and moments
  all three, which is refused by name rather than read.
- A segmentation model, once there is annotated data to train and evaluate it on, evaluated against
  the same planted-object images as the threshold so the two can be compared honestly.
- ~~Streaming one image at a time, so that a dataset is not bounded by the memory needed to hold
  all of it~~ Done, 2026-12-23 (decision 157): `stream_images` for the engine, `validate_images`
  for registration, `load_images` kept for callers that compare images.
- ~~Tiling a single image larger than memory~~ Done, 2026-12-23 (decision 175):
  `nexus/engines/imaging/tiling.py` and `nexus measure-large-image`, two passes over overlapping
  tiles under the whole image's threshold. Measuring more than one channel in the same pass
  is done too (decision 188): `read_channels` reads the other channels of the same rectangle
  and each object carries its mean in each. An object wider than the margin is read again in a
  window grown around it, 2026-12-24 (decision 207), which also found a part of a cut object
  being reported as a whole one. A tiled, compressed or pyramidal TIFF is read through the file's
  own tiles, 2026-12-24 (decision 209), at full resolution. What is left is the vendor formats,
  which are not TIFF at all, and a crowd that a grown window divides somewhere
  else, which is reported rather than measured where the division disagrees. A stack with the
  channels last is read as one with them first, 2026-12-24 (decision 208), by asking the file
  which axis holds the samples of a pixel.

## Research agent, further work

- Allow `eutils.ncbi.nlm.nih.gov` in the environment and run the connector against the real
  service, then record what the response actually looks like against what the parser expects.
- Add Europe PMC and Crossref, which cover preprints and non-PubMed journals, and reconcile records
  that appear in more than one repository by DOI.
- ~~Read BibTeX and RIS exports, so a corpus assembled by hand can be registered.~~ Done,
  2026-12-23 (`nexus import-references`).
- ~~Use ORCID to tell authors apart where a repository gives one~~ Done, 2026-12-24 (decision
  215): `author_orcids` lines up with the author list and `record.people` prefers it, so two
  people of one name stay two and one person spelled two ways is joined. It adds to full names
  rather than replacing them, and the report says how much of the corpus it covers. What is left
  is Europe PMC's and Crossref's own author identifiers, which come with those connectors.
- ~~Count MeSH terms~~ Done, 2026-12-23 (decision 135). The parser is checked against a
  hand-written response; running it against the real service, on a corpus large enough to show
  the indexing lag, is still to do.
- Citation counts, which need a source that publishes them and a licence that allows storing them.

## Before allowing other users

Complete the list at the end of `docs/SECURITY_REVIEW.md`.

## After API authentication (2026-12-22)

The rest of the security review's list. Rate limiting, the storage quota and the audit record are
done and in `nexus/core/`. What is left is deployment work that belongs on the machine NEXUS will
actually run on: TLS from a reverse proxy, a database account without superuser rights, and an
independent review.

## Compound work after standardisation (2026-12-22)

Standardisation is in place, and so is the activity model that followed it: `compound_activity`
fits over folds that never split a scaffold, carries an applicability domain, writes a model card
and has its own independent-set engine. What that engine still needs is a dataset with measured
values rather than the generator's simulated column, which is the entry below.

## After the activity model (2026-12-22)

- ~~An applicability domain~~ Done, 2026-12-22.
- ~~External validation for activity models~~ and ~~a model card for an activity model~~: both done,
  2026-12-22.
- A real measured compound set, from ChEMBL or PubChem, to replace the simulated activity column.
  That needs a host allowance and a licence check, like the literature connector did.

## Figures (2026-12-23)

Done: 43 figures across all seven engine kinds, built in Python as Vega-Lite specifications
(`nexus/figures/`), served by `GET /runs/{id}/figures` and one at a time as `vl.json`, `csv`,
`svg` or `png`, listed at the end of every report, and written beside the reports by
`nexus demo`. The interactive page that draws them is the dashboard's.

What is worth doing next, in order:

- ~~A text alternative on each figure~~ and ~~a colour blindness and greyscale check~~: both
  done, 2026-12-23. The colour check found a real fault and the palette changed.
- ~~Figures for the two engine kinds that have none~~ Done, 2026-12-23: `activity_fit` and
  `fold_scores`.
- ~~A figure of a run comparison~~ Done, 2026-12-23: it is in the `/runs/compare` payload.
- ~~A volcano~~ Done: `volcano` in `nexus/figures/specs.py`, wired into
  `figures_for("biomarker_discovery")`. `differential.features` holds the log2 fold change,
  confidence interval and q-value of every tested feature, so nothing had to be measured for it;
  only the report's table is capped, at the primary model's features.
- ~~A batch-effect figure~~ Done: the projection is drawn a second time coloured by batch.
- ~~A similarity map for protein and compound results~~ Done, 2026-12-23 (decision 122):
  `distance_map`, over a shared classical scaling. A structure run is mapped the same way
  (decision 123), from the TM-scores it already measured.
## Dashboard, further work (2026-12-23)

- The sequence, structure and literature results now carry how much of each cluster met the rule
  that formed it (decisions 271 to 273: `cluster_linkage`, `chained_clusters`,
  `record_pairs_sharing_authors`). `apps/dashboard/panels.py` still shows only the count of groups
  and calls them "Families", which is the wording the reports moved away from. Show the linked share
  beside each group, or at least the chained count as a tile.
- It is read-only on purpose. Submitting a run, uploading a dataset or revoking a key from the
  browser all need a cross-site request forgery token and a writer's confirmation step, neither of
  which exists; decide that before adding the first form that changes anything.
- Runs update only when the page is reloaded. A queued or running run would be better served by a
  small poll on the run page than by a websocket, which would be the first long-lived connection in
  the application.
- The panels beside each run are still static SVG; the figures below them are interactive. The
  two sets overlap, so one of them should eventually go: keep the server-rendered panels for the
  summary tiles and tables, and let the drawn figures carry everything with axes.
- A run page with thousands of candidate features shows the first fifty of the result's own rows;
  every tested feature is in the run's `differential` table, linked at the top of the page. The
  table in the page now sorts, filters and pages in the browser, but only over the rows the page
  was given: a search for one gene across the whole table still means downloading the CSV.
- Only the English texts are written; nothing is translated, and the dates are formatted in the
  server's own locale.

## Workstation shell, further work (2026-12-23)

- A workspace tab remembers its address, not its state: reopening a tab fetches the view again,
  so a scroll position or an expanded table is lost. Keeping each tab's content mounted would
  fix that, but two mounted runs would hold two sets of figure element ids, which would have to
  be made unique per tab first.
- The engine workspaces are the existing run pages, which already differ per engine because
  `panels.sections_for` builds a different set per kind. What is wanted
  beyond that is per-engine *tools*: a sequence viewer and a 3D structure viewer for proteins,
  a molecule drawing for compounds, an image viewer with its segmentation overlay for imaging.
  Each needs a viewer library; none of them exists yet, and each one should be a decision of
  its own because it is another vendored runtime.
- The bottom panel refreshes every minute. A run that is executing still needs the page open to
  show progress; a queued run would be better served by a poll of its own.
- Sorting, filtering and paging a table all happen in the browser, over the rows the server sent.
  That is right for a few hundred rows and wrong for a hundred thousand: the point where it has
  to become a query is the point where a page starts sending more rows than a reader will read.
- A pinned resource and a folded branch live in this browser's own storage, so they do not follow
  a reader to another machine and are not shared with anyone. Making them a property of the key
  would need a table and a write path, which this read-only interface does not have.
- A column widened by dragging is not remembered, and its width is lost when the panel refreshes.
- The inspector reads one resource at a time. Selecting two runs to compare from the tree,
  which the compare page already supports by address, is not wired to the selection.
- The tree lists at most forty models and the eight most recent runs. A large installation
  needs the branches to load as they are opened.

## After matched molecular pairs (2026-12-23)

- Run the matched-pair step on the real ChEMBL EGFR set (1,676 compounds, 547 scaffolds). It
  needs access to `www.ebi.ac.uk`. A real cliff list is
  worth more than the generated one, and the compounds are already fetched there.
- ~~Read SDF files~~ Done, 2026-12-23 (decision 128), and gzipped ones since decision 141,
  which reverses this entry's original claim that decompression belonged to whatever fetched
  the file: that holds for a connector and not for a person registering a file they already
  have.
- ~~Draw the substitutions~~ Done, 2026-12-23 (decision 129). The same mechanism would let a
  compound profile draw its scaffolds and its cliff pairs, which is the next use for it.

## After the survival engine (2026-12-23)

- ~~Test the proportional hazards assumption~~ Done, 2026-12-23 (decision 144), and the remedy
  with it (decision 145): `period_breaks` cuts the follow-up and reports a ratio per stretch.
  Choosing the break is done too, 2026-12-23 (decision 173): `find_period_break` searches it on
  one half of the people and reports the fit from the other half. Testing the search over the
  whole cohort is done too, 2026-12-24 (decision 179): `break_search: whole_cohort` prices the
  search by simulation instead of spending half the events, and is now the default. An analytic
  distribution is in too, 2026-12-24 (decision 190): `break_search: approximate` reads Miller
  and Siegmund's approximation, which costs nothing and errs upward by about a factor of two.
  The tail is checked too, 2026-12-24 (decision 203): 13,000 null cohorts take the simulated
  p down to 0.002 and the bound holds the whole way, with the margin widening rather than
  narrowing. What is left is running either on a real cohort with follow-up, and a null less
  tidy than exponential times with independent censoring.
- ~~Repeated samples from one subject are treated as separate people~~ Done, 2026-12-23
  (decision 146) for the hazard intervals, and 2026-12-24 (decision 193) for the feature
  screen, which turned out to need no fit at all: at a coefficient of zero the score residuals
  are running sums, so the corrected screen is one pass like the plain one. The curves and the
  log-rank test take one row per person too since 2026-12-24 (decision 197), and refuse a
  subject whose samples disagree about the follow-up rather than choosing for them. The competing-risks estimate counts
  people too since decision 198, so nothing in this engine counts a sample as a person now.
- Run it on a real cohort with follow-up. TCGA has them, and no host for it is allowed yet;
  GEO series rarely carry survival columns, so this needs a source decision before code.
- ~~Competing risks~~ Done, 2026-12-23 (decision 147): cumulative incidence per cause, with
  the overstatement quoted and drawn. ~~A Fine-Gray model~~ Done too, 2026-12-23
  (decision 165): `subdistribution` regresses the covariates on the risk of the event itself,
  with intervals from resampling people. A faster interval is in, 2026-12-24 (decision 192):
  `subdistribution_interval: sandwich` is one pass and covers as often as the bootstrap that
  checked it. ~~Fine and Gray's second term, for the censoring curve being estimated~~ Done,
  2026-12-24 (decision 217): the sandwich now carries it, and it changes the standard error by
  under a per cent on every cohort it was measured on, heavy censoring included.
- ~~A censoring model with covariates, for a study where being censored depends on them~~ Done,
  2026-12-24 (decision 218): `censoring_model="cox"`, measured against a planted ratio of 2 that
  one shared curve read as 2.15 and as 1.76. ~~Checking the censoring model itself~~ Done,
  2026-12-24 (decision 221): the same Schoenfeld check, turned on the censoring fit, quiet where
  the censoring ratio holds still and certain where it reverses. It earns its place because a
  censoring model is not a free pass there: the estimate reads 1.87 against a planted 2.00 even
  with the model in. ~~A one-pass interval for it~~ Done, 2026-12-24 (decision 225): the
  sandwich is offered with a censoring model, leaving out the term written for a shared curve
  rather than approximating it. Measured: it covers a planted ratio 231 times in 240 cohorts,
  at the bootstrap's own width, for 0.05 seconds against five.
- ~~Time-dependent covariates~~ Done, 2026-12-23 (decision 164): `time_varying_covariates`
  with a `measurement_time_column` builds counting-process rows, each value at risk only from
  its own measurement. What is left there is a covariate that drifts rather than steps, which
  needs a shape for the drift that the data cannot supply, and the reverse-causation problem,
  which is a study design question and not a method one.

## Figures and export, further work

- ~~A ring is drawn for three results. A fourth candidate is where a cohort's samples fall between
  groups and batches~~ The stacked bar that line said would answer it better is drawn, 2026-12-24
  (decision 239): `group_balance`, one bar per batch split by group, with Cramér's V in the
  subtitle. No fourth ring.
- ~~The entity index matches identifiers exactly, so a study whose expression data is
  probe-level does not link to one that is symbol-level~~ Done, 2026-12-24 (decision 202): a
  probe-level run also indexes the genes its own dataset's annotation names for its probes,
  and those rows say they rest on the annotation rather than on an identifier. What is left is
  a dataset that carries no annotation, where there is still nothing to map with, and a probe
  whose annotation names several genes, which is indexed under each of them because which one
  carries the signal is not something an annotation can say.
- ~~A note has no history~~ Done, 2026-12-24 (decision 185): `note_revisions` keeps the words
  each edit replaced. What is left is showing a difference between two revisions rather than
  the two texts, which is a rendering question and belongs to whatever displays them.
- The activity feed is polled. A reader wanting a change the moment it happens would need a
  socket or server-sent events, which costs a connection per reader and reconnection logic;
  worth it only if someone is watching a run that takes minutes and the seconds matter.
- ~~A comparison of several runs has no archive~~ Done, 2026-12-23 (decision 170) for a
  comparison, and 2026-12-24 (decisions 182 to 184) for a study: `GET /api/v1/reports/study`
  writes several runs as one document, with what they named in common, a grid of which run
  named what, the notes people wrote, and every limit any of them stated. What is left is a
  PDF, which is one conversion at the edge and belongs to the dashboard's print styles.
- ~~The drawn SVGs are not byte-identical between downloads~~ Done, 2026-12-23: the clip paths
  and gradients Vega numbers per renderer are renumbered from one on the way out, so a whole
  archive, pictures included, packs the same bytes twice over.

## After the integrity work (2026-12-25)

- `nexus check-storage` is a command someone has to remember to run. A scheduled job, or a line in
  the dashboard's system view, would mean nobody has to; both belong to whoever runs the install.
- ~~Nothing ties an analysis kind to the schema its result is written with~~ Done, 2026-12-25
  (decision 291): every engine declares `result_type`, the worker refuses a result of the wrong
  schema for its kind, and `nexus check-storage` reads every stored result back through it. What is
  left is the one `compound_activity` run from before the applicability domain existed, which no
  version of today's code can read; a migration would have to write the missing fields as unknown,
  and whether that is better than leaving the run as it was is undecided.
