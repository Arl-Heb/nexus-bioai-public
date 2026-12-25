# Performance review

Measured on 2026-12-22 with `uv run python scripts/benchmark.py`, on the machine this was built
on: four CPU cores, no GPU, Python 3.12, `NEXUS_ML_N_JOBS` left at its default of 1. Each case
runs in a process of its own, because peak resident memory is a high-water mark that never falls.
The figures are for the engine only: registration, checksums and report rendering are not in them.

| Engine | Size | Seconds | Peak MiB |
|---|---|---|---|
| biomarker_discovery | 120 subjects x 500 features | 2.9 | 15 |
| biomarker_discovery | 200 subjects x 5,000 features | 6.4 | 49 |
| biomarker_discovery | 400 subjects x 20,000 features | 26.8 | 214 |
| protein_sequence_analysis | 20 sequences, 190 pairs | 0.1 | 0.4 |
| protein_sequence_analysis | 100 sequences, 4,950 pairs | 1.3 | 0.8 |
| protein_structure_comparison | 20 structures | 0.1 | 1.4 |
| microbiome_profile | 80 samples x 150 taxa, 999 permutations | 0.1 | 4 |
| microbiome_profile | 300 samples x 2,000 taxa, 999 permutations | 1.0 | 38 |
| compound_profile | 24 compounds | 0.04 | 3 |
| compound_profile | 180 compounds | 0.3 | 6 |
| image_morphometry | 8 images of 256x256 | 0.5 | 11 |
| image_morphometry | 20 images of 1024x1024 | 5.2 | 187 |
| literature_profile | 500 records | 0.02 | 2 |
| literature_profile | 20,000 records | 9.7 | 17 |

## 2026-12-23: measured again after the later work

The same cases, after compound standardisation, the activity engine, physical units in imaging,
subject-aware microbiome tests, and reading every plane of an image file.

| Engine | Size | Seconds | Peak MiB |
|---|---|---|---|
| biomarker_discovery | 120 subjects x 500 features | 4.8 | 15 |
| biomarker_discovery | 200 subjects x 5,000 features | 8.1 | 49 |
| biomarker_discovery | 400 subjects x 20,000 features | 22.0 | 214 |
| protein_sequence_analysis | 20 sequences, 190 pairs | 0.05 | 0.4 |
| protein_sequence_analysis | 100 sequences, 4,950 pairs | 1.1 | 0.8 |
| protein_structure_comparison | 20 structures | 0.07 | 1.0 |
| microbiome_profile | 80 samples x 150 taxa, 999 permutations | 0.1 | 4 |
| microbiome_profile | 300 samples x 2,000 taxa, 999 permutations | 1.2 | 31 |
| compound_profile | 24 compounds | 0.08 | 5 |
| compound_profile | 180 compounds | 0.6 | 10 |
| image_morphometry | 8 images of 256x256 | 0.3 | 11 |
| image_morphometry | 20 images of 1024x1024 | 7.1 | 187 |
| literature_profile | 500 records | 0.02 | 2 |
| literature_profile | 20,000 records | 10.2 | 17 |

Two figures moved for a reason, and the rest is the machine. `compound_profile` is about twice as
slow and takes a few more MiB because every structure is now standardised before it is profiled,
which is RDKit work the earlier run did not do. `image_morphometry` was timed against the commit
before these changes on the same machine, back to back: 6.7 and 7.0 seconds then, 6.9 and 7.7 now,
so the physical-unit fields cost a few percent and the recorded 5.2 above belongs to a quieter
machine rather than to faster code. Reading every plane of a file costs nothing measurable: a
1024x1024 PNG reads in 13 milliseconds either way. The biomarker figures at the two smaller sizes
differ in both directions between runs, which is what a shared four-core machine looks like.

## 2026-12-23: measured a third time, after the figures and the later statistics

The same cases again, after the figure layer, run tables, batch correction, the similarity maps,
the adjusted microbiome tests and the structural alignment becoming the default pairing. Same
machine, four cores, no GPU.

| Engine | Size | Seconds | Peak MiB |
|---|---|---|---|
| biomarker_discovery | 120 subjects x 500 features | 3.2 | 15 |
| biomarker_discovery | 200 subjects x 5,000 features | 7.4 | 46 |
| biomarker_discovery | 400 subjects x 20,000 features | 24.4 | 314 |
| protein_sequence_analysis | 20 sequences, 190 pairs | 0.06 | 1 |
| protein_sequence_analysis | 100 sequences, 4,950 pairs | 0.9 | 3 |
| protein_structure_comparison | 20 structures, 190 pairs | 7.3 | 2 |
| microbiome_profile | 80 samples x 150 taxa, 999 permutations | 0.2 | 5 |
| microbiome_profile | 300 samples x 2,000 taxa, 999 permutations | 2.0 | 34 |
| compound_profile | 24 compounds | 0.1 | 19 |
| compound_profile | 180 compounds | 1.2 | 26 |
| image_morphometry | 8 images of 256x256 | 0.5 | 11 |
| image_morphometry | 20 images of 1024x1024 | 6.9 | 182 |
| literature_profile | 500 records | 0.04 | 3 |
| literature_profile | 20,000 records | 11.3 | 65 |

**The structure engine went from 0.07 seconds to 7.3, and that is not a regression.** The 0.07
belongs to the old default, which paired residues by sequence alignment; the engine now pairs
them by shape, which is a search over threadings with a superposition and a dynamic programme
per step. It costs about 38 milliseconds a pair at this size, and `pairing="sequence"` still
takes 0.07 seconds for the whole case. The cost grows with the square of the structures, so a
hundred chains is minutes rather than seconds, and `max_pairs` is what bounds it.

**A third of that was spent comparing floats.** The alignment's walk back through the dynamic
programming matrix called `numpy.isclose` on single numbers, tens of thousands of times a run.
It compares plain floats now, with numpy's own tolerances written out, which took the case from
10.3 seconds to 7.3 and changes no result.

The rest moved by a few percent either way, except two that moved for a reason. The biomarker
run at 20,000 features holds 314 MiB where it held 214: the run now keeps every tested feature
for the differential table and the figures' rows. The literature run holds 65 MiB where it held
17, for the same reason — the term pairs and the records behind them — and is slower by about a
second for the co-occurrence pass. Both are bounded by the dataset rather than by the number of
pairs, and both write what they hold to a file beside the result rather than into it.

## What the measurements changed

**Bray-Curtis was computed as a three-dimensional difference.** `values[:, None, :] - values[None,
:, :]` holds one number per sample pair *per taxon*: on 300 samples and 2,000 taxa that is 180
million floats, and the engine peaked at 2.7 GiB for a dataset of 4.8 MiB. It now uses
`scipy.spatial.distance.pdist`, which holds one value per pair. The same run peaks at 38 MiB and is
twice as fast. A test checks the result against the formula written out by hand, as well as against
scipy, so the change is not a matter of trusting one library call with another.

**The literature engine tokenised the corpus three times:** once for the totals and once for each
half of the split. It now counts all three in one pass, which took 20,000 records from 13.4 to 9.7
seconds.

**An imaging dataset had no total size limit.** Each image was capped at 64 million pixels, but a
manifest may carry 200 of them and every image is held in memory at once, so a valid dataset could
have asked for a hundred gigabytes. The validator now also refuses a set holding more than 256
million pixels between them, which is about 2 GiB as 8-byte floats. That cap now applies only to
the readers that hold every image at once; see below.

## 2026-12-23: reading images one at a time

The imaging engine and dataset registration now read a gallery one image at a time
(decision 157), so neither holds more than one image's pixels. Measured on this machine, with
the resident set:

| Case | Before | After |
| --- | --- | --- |
| 40 images of 1024x1024 (320 MiB of pixels) | 929 MiB | 624 MiB |
| 70 images of 2048x2048 (2.2 GiB of pixels) | refused, after reaching 2,207 MiB | 592 MiB, 145 s |

Python's imports account for 583 MiB and 158 MiB of those figures respectively, so the first
case's working space fell from 346 MiB to 41 MiB. The second case is refused by the previous
code because 294 million pixels is over the whole-dataset cap, which a streaming reader does not
apply. Results are unchanged: the same gallery through both versions gives identical result JSON,
byte for byte.

## 2026-12-24: measured again after the entity index and the drawn tests

Nineteen decisions and three migrations after the last table, every engine was timed again on
this machine. Nothing regressed; the numbers are the same work at the same sizes.

| Engine | Size | Seconds | Peak MiB |
| --- | --- | --- | --- |
| biomarker_discovery | 400 subjects x 20,000 features | 21.9 | 312 |
| biomarker_discovery | 200 subjects x 5,000 features | 6.2 | 46 |
| biomarker_discovery | 120 subjects x 500 features | 3.0 | 16 |
| compound_profile | 180 compounds | 1.0 | 26 |
| image_morphometry | 20 images of 1024x1024, 1,304 objects | 6.0 | 40 |
| literature_profile | 20,000 records | 14.4 | 67 |
| microbiome_profile | 300 samples x 2,000 taxa | 1.3 | 34 |
| protein_sequence_analysis | 100 sequences, 4,950 pairs | 1.2 | 3 |
| protein_structure_comparison | 20 structures | 6.0 | 2 |

Two costs added since the last table are deliberately not in it, because neither is part of an
ordinary run at these settings:

- The entity index is written by the worker after a run succeeds. It is one insert per thing
  the run named, bounded at 500 rows a run, and it is measured in milliseconds against runs
  measured in seconds.
- The drawn taxon tests repeat the whole comparison 128 times by default, and the priced break
  search repeats the whole search in 199 drawn cohorts. Both are opt-in, both say what they
  cost in `docs/ARCHITECTURE_DECISIONS.md` (166, 179, 187, 189), and the break search now has
  a free alternative for screening (190).

## 2026-12-24, later: after the lineage tracker

Every engine timed again on the same machine, after decisions 192 to 205. Nothing regressed,
and the two numbers that moved are machine load rather than work: image_morphometry 6.0 to 7.2
seconds and literature_profile 14.4 to 10.7, both of which have swung by that much between
passes before.

| Engine | Size | Seconds | Peak MiB |
| --- | --- | --- | --- |
| biomarker_discovery | 400 subjects x 20,000 features | 22.1 | 314 |
| biomarker_discovery | 200 subjects x 5,000 features | 5.7 | 46 |
| biomarker_discovery | 120 subjects x 500 features | 3.1 | 16 |
| compound_profile | 180 compounds | 0.8 | 26 |
| image_morphometry | 20 images of 1024x1024, 1,304 objects | 7.2 | 37 |
| literature_profile | 20,000 records | 10.7 | 67 |
| microbiome_profile | 300 samples x 2,000 taxa | 1.3 | 34 |
| protein_sequence_analysis | 100 sequences, 4,950 pairs | 0.9 | 3 |
| protein_structure_comparison | 20 structures | 6.2 | 2 |

What this round added, and what each costs:

- `follow_divisions` (decision 204) scans the objects the one-to-one pairing left over against
  the ones it matched, so it is quadratic in the objects in a frame where the plain linking is
  the Hungarian solve. Measured on 20 frames of about 40 objects: 2.2 milliseconds without it
  and 9.4 with. Four times the linking and a thousandth of the segmentation that feeds it.
- The clustered feature screen (decision 193) is one pass like the plain screen, not a fit per
  feature: 0.34 seconds against 0.24 on 20,000 features by 400 samples.
- The sandwich interval for a competing-risks fit (decision 192) is 0.05 seconds where the
  bootstrap it replaces is 5 to 7.
- The analytic break p-value (decision 190, checked in the tail by 203) costs nothing at all
  where pricing the search by simulation costs the whole search again in 199 cohorts.

## What bounds each engine

Every engine refuses work that would not finish, rather than starting it:

- Biomarkers: the matrix is bounded by the upload limit and the feature count by the manifest;
  cross-validation is linear in features and in subjects, and tuning multiplies the model fits by
  the number of candidates times the inner folds.
- Protein sequences: `max_alignment_cells` refuses an all-against-all comparison before it starts.
  The cost is the product of the sequence lengths summed over pairs, so it grows with the square of
  the number of sequences.
- Structures: `max_pairs` caps the comparisons. Paired by sequence, each is one superposition;
  paired by shape, which is the default, each is a search over threadings costing tens of
  milliseconds, and `find_circular_permutations` multiplies that by the number of cuts tried.
- Database search: the external program's own limits apply, plus `max_hits_per_query`.
- Microbiome: permutations times samples squared. The default of 999 permutations on a few hundred
  samples is a second, adjusted for covariates or not; the dispersion test is skipped above 1,500
  samples because its eigendecomposition is cubic.
- Compounds: `max_pairs` caps the similarity step, the only quadratic part.
- Imaging: pixels per image and pixels per dataset, and `max_objects_per_image`.
- Literature: 100,000 records per table, and terms are counted once per record in a single pass.

## Fifth pass, 2026-12-24

| Engine | Size | Seconds | Peak MiB |
| --- | --- | --- | --- |
| biomarker_discovery | 400 x 20,000 | 28.8 | 312 |
| biomarker_discovery | 200 x 5,000 | 8.5 | 46 |
| biomarker_discovery | 120 x 500 | 3.5 | 15 |
| compound_profile | 180 compounds | 1.0 | 26 |
| image_morphometry | 20 x 1024 x 1024 | 7.3 | 40 |
| literature_profile | 20,000 records | 9.1 | 66 |
| microbiome_profile | 300 x 2,000 | 1.2 | 33 |
| protein_sequence_analysis | 100 sequences | 1.0 | 3 |
| protein_structure_comparison | 20 structures | 6.6 | 2 |

Nothing in this round changed any of these paths, and the numbers say the same. The one that looks
like a regression, biomarkers at 200 x 5,000 reading 8.5 against the fourth pass's 5.7, is the
machine: the same case run three times in a row on the same commit gave 7.8, 6.0 and 5.6 seconds.
**A single timing of one case is worth about plus or minus two seconds here, and the first case of a
batch is the slowest.** Read a pass for the shape of the costs, not for a change of a few tenths,
and repeat a case before believing it moved.

The two engine changes of this round are both off by default and cost nothing where they are not
asked for: the exhaustive separation pairing (decision 213) and the wider gate on the circular
permutation search (decision 214). Asked for, the permutation search costs 0.25 s a pair at 70
residues and 2.6 s at 400, against 0.01 s and 0.22 s for an ordered alignment alone.

## What is still slow, and why it is left alone

- `biomarker_discovery` at 20,000 features spends most of its time fitting the random forest inside
  each fold. That is the work the run exists to do, and `NEXUS_ML_N_JOBS` spreads it across cores.
- `literature_profile` at 20,000 records spends almost all of its time tokenising text in Python. A
  corpus at the 100,000-record cap would take about a minute. Moving the counting to pandas' string
  operations or to a C tokeniser would help, and has not been needed yet.
- `protein_structure_comparison` spends its time in the structural alignment's refinement loop,
  which is a dynamic programme per step and cannot be vectorised away. Half of each pair's cost is
  scoring the gapless threadings, one superposition each. Pairing by sequence remains available
  and is a hundred times faster, at the price of being wrong below about 25% identity.
- `image_morphometry` does **not** hold a gallery in memory. This note used to say it did, which
  was out of date: the engine has read one image at a time since decision 157. Measured on
  2026-12-24 with `tracemalloc` around the run: four images of 512 by 512 peak at 15.9 MB of
  tracked allocations and sixteen of the same size at 16.3 MB, where keeping the pixels would be
  8.4 MB and 33.6 MB. The process' resident size does grow with a gallery in a throwaway script,
  but that is the generator writing the files, not the run. Both figures are now pinned by
  `test_a_bigger_gallery_does_not_cost_more_memory`.
- Estimating a flat field off the gallery costs a **second read of every file**, and that is almost
  all of it: 24 images of 512 by 512 take 4.50 s plain and 8.49 s with the estimate, peaking at
  16.9 MB against 21.0 MB (measured 2026-12-24). The estimate itself is 64 by 64 block means, so
  what grows is the reading, not the arithmetic. It is off by default.
- Following objects and fitting their growth costs nothing worth naming beside the segmentation: 6
  series of 20 frames at 384 by 384 run in 14.7 s, where the per-track line fits are a few hundred
  least-squares problems of twenty points each. The 80 MB peak there is the frames of one series
  being held while they are linked, which is the tracker's shape and not the growth fit's.
- The total-pixel cap therefore applies only to `load_images`, which just one caller uses: the
  `measure-bleed` command, where the images are a handful of single-stain controls.

## How to repeat this

```bash
uv run python scripts/benchmark.py                      # every case
uv run python scripts/benchmark.py microbiome-large     # one case
uv run python scripts/benchmark.py --json > before.json # to compare against a change
```

The script writes synthetic data at each size, so it needs no database and no network.
