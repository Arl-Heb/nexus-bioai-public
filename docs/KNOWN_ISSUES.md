# Known issues and limits

## Not verified

- **Docker Compose was not started.** The build environment could not download the PostgreSQL image.
  The file passes `docker compose config`, and all database tests ran against a native PostgreSQL 16;
  Compose and CI use version 17.
- **The CI workflow has not run yet.** Its commands were run by hand.
- **Windows and macOS were not tested.** Development happened on Linux.
- **No GPU was present.** Detection of an RTX 4070 Ti is tested only with simulated `nvidia-smi`
  output. Run `uv run nexus doctor` on the workstation to check it.

## Limits

- Every endpoint but the two probes needs a bearer key, and TLS is not NEXUS's own: run it behind a
  reverse proxy, or keep it on `127.0.0.1`.
- The protein engine applies no composition correction for repetitive sequences.
- Comparing all pairs of sequences is quadratic work. Above `max_alignment_cells` a run is refused
  rather than left to grind.
- Covariate adjustment assumes each covariate has the same effect in both classes, and it cannot
  rescue a design where a batch contains only one class.
- A compound file may be gzipped (`.sdf.gz`, `.csv.gz`, `.tsv.gz`), which is how PubChem ships them;
  compression is read from the file's first two bytes, not its name, because a registered file is
  stored under the registry's own name. NIfTI volumes may be gzipped too. No other modality accepts
  a compressed file.
- Only two classes can be compared.
- A model trained with covariates meets unknown batch levels on another cohort, where the one-hot
  columns are all zero. The prediction is still defined, but the model cannot condition on a batch
  it never saw.
- Tuning searches a small fixed grid, three or four combinations per model. It does not search
  feature counts, and the inner loop over few subjects can pick different values in each fold.
- External validation can tell that a dataset is different, but not that its participants are.
- If the API is killed during an upload, that ingestion job stays `running`. No partial dataset is
  registered. Upload the data again.
- Files that were stored just before a failed database write are not cleaned up. They are harmless
  and are reused if the same content is registered later.
- A lost run is marked as failed, not retried. Use `POST /api/v1/runs/{id}/rerun`.
- Results are identical when repeated on the same machine. Another processor or package version can
  change the last digits.
- A database search can only use a dataset registered in NEXUS. UniProt, Pfam and the other public
  databases are not available until a connector registers them.
- BLAST+ and HMMER are only verified at version 2.12.0 and 3.4, on Linux. The output columns NEXUS
  parses have been stable for years, but another version is not tested.
- `phmmer` reports no sequence identity, so `identity` is null in its hits and the report shows
  `n/a`. Comparing identity between the two tools is therefore not possible.
- E-values depend on the size of the reference dataset, so hits from searches against different
  references are not comparable.
- Structure comparison pairs residues by shape by default (gapless threading, dynamic programming,
  TM-score) and by sequence on request. It refines every seed and then combines the best refined
  pairings on what they agree about, which is TM-align's idea but not its recipe: TM-align also
  starts from fragment pairs and from a secondary-structure alignment of its own, so a hard case
  can still be underscored here.
- A chain whose pieces come in another order, a circular permutation, is matched only where the
  search for one is asked for, and the search is only run on a pair whose ordered alignment failed
  or left a tenth of the shorter chain unmatched. A permutation that an ordered alignment matches
  end to end would go unnoticed.
- Only the first model of an mmCIF file is read, and only its alpha carbons. Side chains, ligands,
  waters and alternate conformations are ignored.
- Secondary structure is read from the file's own `_struct_conf` and `_struct_sheet_range` records
  where it states them, and inferred from alpha carbon distances where it does not. The inferred
  fraction is an estimate, and the run warns when the two disagree.
- Real entries have been compared (2HHB, 1MBN, 1ASH and others, 2026-12-23) in a session that could
  reach `files.rcsb.org`. A session without that host allowed can only use local mmCIF files.
- The synthetic structures are geometrically consistent but not physical. Bond lengths and helix
  geometry are right, but nothing stops two parts of a chain from overlapping.
- The microbiome engine respects subjects when the dataset names them: several samples per subject
  are permuted whole, and a crossover or before-and-after design is compared with a paired test that
  permutes inside each subject. Without a subject column every sample is treated as independent.
- A paired design compares exactly two conditions, and PERMANOVA itself allows more. Three or more
  conditions measured on the same subjects are handled separately, by the repeated-measures test,
  which also splits a difference into a trend along a stated order and whatever is left over. That
  order is the run's assertion: nothing in the counts says which condition came first.
- Rarefaction discards reads and adds randomness, so alpha diversity shifts slightly with the seed.
- Zeros in the centred log-ratio are replaced with half a read. Taxa absent from most samples are
  affected most by that choice.
- Taxon names are whatever the table calls them, and no taxonomy is checked against a reference:
  that would mean carrying a copy of SILVA or GTDB, which is gigabytes and a licence to read first.
  A run can sum the table to a rank with `aggregate_rank`, reading the lineage a name already
  carries (Greengenes, SILVA or MGnify style); a taxon unnamed at that rank is summed under its
  deepest named ancestor rather than pooled into one unassigned column, which would track the
  reference's coverage instead of the biology.
- The microbiome engine screens for contamination three ways and removes nothing: against the
  study's own blanks, by prevalence and by share of the reads; against the DNA concentration,
  where the metadata carries one; and against a list of genera other laboratories have reported
  in blanks, which is the weakest of the three because a genus is not a contaminant. Which piece
  of evidence speaks depends on how much of the cohort the kit reached, so they are reported
  separately rather than fused into one score.
- `scripts/amplicon_table.py` handles one primer pair and has been checked on one study.
- The compound engine reads one structure per row and nothing else. Standardisation (cleanup,
  fragment parent, uncharging, canonical tautomer) runs by default, but stereochemistry is taken as
  drawn and tautomers are not enumerated.
- Nothing checks whether a compound can be synthesised, and there is no retrosynthesis.
- Activity is predicted by a separate engine, with folds grouped by scaffold and an applicability
  domain. On generated compounds every held-out compound is outside that domain; on 1,676 measured
  EGFR compounds from ChEMBL it reached R2 0.58.
- Nine alert catalogues can be asked for and three are on by default (PAINS, BRENK, NIH). Each
  alert names the catalogue that raised it. Two of RDKit's are deliberately not offered because
  they duplicate ones that are: CHEMBL_BMS raises the same alerts as NIH and CHEMBL_Dundee the same
  as BRENK, so a run naming both of a pair would report one list as if two agreed. On 2,000 real
  compounds the catalogues flag between 6% and 69% of them, which is why nothing is ever filtered
  on an alert.
- Compounds cluster by Butina by default, around the most connected members. `single_linkage`
  joins any two compounds linked through a chain of neighbours, however far apart they are, and
  `average_linkage` builds a tree and reports the distance at which each cluster was joined.
  Sequences and structures still cluster by single linkage only.
- The synthetic compounds are built from six cores and twelve substituents. They are valid
  structures with a known shared core, which is what the tests need, but they are small fragments
  rather than drug-like molecules, so the demonstration's property ranges look nothing like a real
  screening library's.
- The imaging engine reports micrometres where a scale is known: from a `pixel_size_um` column, from
  a DICOM file's `PixelSpacing`, or from an OME-XML, ImageJ or TIFF resolution tag. Without any of
  those it measures in pixels only, and images at different magnifications are not comparable.
- PNG, TIFF, de-identified DICOM and NIfTI are read, and a CZI may be registered beside a gallery
  for its pixel size alone. No proprietary format's pixels are read, and ND2 and LIF are not read
  at all: their layouts are not published the way CZI's is, and a second guessed format is a
  second way to carry a wrong number into a measurement.
- A stack is flattened only as the manifest's `imaging.projection` says (maximum, mean or a named
  plane); `single_plane` refuses a multi-page file rather than measuring its first page. A file
  holding two axes at once states which: `depths_per_channel` for channels and depths,
  `moments_per_channel` with a `time_index` for a multi-channel time lapse. Three axes in one
  stack are refused.
- Otsu's threshold assumes bright objects on a darker background and one threshold per image.
  Unevenly lit images need `flatten_radius` set, and faint objects near the threshold are found or
  missed by a hair.
- The watershed splits touching objects by shape alone. It can cut one irregular object in two, and
  leaves heavily overlapping objects joined.
- Objects touching the border are excluded by default, so the measured set is biased towards objects
  that fit inside the frame, and the segmented count is below the planted count for that reason.
- There is no segmentation model and no classifier. The engine measures what the threshold found.
- With one image per sample, the sample size for a group comparison is the number of images, which
  is small in any realistic set; the eight per-image measures are correlated, so the false discovery
  rate over them is approximate.
- The PubMed connector was run against the real service on 2026-12-22, for searches of 20 to 9,999
  records. Two of its rules have still
  only met made-up input, because none of about 5,900 real records inspected had either case: a DOI
  flagged invalid (`ValidYN="N"`) and a free-text date with the season first ("Spring 2019"). All 64
  free-text dates seen began with the year. An NCBI API key has not been tried either.
- PubMed lists only the first 9,999 matches of a search, so that is the most one fetch can hold. A
  larger corpus has to be split, by year for example.
- Records are fetched newest first, so a broad search that hits the limit covers only recent months:
  9,968 records on colorectal cancer were nearly all from 2026. Comparing terms before and after a
  year means nothing on such a corpus; put a date range in the query.
- PubMed lists some records in a search that it then does not return. They are counted in the
  command's output and in the manifest, but not named.
- Co-authorship groups can still join separate teams in a large corpus. In 9,999 real records on
  colorectal cancer the largest group held 1,314 records at the default of two shared authors, 225
  at three and 66 at four. The run warns when a group is that large; raise
  `minimum_shared_authors`. A corpus that gives initials only does much worse, and is warned about.
- The other literature hosts, `api.crossref.org`, `www.ebi.ac.uk` and `api.openalex.org`, have not
  been tried.
- Of the literature sources only PubMed is implemented; Crossref, Europe PMC and OpenAlex are not.
  A BibTeX or RIS export is read by `nexus import-references`, which fetches nothing: an entry with
  no DOI or PubMed identifier is left out.
- Author names are matched exactly, so one person spelled two ways is two authors, and two people
  with the same name are one. PubMed corpora fetched before full names were kept, and tables with no
  `author_full_names` column, have only initials to go by and must be fetched again to improve.
- Terms are words and word pairs. There is no stemming, no synonym list and no handling of
  negation, so a paper reporting that something does not work counts towards that term.
- The stop word list is short and English only.
- Nothing de-duplicates a preprint against its published version beyond reporting that the two look
  alike; counts treat them as separate records.
- An imaging run reads one image at a time and keeps none, so a gallery is bounded by its largest
  image, 64 million pixels, and not by its total. The 256-million-pixel cap applies only to
  `load_images`, which callers that compare images use. One image larger than memory is read
  through `nexus measure-large-image`, tile by tile.
- Counting terms over a literature corpus is Python-level work: about ten seconds for 20,000
  records and about a minute at the 100,000-record cap.

## API keys and access control (2026-12-22, updated the same day)

- An administrator's key reaches every project implicitly. Deliberate, but it means there is no way
  to have an administrator who manages keys without being able to read research data.
- The rate limit counts requests per process, so two API workers allow twice the configured rate
  between them, and it counts requests rather than the work they ask for: a few very large analyses
  cost more than many cheap calls and are not limited.
- Keys never rotate on their own. `--expires-in-days` is optional and nothing warns before expiry.
- Reads are recorded only when `AUDIT_READS` is on, and with it on the table grows with traffic and
  has no retention policy; the immutability trigger deliberately makes pruning awkward.
- `pip-audit` reports CVE-2026-137940 against pillow 13.0.0 with no fixed release. Pillow arrives
  through imageio and scikit-image and only sees images the operator registered themselves.

## The synthetic structure families are only different by sequence

`generate_structures` builds every family from the same vocabulary: four ideal helices and strands
of one length, each pulled back towards the centre of what is already placed. Two families are
therefore genuinely superposable in part, and the structural alignment finds it: at the default 48
residues, two chains from different families reach a TM-score of 0.5 regularly, and at 96 residues
they still reach 0.6 (measured over 18 pairs per length, 2026-12-23). Nothing is wrong with the
alignment; the generated folds are not as different as their labels say.

So the tests that assert the families are exactly the clusters run with the residues paired by
sequence, where the labels and the sequences agree by construction. The structural alignment is
tested against shapes whose answer is not in doubt: a rotated copy, a fragment of a longer chain,
chains going nowhere in particular, and one shape whose members have had every residue substituted.
A generator whose families differ in topology, not only in the arrangement of the same elements,
would let the engine's own fold recovery be tested by shape.

## A four-category figure is for a screen

The compound property figure colours each point by how many of Lipinski's rules it breaks, which
needs four colours. They separate under all three colour vision deficiencies, but the fourth
shares its lightness with the accent, so printed in greyscale those two levels are one colour.
The three-category figures are clear of this; `tests/unit/test_palette.py` measures both.
