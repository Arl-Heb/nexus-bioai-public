<p align="center"><picture><source media="(max-width: 768px)" srcset="./docs/readme/m-dots.svg"><img src="./docs/readme/dots.svg" width="100%" alt="NEXUS BioAI. Five hundred ink dots drift like a pile of numbers, then settle into one chart after another: two groups of samples, six genes that stand out, 355 measured cells and two survival curves."></picture></p>

# NEXUS BioAI

NEXUS takes biomedical research data, runs the analysis, and keeps a full record of how it got each answer.

- **What it is:** a Python platform you run on your own computer, with a command line, an API and a dashboard to read the results in.
- **Who it's for:** people learning or researching biomedical data analysis.
- **What it isn't:** a medical tool. Nothing here is clinically validated, so it must not be used for diagnosis, treatment or medication decisions.

## What it can answer

**Press one** to see its figure. They all use made-up data, so they say nothing about real biology.

<details>
<summary><picture><img src="./docs/readme/biomarkers-button.svg" height="66" align="middle" alt="Biomarkers: which genes differ?"></picture></summary>
<br>

<picture><img src="./docs/readme/biomarkers.svg" width="560" alt="Four genes, with a dot for every sample. Each time, the average for cases sits above or below the average for controls."></picture>

Four genes from the demo, with a dot for every sample. It compares two groups gene by gene, corrects for having tested hundreds of them at once, then trains models to tell the groups apart and scores them on samples they never saw.

</details>

<details>
<summary><picture><img src="./docs/readme/survival-button.svg" height="66" align="middle" alt="Survival: how long until it happens?"></picture></summary>
<br>

<picture><img src="./docs/readme/survival.svg" width="560" alt="Eleven genes and how much each raises or lowers the risk. Only SYN00042 stands out."></picture>

Some questions are about when, not whether. It draws the curves, tests whether two groups differ over time, and checks each gene against the time to the event. People who left the study early still count for as long as they were in it.

</details>

<details>
<summary><picture><img src="./docs/readme/microbiome-button.svg" height="66" align="middle" alt="Microbiome: which microbes changed?"></picture></summary>
<br>

<picture><img src="./docs/readme/microbiome.svg" width="560" alt="Twenty-five microbes, from most raised in cases to most raised in controls. Ten are coloured because the change is unlikely to be chance."></picture>

It measures how varied each sample is, how alike samples are, and which microbes are more common in one group. It also compares samples with blank ones, to flag what may have come from the lab instead.

</details>

<details>
<summary><picture><img src="./docs/readme/imaging-button.svg" height="66" align="middle" alt="Imaging: what is in the picture?"></picture></summary>
<br>

<picture><img src="./docs/readme/imaging.svg" width="560" alt="A made-up microscope image. A ring is drawn round each of 22 cells, then the largest and smallest are given in square micrometres."></picture>

It finds bright objects, separates the ones that touch, and measures size, shape and brightness. Given a series of frames, it follows each object from one to the next. It doesn't detect disease.

</details>

<details>
<summary><picture><img src="./docs/readme/proteins-button.svg" height="66" align="middle" alt="Protein sequences: which ones are related?"></picture></summary>
<br>

<picture><img src="./docs/readme/proteins.svg" width="560" alt="Twenty dots gather into five groups of four, joined by lines."></picture>

It compares every sequence with every other one and sorts them into families. It can also search one set against another with BLAST+ or HMMER.

</details>

<details>
<summary><picture><img src="./docs/readme/structures-button.svg" height="66" align="middle" alt="Protein structures: do they fold the same way?"></picture></summary>
<br>

<picture><img src="./docs/readme/structures.svg" width="560" alt="Two protein chains move together and turn until one lies over the other."></picture>

It turns one protein until it sits as closely as possible over another, measures the gap that is left, and groups the ones that fold alike.

</details>

<details>
<summary><picture><img src="./docs/readme/compounds-button.svg" height="66" align="middle" alt="Compounds: what do they have in common?"></picture></summary>
<br>

<picture><img src="./docs/readme/compounds.svg" width="560" alt="Thirty-six dots stack into five piles, each above a drawing of the chemical core those compounds share."></picture>

It reads chemical structures, works out their properties, applies the usual drug-likeness rules, and groups compounds that share a core. A separate engine models measured activity, and says so when a model is no better than guessing.

</details>

<details>
<summary><picture><img src="./docs/readme/papers-button.svg" height="66" align="middle" alt="Research papers: what are people writing about?"></picture></summary>
<br>

<picture><img src="./docs/readme/papers.svg" width="560" alt="Between 2015 and 2016 the word imaging goes from none of the papers to all of them, and the word array does the opposite."></picture>

It fetches records from PubMed and counts what they say: papers per year, who writes together, and which words are rising. Every citation comes from a real record. The ten papers in this figure are made up for the tests.

</details>

## Why you can check its answers

- **Every run keeps a full record.** The settings, data checksums, code version and package versions are saved with the result, so a run can be repeated and compared.
- **Models are tested on data they haven't seen.** A trained model can also be tried, unchanged, on a second group of samples.
- **It says when it isn't sure.** Reports list their own limits, and NEXUS refuses data it can't read safely instead of guessing.
- **It's tested against known answers.** The made-up data has effects planted in it, so the tests can check that NEXUS finds them.

## Try it

You need [uv](https://docs.astral.sh/uv/getting-started/installation/) and Docker. uv installs
Python 3.12 if it is missing.

```bash
cp .env.example .env              # Windows PowerShell: Copy-Item .env.example .env
docker compose up -d --wait       # start PostgreSQL
uv sync                           # create .venv and install the locked dependencies
uv run alembic upgrade head       # create the database tables
```

If port 5432 is taken, set `POSTGRES_PORT` in `.env` and use the same port in `DATABASE_URL`.

Then run the whole thing on made-up data:

```bash
uv run nexus demo
```

The reports are written to `var/demo`. To open the dashboard, start the API and a worker, and make yourself a key, as described in [Run the platform](docs/GUIDE.md#run-the-platform).

## Read more

- [Guide](docs/GUIDE.md): every engine, the dashboard, the API, all the commands and using your own data
- [Known issues](docs/KNOWN_ISSUES.md) and [next steps](docs/NEXT_STEPS.md)
- [Test results](docs/TEST_RESULTS.md), [security review](docs/SECURITY_REVIEW.md) and [performance review](docs/PERFORMANCE_REVIEW.md)
- [Architecture decisions](docs/ARCHITECTURE_DECISIONS.md) and [where the data comes from](docs/DATA_SOURCES.md)
- [Contributing](CONTRIBUTING.md)

The pictures are drawn by [`scripts/readme.mjs`](scripts/readme.mjs), in the [STIX Two](https://www.stixfonts.org) typeface.

## Copyright

© 2026 Arl-Heb. All rights reserved. The code is here to read; no licence is granted to reuse it.
The Vega libraries in `apps/dashboard/static/vendor` keep their own licences.
