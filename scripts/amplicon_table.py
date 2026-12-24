"""Turn a study's raw 16S V4 reads into a table of lineages, for studies MGnify has not processed.

    uv run python scripts/amplicon_table.py runs.txt WORKDIR

``runs.txt`` names one public SRA run a line. The script downloads each from NCBI's open data
bucket, joins its read pairs, resolves the reads to exact sequences, and names those against the
SILVA reference that MGnify's pipeline 5.0 uses, so that the names match a table from
``nexus fetch-mgnify``. It writes ``lineages.tsv`` in MGnify's own layout and ``steps.json``, which
says what each step kept. Everything already in WORKDIR is reused.

It needs ``fastq-dump`` (sra-toolkit) and ``vsearch`` on the path, and about 10 GB of disk. It is a
script rather than an engine because it covers one primer pair, 515F to 806R with the primers
already removed, and has been checked on one study.
"""

import argparse
import json
import re
import subprocess  # nosec B404 - fixed programs, and run names that were checked
import tarfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx2 as httpx
import pandas as pd

READS_URL = "https://sra-pub-run-odp.s3.amazonaws.com/sra/{run}/{run}"
REFERENCE_URL = (
    "https://ftp.ebi.ac.uk/pub/databases/metagenomics/pipeline-5.0/ref-dbs/"
    "silva_ssu-20200130.tar.gz"
)
RUN = re.compile(r"^[SED]RR\d{5,10}$")
# The V4 region between the 515F and 806R primers, as it lies in a full-length gene.
V4 = re.compile(r"GTG[CT]CAGC[AC]GCCGCGGTAA([ACGTN]{200,320})ATTAGA[AT]ACCC[CGT][AGT]GTAGTCC")
# The identity a match needs before a name at that rank is believed (Yarza et al. 2014,
# doi:10.1038/nrmicro3330), and the share of equally good matches that have to agree on it.
RANK_IDENTITY = {"g__": 94.5, "f__": 86.5, "o__": 82.0, "c__": 78.5, "p__": 75.0, "sk__": 70.0}
AGREEMENT = 0.8


def _run(*command: str | Path) -> None:
    subprocess.run([str(part) for part in command], check=True, capture_output=True)  # noqa: S603  # nosec B603


def _download(url: str, target: Path) -> bool:
    """Resumes a partial file. False if it doesn't exist."""
    part = target.with_suffix(".part")
    for _ in range(10):
        have = part.stat().st_size if part.exists() else 0
        try:
            with httpx.stream(
                "GET", url, headers={"Range": f"bytes={have}-"} if have else {}, timeout=60.0
            ) as response:
                if response.status_code == 404:
                    return False
                response.raise_for_status()
                with part.open("ab" if response.status_code == 206 else "wb") as handle:
                    for block in response.iter_bytes():
                        handle.write(block)
        except httpx.TransportError:
            continue
        part.rename(target)
        return True
    raise SystemExit(f"{url} kept dropping the connection")


def merge(run: str, work: Path) -> dict[str, int] | None:
    """None if the archive doesn't have the run."""
    final, counts = work / f"{run}.fa", work / f"{run}.json"
    if not counts.exists():
        archive = work / run
        if not archive.exists() and not _download(READS_URL.format(run=run), archive):
            return None
        _run("fastq-dump", "--split-files", "-O", work, archive)
        first, second = work / f"{run}_1.fastq", work / f"{run}_2.fastq"
        joined, unique = work / f"{run}.joined", work / f"{run}.unique"
        _run("vsearch", "--threads", "1", "--fastq_mergepairs", first, "--reverse", second,
             "--fastq_minovlen", "100", "--fastq_maxdiffs", "15", "--fastq_maxee", "1.0",
             "--fastq_minmergelen", "240", "--fastq_maxmergelen", "270",
             "--fastaout", joined)  # fmt: skip
        _run("vsearch", "--threads", "1", "--derep_fulllength", joined, "--sizeout",
             "--output", unique)  # fmt: skip
        kept = 0
        with unique.open() as source, final.open("w") as sink:
            for line in source:
                if line.startswith(">"):
                    size = int(line.rpartition("size=")[2].strip(";\n"))
                    kept += size
                    line = f">{run}.{kept};sample={run};size={size}\n"
                sink.write(line)
        with first.open() as handle:
            read = sum(1 for _ in handle) // 4
        counts.write_text(json.dumps({"read": read, "joined": kept}))
        for leftover in (first, second, joined, unique, archive):
            leftover.unlink()
    loaded: dict[str, int] = json.loads(counts.read_text())
    return loaded


def reference(work: Path) -> tuple[Path, dict[str, Counter[str]]]:
    """The V4 region of every prokaryote, and which lineages share it."""
    fasta, names = work / "v4.fa", work / "v4.json"
    if not names.exists():
        archive = work / "silva_ssu.tar.gz"
        if not archive.exists() and not _download(REFERENCE_URL, archive):
            raise SystemExit(f"The reference is no longer at {REFERENCE_URL}")
        lineage: dict[str, str] = {}
        regions: defaultdict[str, Counter[str]] = defaultdict(Counter)

        def keep(name: str, parts: list[str]) -> None:
            if lineage.get(name, "").startswith(("sk__Bacteria", "sk__Archaea")):
                found = V4.search("".join(parts).upper().replace("U", "T"))
                if found:
                    regions[found.group(1)][lineage[name]] += 1

        with tarfile.open(archive, "r|gz") as bundle:
            for member in bundle:
                handle = bundle.extractfile(member) if member.isfile() else None
                if handle is not None and member.name.endswith("slv_ssu_filtered2.txt"):
                    for raw in handle:
                        name, _, line = raw.decode().rstrip("\n").partition("\t")
                        lineage[name] = line.split("\t")[0]
                elif handle is not None and member.name.endswith("SSU.fasta"):
                    name = ""
                    parts: list[str] = []
                    for raw in handle:
                        text = raw.decode().strip()
                        if text.startswith(">"):
                            keep(name, parts)
                            name, parts = text[1:].split()[0], []
                        else:
                            parts.append(text)
                    keep(name, parts)
        with fasta.open("w") as sink:
            for index, region in enumerate(regions):
                sink.write(f">R{index}\n{region}\n")
        names.write_text(json.dumps({f"R{i}": c for i, c in enumerate(regions.values())}))
    return fasta, {name: Counter(c) for name, c in json.loads(names.read_text()).items()}


def name_sequence(identity: float, lineages: Counter[str]) -> str:
    """The deepest name the identity supports and the best matches agree on."""
    total = sum(lineages.values())
    for rank, needed in RANK_IDENTITY.items():
        if identity < needed:
            continue
        cut: Counter[str] = Counter()
        for lineage, count in lineages.items():
            parts = lineage.split(";")
            at = next((i for i, p in enumerate(parts) if p.startswith(rank) and p != rank), None)
            if at is not None:
                cut[";".join(parts[: at + 1])] += count
        if cut:
            best, count = cut.most_common(1)[0]
            if count >= AGREEMENT * total:
                return best
    return "Unassigned"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("runs", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    arguments = parser.parse_args()
    runs = arguments.runs.read_text().split()
    wrong = [run for run in runs if not RUN.match(run)]
    if wrong:
        raise SystemExit(f"Not run accessions: {', '.join(wrong[:5])}")
    work: Path = arguments.work
    reads = work / "reads"
    reads.mkdir(parents=True, exist_ok=True)
    threads = ("--threads", str(arguments.threads), "--sizein")

    with ThreadPoolExecutor(arguments.threads) as pool:
        merged = dict(zip(runs, pool.map(lambda run: merge(run, reads), runs), strict=True))
    missing = [run for run, counts in merged.items() if counts is None]
    found = {run: counts for run, counts in merged.items() if counts is not None}
    everything = work / "all.fa"
    with everything.open("w") as sink:
        for run in found:
            sink.write((reads / f"{run}.fa").read_text())

    unique, denoised, clean = work / "unique.fa", work / "denoised.fa", work / "sequences.fa"
    _run("vsearch", "--derep_fulllength", everything, "--sizein", "--sizeout",
         "--minuniquesize", "8", "--output", unique)  # fmt: skip
    _run("vsearch", "--cluster_unoise", unique, *threads, "--sizeout", "--minsize", "8",
         "--centroids", denoised)  # fmt: skip
    _run("vsearch", "--uchime3_denovo", denoised, "--sizein", "--relabel", "ASV",
         "--nonchimeras", clean)  # fmt: skip
    counts_file, hits_file = work / "counts.tsv", work / "hits.tsv"
    _run("vsearch", "--usearch_global", everything, *threads, "--db", clean, "--id", "0.97",
         "--otutabout", counts_file)  # fmt: skip
    fasta, lineages = reference(work)
    _run("vsearch", "--usearch_global", clean, "--threads", str(arguments.threads), "--db", fasta,
         "--id", "0.7", "--maxaccepts", "100", "--maxrejects", "500", "--top_hits_only",
         "--userout", hits_file, "--userfields", "query+target+id")  # fmt: skip

    hits = pd.read_csv(hits_file, sep="\t", names=["query", "target", "identity"])
    names = {}
    for query, group in hits.groupby("query"):
        shared: Counter[str] = sum((lineages[t] for t in group["target"]), Counter())
        names[query] = name_sequence(float(group["identity"].max()), shared)
    table = pd.read_csv(counts_file, sep="\t", index_col=0)
    table = table.groupby([names.get(name, "Unassigned") for name in table.index]).sum()
    table.to_csv(work / "lineages.tsv", sep="\t", index_label="#SampleID")
    steps = {
        "runs": len(found),
        "missing_runs": missing,
        "read_pairs": sum(counts["read"] for counts in found.values()),
        "joined": sum(counts["joined"] for counts in found.values()),
        "sequences": len(names),
        "assigned_to_a_sequence": int(table.to_numpy().sum()),
        "placed_in_a_genus": int(table[table.index.str.contains("g__")].to_numpy().sum()),
    }
    (work / "steps.json").write_text(json.dumps(steps, indent=2) + "\n")
    print(json.dumps(steps, indent=2))


if __name__ == "__main__":
    main()
