"""Search with BLAST+ or HMMER, if installed.

Sequences go through files we write ourselves, so nothing from a dataset ends up on a command line.
"""

import os
import re
import shutil
import subprocess  # nosec B404 - fixed programs, constant arguments, no shell
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from nexus.core.errors import ToolUnavailableError
from nexus.datasets.sequences import ProteinSequence
from nexus.engines.proteins.schemas import DatabaseHit, SearchTool

# A search of a few thousand sequences finishes in seconds; this catches a hang.
_TIMEOUT_SECONDS = 1800
_BLAST_COLUMNS = "6 qseqid sseqid nident length qlen slen qstart qend sstart send evalue bitscore"
_VERSION = re.compile(r"\d+\.\d+[\w.+]*")


@dataclass(frozen=True)
class ToolRun:
    tool: SearchTool
    version: str
    arguments: list[str]


def _executable(name: str) -> str:
    path = shutil.which(name)
    if path is None:
        raise ToolUnavailableError(
            f"{name} is not installed. Install BLAST+ (blastp, makeblastdb) or HMMER (phmmer, "
            "hmmscan, hmmpress), "
            "or use the all-against-all similarity analysis instead."
        )
    return path


def _execute(arguments: Sequence[str], directory: Path) -> str:
    try:
        result = subprocess.run(  # noqa: S603  # nosec B603 - no shell, arguments are not user text
            arguments,
            capture_output=True,
            text=True,
            timeout=_TIMEOUT_SECONDS,
            check=True,
            cwd=directory,
        )
    except subprocess.TimeoutExpired:
        raise ToolUnavailableError(
            f"{Path(arguments[0]).name} did not finish within {_TIMEOUT_SECONDS} seconds"
        ) from None
    except subprocess.CalledProcessError as error:
        # The tools print the reason on stderr; its last line is the useful part.
        reason = (error.stderr or "").strip().splitlines()[-1:] or ["no output"]
        raise ToolUnavailableError(f"{Path(arguments[0]).name} failed: {reason[0][:200]}") from None
    return result.stdout


def tool_version(name: str) -> str:
    """Ask the program itself, so the run records what really ran."""
    executable = _executable(name)
    with tempfile.TemporaryDirectory() as directory:
        flag = "-version" if name.startswith(("blastp", "makeblastdb")) else "-h"
        output = _execute([executable, flag], Path(directory))
    match = _VERSION.search(output)
    return match[0] if match else "unknown"


def write_fasta(sequences: Sequence[ProteinSequence], path: Path) -> None:
    """No descriptions; the tools truncate them anyway."""
    path.write_text(
        "".join(f">{item.identifier}\n{item.residues}\n" for item in sequences),
        encoding="utf-8",
        newline="\n",
    )


def _hit(
    query: ProteinSequence,
    target: ProteinSequence,
    identity: float | None,
    span: tuple[int, int, int, int],
    e_value: float,
    bit_score: float,
) -> DatabaseHit:
    query_start, query_end, target_start, target_end = span
    return DatabaseHit(
        query=query.identifier,
        target=target.identifier,
        target_description=target.description,
        identity=identity,
        query_coverage=(query_end - query_start + 1) / len(query.residues),
        target_coverage=(target_end - target_start + 1) / len(target.residues),
        e_value=e_value,
        bit_score=bit_score,
    )


def _blast(
    queries: Sequence[ProteinSequence],
    targets: Sequence[ProteinSequence],
    directory: Path,
    max_e_value: float,
    max_hits: int,
    threads: int,
) -> tuple[list[DatabaseHit], ToolRun]:
    write_fasta(queries, directory / "query.fasta")
    write_fasta(targets, directory / "reference.fasta")
    _execute(
        [
            _executable("makeblastdb"),
            "-in", "reference.fasta",
            "-dbtype", "prot",
            "-out", "reference",
        ],
        directory,
    )  # fmt: skip
    arguments = [
        _executable("blastp"),
        "-query", "query.fasta",
        "-db", "reference",
        "-outfmt", _BLAST_COLUMNS,
        "-evalue", repr(max_e_value),
        "-max_target_seqs", str(max_hits),
        "-num_threads", str(threads),
    ]  # fmt: skip
    output = _execute(arguments, directory)
    by_name = {item.identifier: item for item in [*queries, *targets]}
    hits = []
    for line in output.splitlines():
        fields = line.split("\t")
        identical, columns = int(fields[2]), int(fields[3])
        hits.append(
            _hit(
                by_name[fields[0]],
                by_name[fields[1]],
                identical / columns,
                (int(fields[6]), int(fields[7]), int(fields[8]), int(fields[9])),
                float(fields[10]),
                float(fields[11]),
            )
        )
    return hits, ToolRun("blastp", tool_version("blastp"), arguments[1:])


def _phmmer(
    queries: Sequence[ProteinSequence],
    targets: Sequence[ProteinSequence],
    directory: Path,
    max_e_value: float,
    threads: int,
) -> tuple[list[DatabaseHit], ToolRun]:
    write_fasta(queries, directory / "query.fasta")
    write_fasta(targets, directory / "reference.fasta")
    arguments = [
        _executable("phmmer"),
        "--domtblout", "hits.tsv",
        "--noali",
        "-E", repr(max_e_value),
        "--cpu", str(threads),
        "query.fasta",
        "reference.fasta",
    ]  # fmt: skip
    _execute(arguments, directory)
    by_name = {item.identifier: item for item in [*queries, *targets]}
    best: dict[tuple[str, str], DatabaseHit] = {}
    for line in (directory / "hits.tsv").read_text(encoding="utf-8").splitlines():
        if line.startswith("#"):
            continue
        # Whitespace-separated; identifiers never contain spaces, the description is last.
        fields = line.split()
        target_name, query_name = fields[0], fields[3]
        hit = _hit(
            by_name[query_name],
            by_name[target_name],
            # HMMER reports no identity count, only a profile alignment.
            None,
            (int(fields[15]), int(fields[16]), int(fields[17]), int(fields[18])),
            float(fields[6]),
            float(fields[7]),
        )
        # Several domains can match; keep the longest alignment of each pair.
        key = (query_name, target_name)
        if key not in best or hit.query_coverage > best[key].query_coverage:
            best[key] = hit
    return list(best.values()), ToolRun("phmmer", tool_version("phmmer"), arguments[1:])


def _hmmscan(
    queries: Sequence[ProteinSequence],
    library: Path,
    directory: Path,
    max_e_value: float,
    threads: int,
) -> tuple[list[DatabaseHit], ToolRun]:
    """hmmscan needs a pressed library, so press a copy and leave the registered file alone."""
    write_fasta(queries, directory / "query.fasta")
    copied = directory / "library.hmm"
    shutil.copyfile(library, copied)
    _execute([_executable("hmmpress"), copied.name], directory)
    arguments = [
        _executable("hmmscan"),
        "--domtblout", "hits.tsv",
        "--noali",
        "-E", repr(max_e_value),
        "--cpu", str(threads),
        copied.name,
        "query.fasta",
    ]  # fmt: skip
    _execute(arguments, directory)
    by_name = {item.identifier: item for item in queries}
    best: dict[tuple[str, str], DatabaseHit] = {}
    for line in (directory / "hits.tsv").read_text(encoding="utf-8").splitlines():
        if line.startswith("#"):
            continue
        fields = line.split()
        profile_name, profile_length, query_name = fields[0], int(fields[2]), fields[3]
        query = by_name[query_name]
        query_start, query_end = int(fields[17]), int(fields[18])
        profile_start, profile_end = int(fields[15]), int(fields[16])
        hit = DatabaseHit(
            query=query_name,
            target=profile_name,
            target_description=" ".join(fields[22:]).removeprefix("- ").strip(" -"),
            # A profile is not a sequence, so there is no pair of residues to call identical.
            identity=None,
            query_coverage=(query_end - query_start + 1) / len(query.residues),
            target_coverage=(profile_end - profile_start + 1) / profile_length,
            e_value=float(fields[6]),
            bit_score=float(fields[7]),
        )
        key = (query_name, profile_name)
        if key not in best or hit.query_coverage > best[key].query_coverage:
            best[key] = hit
    return list(best.values()), ToolRun("hmmscan", tool_version("hmmscan"), arguments[1:])


def search_profiles(
    queries: Sequence[ProteinSequence],
    library: Path,
    max_e_value: float,
    max_hits: int,
    n_jobs: int,
) -> tuple[list[DatabaseHit], ToolRun]:
    """Strongest matches first."""
    threads = max(1, os.cpu_count() or 1) if n_jobs < 1 else n_jobs
    with tempfile.TemporaryDirectory() as name:
        hits, run = _hmmscan(queries, library, Path(name), max_e_value, threads)
    return _best_per_query(hits, max_hits), run


def _best_per_query(hits: Sequence[DatabaseHit], max_hits: int) -> list[DatabaseHit]:
    ordered = sorted(hits, key=lambda hit: (hit.query, hit.e_value, -hit.bit_score))
    kept: list[DatabaseHit] = []
    counts: dict[str, int] = {}
    for hit in ordered:
        counts[hit.query] = counts.get(hit.query, 0) + 1
        if counts[hit.query] <= max_hits:
            kept.append(hit)
    return kept


def search(
    queries: Sequence[ProteinSequence],
    targets: Sequence[ProteinSequence],
    tool: SearchTool,
    max_e_value: float,
    max_hits: int,
    n_jobs: int,
) -> tuple[list[DatabaseHit], ToolRun]:
    """Strongest matches first."""
    # scikit-learn's -1 means every core; both tools want an actual count.
    threads = max(1, os.cpu_count() or 1) if n_jobs < 1 else n_jobs
    with tempfile.TemporaryDirectory() as name:
        directory = Path(name)
        if tool == "blastp":
            hits, run = _blast(queries, targets, directory, max_e_value, max_hits, threads)
        else:
            hits, run = _phmmer(queries, targets, directory, max_e_value, threads)
    return _best_per_query(hits, max_hits), run
