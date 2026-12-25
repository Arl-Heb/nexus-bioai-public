"""Read compound sets: CSV or TSV with compound_id and smiles, or SDF. Extra columns come along as
properties.

SDF coordinates are dropped, nothing uses them.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel, Field

from nexus.chem import (
    SdfRecord,
    Standardised,
    average_mass,
    canonical_smiles,
    formal_charge,
    heavy_atoms,
    parse,
    read_sdf,
    standardise,
)
from nexus.core.errors import InvalidInputError
from nexus.core.text import agree, many
from nexus.datasets.checks import DatasetCheck, examples
from nexus.datasets.manifest import DatasetManifest, FileRole

ID_COLUMN = "compound_id"
SMILES_COLUMN = "smiles"
_SUFFIXES = {".csv", ".tsv", ".sdf"}


def _kind(name: str) -> str:
    """File type, ignoring .gz."""
    stem = Path(name)
    if stem.suffix.lower() == ".gz":
        stem = Path(stem.stem)
    return stem.suffix.lower()


_MAX_COMPOUNDS = 200_000
# Above this a structure is a polymer or a protein, not a small molecule.
_MAX_HEAVY_ATOMS = 200
_MAX_MASS = 2000.0


class CompoundSummary(BaseModel):
    kind: Literal["compounds"] = "compounds"
    compound_count: int
    distinct_structures: int
    distinct_skeletons: int = Field(
        default=0, description="Structures left after salts, charges and tautomers are reconciled"
    )
    property_columns: list[str] = []
    mean_heavy_atoms: float = 0.0


@dataclass(frozen=True)
class Compound:
    """`molecule` is an RDKit object, don't store it."""

    identifier: str
    smiles: str
    canonical_smiles: str
    molecule: Any
    properties: dict[str, Any]
    standard: Standardised


CompoundCheck = DatasetCheck[list[Compound], CompoundSummary]


def _identifier_of(record: SdfRecord, tag: str | None) -> str:
    """The compound_id tag, or the title line."""
    if tag is not None:
        return record.tags.get(tag, "").strip()
    return record.title


def _read_sdf(path: Path, name: str, check: CompoundCheck) -> pd.DataFrame | None:
    """Same table as the CSV path, so the checks are shared."""
    records, more = read_sdf(str(path), _MAX_COMPOUNDS)
    if more:
        check.error("too_many", f"{name}: more than {_MAX_COMPOUNDS} compounds")
        return None
    if not records:
        check.error("empty_table", f"{name}: the file has no compounds")
        return None
    unreadable = [index for index, item in enumerate(records, start=1) if item.molecule is None]
    if unreadable:
        check.error(
            "invalid_structure",
            f"{name}: records RDKit cannot read, counted from the top of the file: "
            f"{examples([str(index) for index in unreadable])}",
        )
        return None

    names = {key.lower(): key for item in records for key in item.tags}
    tag = names.get(ID_COLUMN)
    if tag is None and not all(item.title for item in records):
        check.error(
            "missing_identifiers",
            f"{name}: no {ID_COLUMN} tag, and {sum(not item.title for item in records)} of "
            f"{many(len(records), 'record')} {agree(len(records), 'has', 'have')} no title line "
            "either, so they cannot be named",
        )
        return None
    if any(item.in_space for item in records):
        check.warn(
            "coordinates_dropped",
            f"{name}: the records carry three-dimensional coordinates. The connection table is "
            "kept and the coordinates are not, so a pose or a conformer in this file is lost.",
        )

    properties = sorted({key for item in records for key in item.tags} - {tag})
    rows = [
        {
            ID_COLUMN: _identifier_of(item, tag),
            SMILES_COLUMN: canonical_smiles(item.molecule),
            **{key: item.tags.get(key, "") for key in properties},
        }
        for item in records
    ]
    return pd.DataFrame(rows, dtype=str)


def _read(path: Path, name: str, check: CompoundCheck) -> pd.DataFrame | None:
    if _kind(name) == ".sdf":
        return _read_sdf(path, name, check)
    separator = "\t" if _kind(name) == ".tsv" else ","
    # The compression is read from the bytes, not from the path: a registered file is stored
    # under a name of the registry's choosing, and pandas would otherwise infer from that.
    with open(path, "rb") as head:
        compression: Literal["gzip", "infer"] = "gzip" if head.read(2) == b"\x1f\x8b" else "infer"
    try:
        table = pd.read_csv(
            path, sep=separator, dtype=str, keep_default_na=False, compression=compression
        )
    except UnicodeDecodeError:
        check.error("not_utf8", f"{name}: the file is not UTF-8 text")
        return None
    except (pd.errors.ParserError, pd.errors.EmptyDataError) as error:
        check.error("unreadable_table", f"{name}: {error}")
        return None
    missing = {ID_COLUMN, SMILES_COLUMN} - set(table.columns)
    if missing:
        check.error("missing_column", f"{name}: no column {' and no '.join(sorted(missing))}")
        return None
    if len(table) > _MAX_COMPOUNDS:
        check.error("too_many", f"{name}: more than {_MAX_COMPOUNDS} compounds")
        return None
    if table.empty:
        check.error("empty_table", f"{name}: the file has no compounds")
        return None
    return table


def _parse_rows(table: pd.DataFrame, check: CompoundCheck) -> list[Compound]:
    properties = [name for name in table.columns if name not in (ID_COLUMN, SMILES_COLUMN)]
    compounds, unparsed = [], []
    for row in table.to_dict("records"):
        identifier, smiles = str(row[ID_COLUMN]).strip(), str(row[SMILES_COLUMN]).strip()
        molecule = parse(smiles) if smiles else None
        if molecule is None:
            unparsed.append(identifier or "(no identifier)")
            continue
        compounds.append(
            Compound(
                identifier=identifier,
                smiles=smiles,
                canonical_smiles=canonical_smiles(molecule),
                molecule=molecule,
                properties={name: row[name] for name in properties},
                standard=standardise(molecule),
            )
        )
    if unparsed:
        check.error("invalid_smiles", f"SMILES that RDKit cannot parse: {examples(unparsed)}")
    return compounds


def _check_compounds(compounds: Sequence[Compound], check: CompoundCheck) -> None:
    large_for_tautomers: list[str] = []
    identifiers = [item.identifier for item in compounds]
    if any(not name for name in identifiers):
        check.error("missing_identifiers", "Some compounds have no identifier")
    repeated = sorted({name for name in identifiers if identifiers.count(name) > 1})
    if repeated:
        check.error("duplicate_identifiers", f"Repeated identifiers: {examples(repeated)}")

    heavy = {item.identifier: heavy_atoms(item.molecule) for item in compounds}
    large = [name for name, atoms in heavy.items() if atoms > _MAX_HEAVY_ATOMS]
    heavy_mass = [item.identifier for item in compounds if average_mass(item.molecule) > _MAX_MASS]
    if large or heavy_mass:
        check.error(
            "not_a_small_molecule",
            f"Larger than {_MAX_HEAVY_ATOMS} heavy atoms or {_MAX_MASS:.0f} daltons: "
            f"{examples(sorted(set(large) | set(heavy_mass)))}",
        )

    structures = [item.canonical_smiles for item in compounds]
    duplicates = len(structures) - len(set(structures))
    if duplicates:
        check.warn(
            "duplicate_structures",
            f"{duplicates} compounds repeat another structure under a different identifier",
        )
    skeletons: dict[str, list[str]] = {}
    for item in compounds:
        skeletons.setdefault(item.standard.skeleton, []).append(item.identifier)
        if item.standard.tautomers_skipped:
            large_for_tautomers.append(item.identifier)
    hidden = [
        names
        for skeleton, names in skeletons.items()
        if len(names) > 1
        and len({item.canonical_smiles for item in compounds if item.identifier in names}) > 1
    ]
    if hidden:
        check.warn(
            "duplicate_after_standardisation",
            "Different structures that are the same compound once salts, charges and tautomers "
            f"are reconciled: {examples(['/'.join(names) for names in hidden])}",
        )
    if large_for_tautomers:
        check.warn(
            "tautomers_not_checked",
            f"Too large for tautomer canonicalisation, so a tautomer of one of these would not be "
            f"recognised: {examples(large_for_tautomers)}",
        )

    mixtures = [item.identifier for item in compounds if "." in item.canonical_smiles]
    charged = [
        item.identifier
        for item in compounds
        if formal_charge(item.molecule) != 0 and "." not in item.canonical_smiles
    ]
    if mixtures:
        check.warn(
            "mixtures",
            f"Several disconnected fragments, as a salt or a solvate has: {examples(mixtures)}",
        )
    if charged:
        check.warn(
            "charged", f"A net formal charge, so a salt may be stripped: {examples(charged)}"
        )


def check_compounds(manifest: DatasetManifest, paths: Mapping[str, Path]) -> CompoundCheck:
    check = CompoundCheck()
    name = manifest.file(FileRole.COMPOUND_TABLE).name
    if _kind(name) not in _SUFFIXES:
        check.error("unsupported_format", f"{name}: use .csv, .tsv or .sdf, on its own or gzipped")
        return check
    table = _read(paths[name], name, check)
    if table is None:
        return check
    compounds = _parse_rows(table, check)
    if not compounds:
        if not check.errors:
            check.error("empty_table", f"{name}: the file has no compounds")
        return check
    _check_compounds(compounds, check)
    declared = manifest.study.sample_count
    if declared is not None and declared != len(table):
        check.error("sample_count", f"Manifest declares {declared} compounds, found {len(table)}")
    check.summary = CompoundSummary(
        compound_count=len(compounds),
        distinct_structures=len({item.canonical_smiles for item in compounds}),
        distinct_skeletons=len({item.standard.skeleton for item in compounds}),
        property_columns=[
            str(column) for column in table.columns if column not in (ID_COLUMN, SMILES_COLUMN)
        ],
        mean_heavy_atoms=sum(heavy_atoms(item.molecule) for item in compounds) / len(compounds),
    )
    if not check.errors:
        check.data = compounds
    return check


def load_compounds(
    manifest: DatasetManifest, paths: Mapping[str, Path], notices: list[str] | None = None
) -> list[Compound]:
    """Raises if unusable. Warnings go into `notices`."""
    check = check_compounds(manifest, paths)
    if check.data is None:
        raise InvalidInputError(
            "The dataset failed validation", [issue.model_dump() for issue in check.errors]
        )
    if notices is not None:
        notices.extend(issue.message for issue in check.issues if issue.severity == "warning")
    return check.data
