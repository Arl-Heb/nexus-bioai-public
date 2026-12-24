"""All our RDKit calls. Its stubs miss functions that are built at import, so the type exemptions
stay in here.
"""
# mypy: disable-error-code="attr-defined"

import gzip
import io
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Literal

import rdkit
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import (
    QED,
    AllChem,
    Crippen,
    Descriptors,
    rdFingerprintGenerator,
    rdMMPA,
    rdMolDescriptors,
)
from rdkit.Chem.Draw import rdMolDraw2D
from rdkit.Chem.FilterCatalog import FilterCatalog, FilterCatalogParams
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold

Molecule = Any
Fingerprint = Any

MORGAN_RADIUS = 2
MORGAN_BITS = 2048
_GENERATOR = rdFingerprintGenerator.GetMorganGenerator(radius=MORGAN_RADIUS, fpSize=MORGAN_BITS)


# Canonicalising tautomers enumerates them, which grows quickly with the number of movable
# hydrogens, so it is skipped for large molecules rather than left to run for minutes.
TAUTOMER_ATOM_LIMIT = 100

_UNCHARGER = rdMolStandardize.Uncharger()
_TAUTOMERS = rdMolStandardize.TautomerEnumerator()


@dataclass(frozen=True)
class Standardised:
    molecule: Molecule
    smiles: str
    inchikey: str
    skeleton: str
    desalted: bool
    neutralised: bool
    retautomerised: bool
    tautomers_skipped: bool

    @property
    def changed(self) -> bool:
        return self.desalted or self.neutralised or self.retautomerised


def standardise(molecule: Molecule) -> Standardised:
    """Largest fragment, neutral, canonical tautomer. Otherwise a salt looks like a new compound."""
    with quiet():
        cleaned = rdMolStandardize.Cleanup(molecule)
        parent = rdMolStandardize.FragmentParent(cleaned)
        desalted = Chem.MolToSmiles(parent) != Chem.MolToSmiles(cleaned)
        neutral = _UNCHARGER.uncharge(parent)
        neutralised = Chem.MolToSmiles(neutral) != Chem.MolToSmiles(parent)
        skipped = int(neutral.GetNumHeavyAtoms()) > TAUTOMER_ATOM_LIMIT
        final = neutral if skipped else _TAUTOMERS.Canonicalize(neutral)
        smiles = str(Chem.MolToSmiles(final))
        key = str(Chem.MolToInchiKey(final))
    return Standardised(
        molecule=final,
        smiles=smiles,
        inchikey=key,
        # The first block of an InChIKey is the skeleton: it ignores stereochemistry, isotopes and
        # protonation, so two records that differ only in those collapse onto one value.
        skeleton=key.split("-")[0],
        desalted=desalted,
        neutralised=neutralised,
        retautomerised=not skipped and smiles != str(Chem.MolToSmiles(neutral)),
        tautomers_skipped=skipped,
    )


def inchikey(molecule: Molecule) -> str:
    with quiet():
        return str(Chem.MolToInchiKey(molecule))


def version() -> str:
    return str(rdkit.__version__)


@contextmanager
def quiet() -> Iterator[None]:
    """RDKit writes to stderr, which would break the JSON logs."""
    RDLogger.DisableLog("rdApp.*")
    try:
        yield
    finally:
        RDLogger.EnableLog("rdApp.*")


def parse(smiles: str) -> Molecule | None:
    """SMILES to molecule, without RDKit's messages."""
    with quiet():
        return Chem.MolFromSmiles(smiles)


def canonical_smiles(molecule: Molecule) -> str:
    return str(Chem.MolToSmiles(molecule))


def formal_charge(molecule: Molecule) -> int:
    return int(Chem.GetFormalCharge(molecule))


def heavy_atoms(molecule: Molecule) -> int:
    return int(molecule.GetNumHeavyAtoms())


def average_mass(molecule: Molecule) -> float:
    """In daltons, averaged over natural isotopes."""
    return float(Descriptors.MolWt(molecule))


def log_p(molecule: Molecule) -> float:
    """Wildman-Crippen estimate."""
    return float(Crippen.MolLogP(molecule))


def polar_surface_area(molecule: Molecule) -> float:
    """Ertl's TPSA, in square angstrom."""
    return float(rdMolDescriptors.CalcTPSA(molecule))


def hydrogen_bond_donors(molecule: Molecule) -> int:
    return int(rdMolDescriptors.CalcNumHBD(molecule))


def hydrogen_bond_acceptors(molecule: Molecule) -> int:
    return int(rdMolDescriptors.CalcNumHBA(molecule))


def rotatable_bonds(molecule: Molecule) -> int:
    return int(rdMolDescriptors.CalcNumRotatableBonds(molecule))


def rings(molecule: Molecule) -> int:
    return int(rdMolDescriptors.CalcNumRings(molecule))


def aromatic_rings(molecule: Molecule) -> int:
    return int(rdMolDescriptors.CalcNumAromaticRings(molecule))


def fraction_sp3(molecule: Molecule) -> float:
    """Share of carbons that are saturated."""
    return float(rdMolDescriptors.CalcFractionCSP3(molecule))


def drug_likeness(molecule: Molecule) -> float:
    """QED, 0 to 1."""
    return float(QED.qed(molecule))


def murcko_scaffold(molecule: Molecule) -> str:
    return str(Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(molecule)))


def fingerprint(molecule: Molecule) -> Fingerprint:
    """Morgan fingerprint."""
    return _GENERATOR.GetFingerprint(molecule)


def tanimoto(first: Fingerprint, second: Fingerprint) -> float:
    return float(DataStructs.TanimotoSimilarity(first, second))


def bulk_tanimoto(query: Fingerprint, others: list[Fingerprint]) -> list[float]:
    return [float(value) for value in DataStructs.BulkTanimotoSimilarity(query, others)]


# PAINS is assay interference, BRENK is poor starting points, NIH is reactive or unwanted groups.
# The rest are the screening-deck rules of one organisation each, applied only when a run asks
# for them. RDKit's CHEMBL_BMS is the NIH set under another name, filter for filter, so it is
# deliberately not offered: a run naming both would count the same alerts twice.
AlertCatalogue = Literal[
    "PAINS",
    "BRENK",
    "NIH",
    "ZINC",
    "CHEMBL_Glaxo",
    "CHEMBL_Inpharmatica",
    "CHEMBL_LINT",
    "CHEMBL_MLSMR",
    "CHEMBL_SureChEMBL",
]
ALERT_CATALOGUES: tuple[AlertCatalogue, ...] = ("PAINS", "BRENK", "NIH")
"""Applied unless a run says otherwise. The others are a deck policy rather than chemistry."""
_CATALOGUES: dict[str, FilterCatalog] = {}


def _catalogue(name: str) -> FilterCatalog:
    """Cached, because building a catalogue takes the better part of a second."""
    if name not in _CATALOGUES:
        parameters = FilterCatalogParams()
        parameters.AddCatalog(getattr(FilterCatalogParams.FilterCatalogs, name))
        _CATALOGUES[name] = FilterCatalog(parameters)
    return _CATALOGUES[name]


def structural_alerts(
    molecule: Molecule, catalogues: Sequence[str] = ALERT_CATALOGUES
) -> list[tuple[str, str]]:
    """(catalogue, filter) for each alert. They're about assays, not toxicity."""
    found: set[tuple[str, str]] = set()
    for name in catalogues:
        catalogue = _catalogue(name)
        found.update(
            (name, str(entry.GetDescription())) for entry in catalogue.GetMatches(molecule)
        )
    return sorted(found)


MAX_SUBSTITUENT_ATOMS = 13
"""A cut whose smaller side is larger than this is not a substitution but a different molecule."""


def single_cuts(molecule: Molecule) -> list[tuple[str, str]]:
    """Break each acyclic single bond: (larger side, smaller side). This is what matched pairs are
    built from.

    Both sides mark the cut with [*:1]. Anything over MAX_SUBSTITUENT_ATOMS on the small side is
    skipped.
    """
    cuts = []
    for _, fragments in rdMMPA.FragmentMol(molecule, maxCuts=1, resultsAsMols=False):
        parts = [parse(part) for part in fragments.split(".")]
        if len(parts) != 2 or any(part is None for part in parts):
            continue
        first, second = sorted(
            (part for part in parts if part is not None), key=heavy_atoms, reverse=True
        )
        if heavy_atoms(second) - 1 > MAX_SUBSTITUENT_ATOMS:
            continue
        cuts.append((canonical_smiles(first), canonical_smiles(second)))
    return cuts


@dataclass(frozen=True)
class SdfRecord:
    """`molecule` is None if RDKit refused it."""

    title: str
    tags: dict[str, str]
    molecule: Molecule | None
    in_space: bool = False
    """Whether the record carried 3D coordinates. A 2D depiction is not worth reporting."""


def read_sdf(path: str, maximum: int) -> tuple[list[SdfRecord], bool]:
    """Records, and whether there were more than `maximum`.

    Gzip is detected from the first two bytes, because the registry renames files. Bad structures
    come back with molecule None so the caller can name them.
    """
    records: list[SdfRecord] = []
    with open(path, "rb") as head:
        packed = head.read(2) == b"\x1f\x8b"
    stream = gzip.open(path, "rb") if packed else open(path, "rb")  # noqa: SIM115
    with quiet(), stream:
        supplier = Chem.ForwardSDMolSupplier(
            stream, sanitize=True, removeHs=True, strictParsing=True
        )
        for molecule in supplier:
            if len(records) >= maximum:
                return records, True
            if molecule is None:
                records.append(SdfRecord(title="", tags={}, molecule=None))
                continue
            tags = {name: molecule.GetProp(name) for name in molecule.GetPropNames()}
            title = molecule.GetProp("_Name") if molecule.HasProp("_Name") else ""
            in_space = any(
                molecule.GetConformer(index).Is3D() for index in range(molecule.GetNumConformers())
            )
            records.append(
                SdfRecord(title=title.strip(), tags=tags, molecule=molecule, in_space=in_space)
            )
    return records, False


def write_sdf(
    records: Sequence[tuple[str, Molecule, dict[str, str]]], *, in_space: bool = False
) -> str:
    """`in_space` embeds 3D coordinates. RDKit writes flat ones by default."""
    buffer = io.StringIO()
    writer = Chem.SDWriter(buffer)
    with quiet():
        for title, molecule, tags in records:
            written = Chem.Mol(molecule)
            if in_space:
                written = Chem.AddHs(written)
                AllChem.EmbedMolecule(written, randomSeed=7)
                written = Chem.RemoveHs(written)
            if title:
                written.SetProp("_Name", title)
            for key, value in tags.items():
                written.SetProp(key, value)
            writer.write(written)
    writer.close()
    return buffer.getvalue()


FRAGMENT_WIDTH = 150
FRAGMENT_HEIGHT = 110


def draw(smiles: str, width: int = FRAGMENT_WIDTH, height: int = FRAGMENT_HEIGHT) -> str | None:
    """SVG with no background, or None if it won't parse."""
    molecule = parse(smiles)
    if molecule is None:
        return None
    # A map number is how a fragment records which attachment point it was cut at. It belongs
    # in the SMILES, not on a drawing, where it reads as part of the structure.
    for atom in molecule.GetAtoms():
        atom.SetAtomMapNum(0)
    with quiet():
        drawer = rdMolDraw2D.MolDraw2DSVG(width, height)
        # The stubs give drawOptions() a type that cannot be assigned into, so take it as Any.
        options: Any = drawer.drawOptions()
        options.clearBackground = False
        rdMolDraw2D.PrepareAndDrawMolecule(drawer, molecule)
        drawer.FinishDrawing()
    text: str = drawer.GetDrawingText()
    return text
