"""Compound descriptors against known molecules, and similarity against its definition."""

from dataclasses import replace
from datetime import date
from pathlib import Path

import pytest

from nexus.chem import (
    canonical_smiles,
    draw,
    fingerprint,
    parse,
    standardise,
    structural_alerts,
    tanimoto,
)
from nexus.core.errors import InvalidInputError
from nexus.datasets.compounds import Compound, load_compounds
from nexus.datasets.manifest import (
    Access,
    Biology,
    DatasetManifest,
    FileRole,
    ManifestFile,
    Modality,
    Source,
    Study,
)
from nexus.datasets.synthetic_compounds import (
    CORES,
    TABLE_NAME,
    SyntheticCompoundConfig,
    SyntheticCompounds,
    generate_compounds,
)
from nexus.engines.base import EngineInputs
from nexus.engines.compounds.analysis import (
    describe,
    lipinski_violations,
    neighbours,
    passes_veber,
    scaffolds,
)
from nexus.engines.compounds.engine import CompoundEngine
from nexus.engines.compounds.schemas import CompoundConfig, CompoundResult

pytestmark = pytest.mark.scientific

ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"
CAFFEINE = "Cn1c(=O)c2c(ncn2C)n(C)c1=O"
IBUPROFEN = "CC(C)Cc1ccc(cc1)C(C)C(=O)O"
# A catechol, which is in RDKit's PAINS catalogue.
CATECHOL = "Cc1ccc(cc1)C(=O)c1ccc(O)c(O)c1"


def compound(smiles: str, identifier: str = "X") -> Compound:
    molecule = parse(smiles)
    assert molecule is not None, smiles
    return Compound(
        identifier, smiles, canonical_smiles(molecule), molecule, {}, standardise(molecule)
    )


def test_descriptors_of_known_molecules() -> None:
    """Molecular weights follow the formula, and the other values match the literature."""
    aspirin = describe(compound(ASPIRIN, "aspirin"))
    # C9H8O4, so 9 x 12.011 + 8 x 1.008 + 4 x 15.999.
    assert aspirin.molecular_weight == pytest.approx(180.16, abs=0.01)
    assert (aspirin.hydrogen_bond_donors, aspirin.hydrogen_bond_acceptors) == (1, 3)
    assert aspirin.polar_surface_area == pytest.approx(63.6, abs=0.1)
    assert aspirin.aromatic_rings == 1
    assert aspirin.lipinski_violations == 0

    caffeine = describe(compound(CAFFEINE, "caffeine"))
    # C8H10N4O2.
    assert caffeine.molecular_weight == pytest.approx(194.19, abs=0.01)
    assert caffeine.rotatable_bonds == 0
    assert caffeine.rings == 2

    ibuprofen = describe(compound(IBUPROFEN, "ibuprofen"))
    # C13H18O2.
    assert ibuprofen.molecular_weight == pytest.approx(206.29, abs=0.01)
    assert ibuprofen.log_p > 3  # It is known to be lipophilic.
    assert ibuprofen.lipinski_violations == 0
    assert ibuprofen.passes_veber


def test_the_rules_count_what_they_are_meant_to_count() -> None:
    assert lipinski_violations(mass=499, partition=4.9, donors=5, acceptors=10) == 0
    assert lipinski_violations(mass=501, partition=4.9, donors=5, acceptors=10) == 1
    assert lipinski_violations(mass=501, partition=5.1, donors=6, acceptors=11) == 4
    assert passes_veber(rotatable=10, surface=140.0)
    assert not passes_veber(rotatable=11, surface=140.0)
    assert not passes_veber(rotatable=10, surface=140.1)


def test_a_known_interference_substructure_is_flagged() -> None:
    """A catechol is in the PAINS catalogue; caffeine is in none of the three."""
    catechol = describe(compound(CATECHOL, "catechol")).alerts
    assert "PAINS" in {alert.catalogue for alert in catechol}
    assert describe(compound(CAFFEINE, "caffeine")).alerts == []


def test_each_catalogue_is_named_beside_the_alert_it_raised() -> None:
    """The three disagree on purpose, so an alert without its catalogue says little."""
    quinone = describe(compound("O=C1C=CC(=O)C=C1", "quinone")).alerts
    raised = {alert.catalogue for alert in quinone}
    assert raised == {"PAINS", "BRENK", "NIH"}, "a quinone is in all three"
    assert all(alert.name for alert in quinone)

    # Aspirin is an approved drug and still raises an alert, from BRENK alone.
    aspirin = describe(compound(ASPIRIN, "aspirin")).alerts
    assert {alert.catalogue for alert in aspirin} == {"BRENK"}
    assert [alert.name for alert in aspirin] == ["phenol_ester"]


def test_a_screening_deck_catalogue_is_applied_only_when_it_is_asked_for() -> None:
    """The deck catalogues are one organisation's policy, so they are never on by default."""
    from rdkit import RDConfig

    collection = Path(RDConfig.RDDataDir) / "NCI" / "first_5K.smi"
    molecules = []
    with collection.open() as handle:
        for line in handle:
            parts = line.split()
            parsed = parse(parts[0]) if parts else None
            if parsed is not None:
                molecules.append(parsed)
            if len(molecules) == 500:
                break

    def share(catalogues: list[str]) -> float:
        flagged = sum(1 for item in molecules if structural_alerts(item, catalogues))
        return flagged / len(molecules)

    # Measured on a real and varied collection: the three applied by default already flag most
    # of it, and the broadest deck catalogue flags more again on its own. A flag from one of
    # these is a policy, not a fault, which is why they are opt-in and say so in the report.
    assert 0.5 < share(["PAINS", "BRENK", "NIH"]) < 0.8
    assert 0.5 < share(["CHEMBL_MLSMR"]) < 0.9
    assert share(["ZINC"]) < 0.2

    # RDKit's CHEMBL_BMS is the NIH set under another name, which is why it is not offered.
    assert [structural_alerts(item, ["NIH"]) for item in molecules[:200]] == [
        [("NIH", name) for _, name in structural_alerts(item, ["CHEMBL_BMS"])]
        for item in molecules[:200]
    ]


def test_only_the_catalogues_asked_for_are_applied() -> None:
    aspirin = compound(ASPIRIN, "aspirin")
    assert describe(aspirin, ["PAINS"]).alerts == []
    assert describe(aspirin, ["PAINS", "NIH"]).alerts == []
    assert [alert.catalogue for alert in describe(aspirin, ["BRENK"]).alerts] == ["BRENK"]


def test_similarity_is_one_against_itself_and_symmetric() -> None:
    first, second = (fingerprint(parse(text)) for text in (ASPIRIN, IBUPROFEN))
    assert tanimoto(first, first) == 1.0
    assert tanimoto(first, second) == tanimoto(second, first)
    assert 0.0 <= tanimoto(first, second) < 1.0
    # A molecule shares nothing with one built from different atoms.
    assert tanimoto(fingerprint(parse("C")), fingerprint(parse("c1ccccc1"))) == 0.0


def test_scaffolds_strip_side_chains_but_keep_ring_systems() -> None:
    groups = scaffolds(
        [compound("CCc1ccc(C)cc1", "A"), compound("CCCc1ccc(N)cc1", "B"), compound("CCCC", "C")]
    )
    # The two substituted benzenes share one scaffold; the chain has no ring system at all.
    by_scaffold = {group.scaffold: group.members for group in groups}
    assert by_scaffold["c1ccccc1"] == ["A", "B"]
    assert by_scaffold[""] == ["C"]


def test_neighbours_are_the_pairs_above_the_threshold() -> None:
    compounds = [compound(ASPIRIN, "A"), compound(ASPIRIN + "C", "B"), compound(CAFFEINE, "C")]
    pairs, compared = neighbours(compounds, 0.5)
    assert compared == 3
    assert [(pair.first, pair.second) for pair in pairs] == [("A", "B")]
    assert pairs[0].tanimoto >= 0.5
    # Every pair is counted once, whatever the threshold.
    assert neighbours(compounds, 0.01)[1] == 3


def test_every_template_combination_is_a_valid_structure() -> None:
    """The generator must never be able to write a structure RDKit cannot read."""
    from itertools import combinations

    from nexus.datasets.synthetic_compounds import CORES, SUBSTITUENTS

    for core in CORES:
        for left, right in combinations(range(len(SUBSTITUENTS)), 2):
            text = core.format(SUBSTITUENTS[left], SUBSTITUENTS[right])
            assert parse(text) is not None, text


def test_the_largest_set_the_generator_offers_is_distinct(tmp_path: Path) -> None:
    data = generate_compounds(SyntheticCompoundConfig(series=len(CORES), members=30))
    assert data.table["smiles"].nunique() == len(data.table)
    compounds = load_compounds(data.manifest, written(tmp_path, data))
    assert len(compounds) == len(CORES) * 30


def written(tmp_path: Path, data: SyntheticCompounds) -> dict[str, Path]:
    data.write(tmp_path)
    return {TABLE_NAME: tmp_path / TABLE_NAME}


def test_the_generated_series_are_recovered_as_scaffolds(tmp_path: Path) -> None:
    """Each generated series shares a core, so each should be one scaffold group."""
    data = generate_compounds(SyntheticCompoundConfig(series=4, members=6))
    compounds = load_compounds(data.manifest, written(tmp_path, data))
    groups = scaffolds(compounds)
    for group in groups:
        series = {data.series[name] for name in group.members}
        assert len(series) == 1, f"{group.scaffold} mixes series {series}"
    assert len(groups) >= 4


def test_the_engine_profiles_a_generated_set(tmp_path: Path) -> None:
    data = generate_compounds(SyntheticCompoundConfig(series=3, members=5))
    result = CompoundEngine().run(
        CompoundConfig(),
        EngineInputs(manifest=data.manifest, files=written(tmp_path, data)),
    )
    parsed = CompoundResult.model_validate(result.result.model_dump())
    assert parsed.compound_count == 15
    assert parsed.compared_pairs == 15 * 14 // 2
    assert len(parsed.descriptors) == 15
    # These are small fragments, so none of them breaks Lipinski's rules.
    assert parsed.lipinski_passing == 15
    assert {item.name for item in parsed.properties} >= {"molecular_weight", "log_p"}
    assert sum(len(group.members) for group in parsed.scaffolds) == 15
    assert sum(len(line.split("; ")) for line in parsed.clusters) == 15


def test_too_many_pairs_is_refused(tmp_path: Path) -> None:
    data = generate_compounds(SyntheticCompoundConfig(series=2, members=5))
    with pytest.raises(InvalidInputError, match="above the limit"):
        CompoundEngine().run(
            CompoundConfig(max_pairs=10),
            EngineInputs(manifest=data.manifest, files=written(tmp_path, data)),
        )


# Sodium acetylsalicylate: aspirin with its proton on sodium instead.
ASPIRIN_SALT = "CC(=O)Oc1ccccc1C(=O)[O-].[Na+]"
# Cyclohexanone drawn as its enol, which is the same compound.
ENOL = "OC1=CCCCC1"
KETONE = "O=C1CCCCC1"


def _compound_inputs(tmp_path: Path, rows: list[tuple[str, str]]) -> EngineInputs:
    """Write a small compound table and wrap it as engine inputs."""
    path = tmp_path / TABLE_NAME
    lines = ["compound_id,smiles", *[f"{name},{smiles}" for name, smiles in rows]]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    manifest = DatasetManifest(
        dataset_id="hand-written",
        name="Hand-written compounds",
        description="A few molecules written out for a test.",
        source=Source(repository="synthetic", retrieved_at=date(2026, 12, 22)),
        access=Access(classification="synthetic", license_or_terms="Written for a test"),
        biology=Biology(organism="synthetic", modality=Modality.COMPOUND),
        study=Study(design="Hand-written", sample_count=len(rows)),
        files=[ManifestFile(name=TABLE_NAME, role=FileRole.COMPOUND_TABLE)],
    )
    return EngineInputs(manifest=manifest, files={TABLE_NAME: path})


def test_a_salt_standardises_to_the_free_acid() -> None:
    salt = standardise(parse(ASPIRIN_SALT))
    assert salt.smiles == canonical_smiles(parse(ASPIRIN))
    assert salt.desalted
    assert salt.neutralised
    assert salt.skeleton == standardise(parse(ASPIRIN)).skeleton


def test_an_enol_standardises_to_its_ketone() -> None:
    enol = standardise(parse(ENOL))
    assert enol.smiles == canonical_smiles(parse(KETONE))
    assert enol.retautomerised
    assert not enol.desalted


def test_a_clean_molecule_is_left_alone() -> None:
    clean = standardise(parse(CAFFEINE))
    assert clean.smiles == canonical_smiles(parse(CAFFEINE))
    assert not clean.changed


def test_descriptors_of_a_salt_match_its_free_acid_once_standardised() -> None:
    salt = describe(compound(ASPIRIN_SALT, "salt")).molecular_weight
    free = describe(compound(ASPIRIN, "free")).molecular_weight
    assert salt > free  # as supplied, the sodium counts
    standardised = describe(
        replace(
            compound(ASPIRIN_SALT, "salt"),
            molecule=standardise(parse(ASPIRIN_SALT)).molecule,
            canonical_smiles=standardise(parse(ASPIRIN_SALT)).smiles,
        )
    )
    assert standardised.molecular_weight == pytest.approx(free, abs=0.01)


def test_the_engine_reconciles_a_salt_and_a_tautomer(tmp_path: Path) -> None:
    """A set written three ways for two compounds collapses to two once standardised."""
    inputs = _compound_inputs(
        tmp_path,
        [("aspirin", ASPIRIN), ("aspirin-sodium", ASPIRIN_SALT), ("ketone", KETONE),
         ("enol", ENOL)],
    )  # fmt: skip
    result = CompoundResult.model_validate(
        CompoundEngine().run(CompoundConfig(), inputs).result.model_dump()
    )
    assert result.standardisation.applied
    assert result.standardisation.desalted == 1
    assert result.standardisation.retautomerised == 1
    assert sorted(result.standardisation.merged_groups) == [
        "aspirin; aspirin-sodium",
        "ketone; enol",
    ]
    assert len({item.canonical_smiles for item in result.descriptors}) == 2
    assert any("same structure once salts" in warning for warning in result.warnings)


def test_standardisation_can_be_turned_off(tmp_path: Path) -> None:
    inputs = _compound_inputs(tmp_path, [("aspirin", ASPIRIN), ("aspirin-sodium", ASPIRIN_SALT)])
    result = CompoundResult.model_validate(
        CompoundEngine().run(CompoundConfig(standardise=False), inputs).result.model_dump()
    )
    assert not result.standardisation.applied
    assert len({item.canonical_smiles for item in result.descriptors}) == 2
    provenance = {
        "run_id": "11111111-1111-4111-8111-111111111111",
        "dataset": {"version": 1, "files": [{"name": TABLE_NAME, "sha256": "a" * 64}]},
        "code": {"version": "0.1.0", "git_commit": None, "uncommitted_changes": False},
        "environment": {"python": "3.12.3", "platform": "linux", "packages": {"rdkit": "2026.9.3"}},
        "config": {"standardise": False},
    }
    report = CompoundEngine().render_report(result.model_dump(), inputs.manifest, provenance)
    assert "no standardisation was applied" in report
    assert "exactly as supplied" in report


def profile(tmp_path: Path, data: SyntheticCompounds, **changes: object) -> CompoundResult:
    inputs = EngineInputs(manifest=data.manifest, files=written(tmp_path, data))
    result = CompoundEngine().run(CompoundConfig.model_validate(changes), inputs).result
    return CompoundResult.model_validate(result.model_dump())


def test_the_closest_pairs_say_how_many_pairs_there_were(tmp_path: Path) -> None:
    """`report_neighbours` caps the list in the result, and nothing used to say it had."""
    data = generate_compounds(SyntheticCompoundConfig(series=4, members=8))
    result = profile(tmp_path, data, similarity_threshold=0.3, report_neighbours=5)
    assert len(result.neighbours) == 5 < result.neighbour_count
    report = CompoundEngine().render_report(
        result.model_dump(),
        EngineInputs(manifest=data.manifest, files=written(tmp_path, data)).manifest,
        {
            "run_id": "11111111-1111-4111-8111-111111111111",
            "dataset": {"version": 1, "files": [{"name": TABLE_NAME, "sha256": "a" * 64}]},
            "code": {"version": "0.1.0", "git_commit": None, "uncommitted_changes": False},
            "environment": {"python": "3.12.3", "platform": "linux", "packages": {}},
            "config": {},
        },
    )
    assert f"{result.neighbour_count} pairs of compounds are at or above" in report
    assert "5 closest of them in the run's results" in report


def test_every_butina_cluster_member_is_a_neighbour_of_its_centre(tmp_path: Path) -> None:
    """Butina's promise: a cluster is a centre and its own neighbours, not a chain."""
    data = generate_compounds(SyntheticCompoundConfig(series=4, members=8))
    result = profile(tmp_path, data, similarity_threshold=0.5)
    assert result.clustering == "butina"
    linked = {
        frozenset((pair.first, pair.second)) for pair in result.neighbours if pair.tanimoto >= 0.5
    }
    for line in result.clusters:
        members = line.split("; ")
        centre, rest = members[0], members[1:]
        for member in rest:
            assert frozenset((centre, member)) in linked, (centre, member)


def test_single_linkage_merges_what_butina_keeps_apart(tmp_path: Path) -> None:
    """At a loose threshold, 48 compounds fall into 4 single-linkage clusters of up to 24."""
    data = generate_compounds(SyntheticCompoundConfig(series=6, members=8))
    grouped = profile(tmp_path, data, similarity_threshold=0.3)
    chained = profile(tmp_path, data, similarity_threshold=0.3, clustering="single_linkage")
    assert chained.clustering == "single_linkage"
    largest_chained = max(len(line.split("; ")) for line in chained.clusters)
    largest_grouped = max(len(line.split("; ")) for line in grouped.clusters)
    assert largest_chained > largest_grouped
    assert len(grouped.clusters) > len(chained.clusters)
    # Both account for every compound exactly once.
    for result in (grouped, chained):
        members = [name for line in result.clusters for name in line.split("; ")]
        assert sorted(members) == sorted(item.compound_id for item in result.descriptors)


def test_a_tree_says_how_far_apart_the_clusters_are(tmp_path: Path) -> None:
    """The same compounds, grouped two ways: the tree adds the height each cluster closed at."""
    data = generate_compounds(SyntheticCompoundConfig(series=3, members=6))
    grouped = profile(tmp_path / "butina", data, clustering="butina", similarity_threshold=0.5)
    tree = profile(tmp_path / "tree", data, clustering="average_linkage", similarity_threshold=0.5)

    assert tree.clustering == "average_linkage"
    assert [len(item.split("; ")) for item in tree.clusters] == [
        len(item.split("; ")) for item in grouped.clusters
    ], "the planted series are found either way at this threshold"
    assert grouped.merges == []
    assert grouped.tree == ""

    assert len(tree.merges) == tree.compound_count - 1, "every join but the leaves themselves"
    distances = [merge.distance for merge in tree.merges]
    assert distances == sorted(distances), "the closest pair joins first"
    assert len(tree.cluster_heights) == len(tree.clusters)
    for group, height in zip(tree.clusters, tree.cluster_heights, strict=True):
        if len(group.split("; ")) == 1:
            assert height == 0.0
        else:
            assert 0.0 < height <= 0.5, "a cluster closes at or below the cut"
    assert tree.tree.endswith(";")
    assert tree.tree.count("(") == len(tree.merges)


def test_the_tree_is_skipped_on_a_set_too_large_for_every_pair(tmp_path: Path) -> None:
    data = generate_compounds(SyntheticCompoundConfig(series=2, members=3))
    result = profile(tmp_path, data, clustering="average_linkage", max_hierarchy_compounds=2)
    assert result.clustering == "butina", "it falls back rather than building what it cannot"
    assert result.merges == []
    assert result.clusters


def test_the_map_places_a_series_together(tmp_path: Path) -> None:
    """Compounds built on one core sit closer to each other than to another core's."""
    data = generate_compounds(SyntheticCompoundConfig(series=4, members=6, seed=5))
    result = CompoundEngine().run(
        CompoundConfig(),
        EngineInputs(manifest=data.manifest, files=written(tmp_path, data)),
    )
    placed = CompoundResult.model_validate(result.result.model_dump()).similarity_map
    assert placed is not None
    assert len(placed.names) == 24
    assert placed.label_name == "Cluster"
    points = dict(zip(placed.names, placed.coordinates, strict=True))
    series = {name: data.series[name] for name in placed.names}
    for core in sorted(set(series.values())):
        members = [name for name in points if series[name] == core]
        strangers = [name for name in points if series[name] != core]
        within = _mean(points, members, members)
        between = _mean(points, members, strangers)
        assert within < between, f"series {core} is no tighter than the rest of the set"
    # Not every compound's nearest point is from its own series: a substituent can matter more
    # to a fingerprint than the core does, which is why the test compares the groups, not points.


def _apart(first: list[float], second: list[float]) -> float:
    return float(sum((a - b) ** 2 for a, b in zip(first, second, strict=True)) ** 0.5)


def _mean(points: dict[str, list[float]], rows: list[str], columns: list[str]) -> float:
    pairs = [
        _apart(points[row], points[column]) for row in rows for column in columns if row != column
    ]
    return sum(pairs) / len(pairs)


def test_a_set_read_from_an_sdf_profiles_the_same_as_the_table_it_came_from(
    tmp_path: Path,
) -> None:
    """The file format is a way in, not a different dataset: both paths must agree."""
    import pandas as pd

    from nexus.chem import write_sdf

    data = generate_compounds(SyntheticCompoundConfig(series=4, members=5))
    files = written(tmp_path, data)
    from_table = CompoundEngine().run(
        CompoundConfig(), EngineInputs(manifest=data.manifest, files=files)
    )

    table = pd.read_csv(files[TABLE_NAME])
    records = []
    for row in table.itertuples():
        molecule = parse(str(row.smiles))
        assert molecule is not None
        records.append((str(row.compound_id), molecule, {"activity": str(row.activity)}))
    (tmp_path / "set.sdf").write_text(write_sdf(records), encoding="utf-8")
    document = data.manifest.model_dump(mode="json")
    document["files"][0]["name"] = "set.sdf"
    from_sdf = CompoundEngine().run(
        CompoundConfig(),
        EngineInputs(
            manifest=DatasetManifest.model_validate(document),
            files={"set.sdf": tmp_path / "set.sdf"},
        ),
    )

    first = CompoundResult.model_validate(from_table.result.model_dump())
    second = CompoundResult.model_validate(from_sdf.result.model_dump())
    assert first.compound_count == second.compound_count == 20
    assert [item.compound_id for item in first.descriptors] == [
        item.compound_id for item in second.descriptors
    ]
    assert [item.canonical_smiles for item in first.descriptors] == [
        item.canonical_smiles for item in second.descriptors
    ]
    assert [item.molecular_weight for item in first.descriptors] == [
        item.molecular_weight for item in second.descriptors
    ]
    assert first.scaffolds == second.scaffolds
    assert len(first.clusters) == len(second.clusters)
    # The activity tag survives as a property, so an activity run could follow this one.
    compounds = load_compounds(
        DatasetManifest.model_validate(document), {"set.sdf": tmp_path / "set.sdf"}
    )
    assert all("activity" in item.properties for item in compounds)


def test_a_fragment_is_drawn_without_the_map_number_it_was_cut_with() -> None:
    """A map number records which attachment point a cut made; it is not part of the structure."""
    mapped = draw("Cl[*:1]")
    plain = draw("Cl[*]")
    assert mapped is not None
    assert plain is not None
    assert mapped == plain
    assert mapped != draw("N[*:1]")
    # No background rectangle, so the drawing sits on whatever holds it.
    assert "<rect" not in mapped
    assert draw("not a structure") is None
