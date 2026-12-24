"""ChEMBL connector against a fake service. The ids and values are made up."""

from typing import Any

import httpx2 as httpx
import pytest
from pydantic import ValidationError

from nexus.connectors.chembl import (
    COLUMNS,
    TABLE_NAME,
    ChemblQuery,
    FetchedActivities,
    fetch,
    licence_text,
)
from nexus.core.errors import ToolUnavailableError
from nexus.datasets.compounds import ID_COLUMN, SMILES_COLUMN
from nexus.datasets.manifest import FileRole, Modality

RELEASE = {"chembl_db_version": "CHEMBL_99", "status": "UP"}
TARGET = {
    "pref_name": "Fictional test kinase",
    "organism": "Homo sapiens",
    "target_type": "SINGLE PROTEIN",
    "target_chembl_id": "CHEMBL999",
}
ACTIVITIES = [
    # One compound measured three times, in two assays, with a narrow spread.
    {
        "molecule_chembl_id": "CHEMBL900001",
        "canonical_smiles": "CCO",
        "pchembl_value": "7.0",
        "assay_chembl_id": "CHEMBL800001",
    },
    {
        "molecule_chembl_id": "CHEMBL900001",
        "canonical_smiles": "CCO",
        "pchembl_value": "7.4",
        "assay_chembl_id": "CHEMBL800001",
    },
    {
        "molecule_chembl_id": "CHEMBL900001",
        "canonical_smiles": "CCO",
        "pchembl_value": "7.2",
        "assay_chembl_id": "CHEMBL800002",
    },
    # A compound whose two measurements disagree by more than an order of magnitude.
    {
        "molecule_chembl_id": "CHEMBL900002",
        "canonical_smiles": "CCN",
        "pchembl_value": "5.0",
        "assay_chembl_id": "CHEMBL800003",
    },
    {
        "molecule_chembl_id": "CHEMBL900002",
        "canonical_smiles": "CCN",
        "pchembl_value": "8.0",
        "assay_chembl_id": "CHEMBL800004",
    },
    # No structure: an antibody or a mixture, which cannot be modelled.
    {
        "molecule_chembl_id": "CHEMBL900003",
        "canonical_smiles": None,
        "pchembl_value": "6.0",
        "assay_chembl_id": "CHEMBL800005",
    },
    # A value that is not a number.
    {
        "molecule_chembl_id": "CHEMBL900004",
        "canonical_smiles": "CCC",
        "pchembl_value": None,
        "assay_chembl_id": "CHEMBL800006",
    },
]


def service(
    seen: list[httpx.Request],
    *,
    activities: list[dict[str, Any]] | None = None,
    total: int | None = None,
    release: dict[str, Any] | None = None,
    target: dict[str, Any] | None = None,
) -> httpx.Client:
    """A fake ChEMBL that answers status, target and activity requests, and pages like it does."""
    records = ACTIVITIES if activities is None else activities

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        path = request.url.path
        if path.endswith("status.json"):
            return httpx.Response(200, json=RELEASE if release is None else release)
        if "/target/" in path:
            return httpx.Response(200, json=TARGET if target is None else target)
        limit = int(request.url.params.get("limit", "1000"))
        offset = int(request.url.params.get("offset", "0"))
        page = records[offset : offset + limit]
        count = len(records) if total is None else total
        return httpx.Response(
            200, json={"activities": page, "page_meta": {"total_count": count, "limit": limit}}
        )

    return httpx.Client(transport=httpx.MockTransport(handle))


def run(seen: list[httpx.Request] | None = None, **arguments: Any) -> FetchedActivities:
    seen = [] if seen is None else seen
    with service(seen, **arguments) as client:
        return fetch(ChemblQuery(target_chembl_id="CHEMBL999"), client)


def test_measurements_are_combined_into_one_row_per_compound() -> None:
    result = run()
    table = result.table
    assert list(table.columns) == list(COLUMNS)
    assert list(table[ID_COLUMN]) == ["CHEMBL900001", "CHEMBL900002"]
    first = table.iloc[0]
    # The median of 7.0, 7.4 and 7.2, not the mean, and the assays counted apart.
    assert first["pchembl_value"] == pytest.approx(7.2)
    assert first["measurement_count"] == 3
    assert first["assay_count"] == 2
    assert first["pchembl_spread"] == pytest.approx(0.4)
    assert first[SMILES_COLUMN] == "CCO"
    assert first["standard_type"] == "IC50"
    # Five measurements were usable; the structureless and unreadable ones were counted, not kept.
    assert result.measurements == 5
    assert result.skipped == 2


def test_compounds_whose_measurements_disagree_are_named() -> None:
    result = run()
    assert result.inconsistent == ("CHEMBL900002",)
    assert result.table.iloc[1]["pchembl_spread"] == pytest.approx(3.0)
    assert any("log unit apart" in notice for notice in result.notices)


def test_the_manifest_states_the_licence_the_release_and_what_was_taken() -> None:
    result = run()
    manifest = result.manifest
    assert result.release == "CHEMBL_99"
    assert manifest.access.license_or_terms == licence_text("CHEMBL_99")
    assert "CC BY-SA 3.0" in manifest.access.license_or_terms
    # The licence asks that the release be displayed wherever the data is used.
    assert "CHEMBL_99" in manifest.access.license_or_terms
    assert manifest.biology.modality is Modality.COMPOUND
    assert manifest.biology.organism == "Homo sapiens"
    assert manifest.source.repository == "ChEMBL"
    assert manifest.source.accession == "CHEMBL999"
    assert manifest.files[0].role is FileRole.COMPOUND_TABLE
    assert manifest.study.sample_count == 2
    assert "Fictional test kinase" in manifest.description
    assert "10.1093/nar/gky1075" in manifest.description
    assert "2 measurements were left out" in manifest.description


def test_only_comparable_measurements_are_asked_for() -> None:
    seen: list[httpx.Request] = []
    run(seen)
    activity = next(request for request in seen if "activity.json" in str(request.url))
    parameters = activity.url.params
    assert parameters["target_chembl_id"] == "CHEMBL999"
    assert parameters["standard_type"] == "IC50"
    # A bound such as ">1000 nM" is not a value and cannot be averaged with one.
    assert parameters["standard_relation"] == "="
    assert parameters["standard_units"] == "nM"
    assert parameters["pchembl_value__isnull"] == "false"
    assert parameters["data_validity_comment__isnull"] == "true"
    assert parameters["potential_duplicate"] == "0"
    assert parameters["assay_type"] == "B"


def test_every_assay_type_can_be_asked_for() -> None:
    seen: list[httpx.Request] = []
    with service(seen) as client:
        fetch(ChemblQuery(target_chembl_id="CHEMBL999", assay_type=None), client)
    activity = next(request for request in seen if "activity.json" in str(request.url))
    assert "assay_type" not in activity.url.params


def test_pages_are_followed_until_the_limit() -> None:
    many = [
        {
            "molecule_chembl_id": f"CHEMBL90{index:04d}",
            "canonical_smiles": "C" * (index % 5 + 1),
            "pchembl_value": "6.0",
            "assay_chembl_id": "CHEMBL800001",
        }
        for index in range(2_500)
    ]
    seen: list[httpx.Request] = []
    with service(seen, activities=many) as client:
        result = fetch(ChemblQuery(target_chembl_id="CHEMBL999", max_records=2_200), client)
    pages = [request for request in seen if "activity.json" in str(request.url)]
    # 1,000, 1,000 and 200: the last page asks only for what is left of the limit.
    assert [int(page.url.params["limit"]) for page in pages] == [1000, 1000, 200]
    assert [int(page.url.params["offset"]) for page in pages] == [0, 1000, 2000]
    assert result.measurements == 2_200
    assert result.total_found == 2_500
    assert any("raise max_records" in notice for notice in result.notices)


def test_a_target_with_no_usable_measurement_is_refused() -> None:
    with pytest.raises(ToolUnavailableError, match="no usable IC50 measurement"):
        run(activities=[])


def test_a_target_the_repository_does_not_know_is_refused() -> None:
    with pytest.raises(ToolUnavailableError, match="no target CHEMBL999"):
        run(target={})


def test_data_is_not_written_when_the_release_is_unknown() -> None:
    # Without a release there is no attribution that satisfies the licence.
    with pytest.raises(ToolUnavailableError, match="which release"):
        run(release={"status": "UP"})


def test_a_service_failure_is_reported_as_the_tool_being_unavailable() -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("status.json"):
            return httpx.Response(200, json=RELEASE)
        if "/target/" in request.url.path:
            return httpx.Response(200, json=TARGET)
        return httpx.Response(404)

    with (
        httpx.Client(transport=httpx.MockTransport(handle)) as client,
        pytest.raises(ToolUnavailableError, match="HTTP 404"),
    ):
        fetch(ChemblQuery(target_chembl_id="CHEMBL999"), client)


def test_a_response_that_is_not_json_is_reported() -> None:
    with (
        httpx.Client(
            transport=httpx.MockTransport(lambda _: httpx.Response(200, text="<html/>"))
        ) as client,
        pytest.raises(ToolUnavailableError, match="not JSON"),
    ):
        fetch(ChemblQuery(target_chembl_id="CHEMBL999"), client)


@pytest.mark.parametrize(
    "arguments",
    [
        {"target_chembl_id": "EGFR"},
        {"target_chembl_id": "CHEMBL999", "standard_type": "activity"},
        {"target_chembl_id": "CHEMBL999", "assay_type": "Z"},
        {"target_chembl_id": "CHEMBL999", "max_records": 0},
    ],
)
def test_a_query_that_cannot_be_served_is_refused_before_any_request(
    arguments: dict[str, Any],
) -> None:
    with pytest.raises(ValidationError):
        ChemblQuery(**arguments)


def test_the_written_table_and_manifest_can_be_read_back(tmp_path: object) -> None:
    import pandas as pd

    result = run()
    directory = tmp_path / "chembl"  # type: ignore[operator]
    result.write(directory)
    written = pd.read_csv(directory / TABLE_NAME)
    assert list(written[ID_COLUMN]) == ["CHEMBL900001", "CHEMBL900002"]
    assert (directory / "manifest.json").read_text(encoding="utf-8").startswith("{")
