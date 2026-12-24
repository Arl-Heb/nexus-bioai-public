"""The MGnify connector, against a fake service whose study, samples and reads are made up."""

from pathlib import Path
from typing import Any

import httpx2 as httpx
import pandas as pd
import pytest
from pydantic import ValidationError

from nexus.connectors.mgnify import METADATA_NAME, TABLE_NAME, MgnifyQuery, fetch, genus_table
from nexus.core.errors import ToolUnavailableError
from nexus.datasets.expression import load_expression

STUDY = "MGYS00009999"
BACTERIA = "sk__Bacteria;k__;p__P;c__C;o__O"
TABLE = f"""#SampleID\tRUN1\tRUN2
sk__Eukaryota;k__Metazoa\t7\t0
Unassigned\t1\t2
{BACTERIA};f__Fa\t5\t6
{BACTERIA};f__Fa;g__Alpha\t10\t20
{BACTERIA};f__Fa;g__Alpha;s__Alpha_one\t1\t2
{BACTERIA};f__Fa;g__Twin\t3\t4
{BACTERIA};f__Fb;g__Twin\t30\t40
{BACTERIA};f__Fb;g__Never\t0\t0
"""


def _file(version: str, label: str = "Taxonomic assignments SSU") -> dict[str, Any]:
    name = f"X_taxonomy_abundances_SSU_v{version}.tsv"
    return {"id": name, "attributes": {"description": {"label": label}}}


def _sample(number: int, disorder: str) -> dict[str, Any]:
    return {
        "id": f"SRS{number}",
        "attributes": {
            "biosample": f"SAMN{number}",
            "sample-name": f"S{number}",
            "sample-metadata": [
                {"key": "gastrointestinal tract disorder", "value": disorder},
                {"key": "host", "value": "Homo sapiens"},
            ],
        },
    }


def _analysis(number: int) -> dict[str, Any]:
    return {
        "relationships": {
            "run": {"data": {"id": f"RUN{number}"}},
            "sample": {"data": {"id": f"SRS{number}"}},
        }
    }


def _client(**changed: Any) -> httpx.Client:
    """A service that puts one sample on each page, so that paging is exercised."""
    pages: dict[str, list[list[dict[str, Any]]]] = {
        "downloads": [[_file("4.1"), _file("5.0"), _file("9.0", "Something else")]],
        "samples": [[_sample(1, "gastritis")], [_sample(2, "none")]],
        "analyses": [[_analysis(1), _analysis(2)]],
        "publications": [[]],
    }
    pages.update(changed.get("pages", {}))
    table = changed.get("table", TABLE)

    def answer(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith(f"/studies/{STUDY}"):
            attributes = {"study-name": "A fictional study", "centre-name": "Nowhere"}
            return httpx.Response(200, json={"data": {"attributes": attributes}})
        if path.endswith("/pipelines/5.0/file/X_taxonomy_abundances_SSU_v5.0.tsv"):
            return httpx.Response(200, text=table)
        name = path.rpartition("/")[2]
        if name not in pages:
            return httpx.Response(404)
        page = int(request.url.params["page"])
        meta = {"pagination": {"pages": len(pages[name])}}
        return httpx.Response(200, json={"data": pages[name][page - 1], "meta": meta})

    return httpx.Client(transport=httpx.MockTransport(answer))


def test_a_study_becomes_a_dataset_the_registry_can_read(tmp_path: Path) -> None:
    fetched = fetch(MgnifyQuery(study_id=STUDY), _client())
    fetched.write(tmp_path)

    data = load_expression(
        fetched.manifest, {name: tmp_path / name for name in (TABLE_NAME, METADATA_NAME)}
    )

    assert data.values.loc["RUN2", "Alpha"] == 22
    assert data.metadata.loc["RUN1", "gastrointestinal_tract_disorder"] == "gastritis"
    assert data.metadata.loc["RUN2", "sample_name"] == "S2"
    assert "10 of 131 reads" in fetched.manifest.description
    assert "version 5.0" in fetched.manifest.description


def test_reads_are_summed_to_genus_without_losing_or_merging_any() -> None:
    lineages = pd.DataFrame(
        [line.split("\t")[1:] for line in TABLE.splitlines()[1:]],
        index=[line.split("\t")[0] for line in TABLE.splitlines()[1:]],
        columns=["RUN1", "RUN2"],
    ).astype(int)

    table, other = genus_table(lineages)

    # The two genera called Twin sit in different families, so they stay apart.
    assert table["RUN1"].to_dict() == {
        "Alpha": 11,
        "Twin (Fa)": 3,
        "Twin (Fb)": 30,
        "unclassified Fa": 5,
    }
    assert other.to_dict() == {"RUN1": 8, "RUN2": 2}
    assert (table.sum() + other).equals(lineages.sum())


def test_a_run_without_a_described_sample_is_refused() -> None:
    client = _client(pages={"analyses": [[_analysis(1)]]})
    with pytest.raises(ToolUnavailableError, match="belong to no sample"):
        fetch(MgnifyQuery(study_id=STUDY), client)


@pytest.mark.parametrize(
    ("changed", "message"),
    [
        ({"pages": {"downloads": [[_file("5.0", "Other")]]}}, "no small-subunit taxon table"),
        ({"table": "<html>Not found</html>"}, "holds no taxa"),
        ({"table": "#SampleID\tRUN1\nsk__Bacteria\tmany\n"}, "not a table of read counts"),
    ],
)
def test_an_unusable_answer_is_refused(changed: dict[str, Any], message: str) -> None:
    with pytest.raises(ToolUnavailableError, match=message):
        fetch(MgnifyQuery(study_id=STUDY), _client(**changed))


def test_a_service_that_fails_is_named() -> None:
    client = httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(503)))
    with pytest.raises(ToolUnavailableError, match="HTTP 503"):
        fetch(MgnifyQuery(study_id=STUDY), client)


def test_only_a_study_accession_is_accepted() -> None:
    with pytest.raises(ValidationError):
        MgnifyQuery(study_id="MGYS1/../../x")
