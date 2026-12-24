"""The archive a run is packed into: what it holds, and what it promises about its bytes."""

import json
import zipfile
from io import BytesIO
from uuid import UUID

from nexus.experiments.bundle import BundleTable, build_bundle
from nexus.figures.export import to_svg
from nexus.figures.specs import journal_shares

RUN = UUID("11111111-1111-4111-8111-111111111111")
_DRAWN = journal_shares(
    {
        "journals": [
            {"name": "Gut", "record_count": 12},
            {"name": "PLOS ONE", "record_count": 8},
        ]
    }
)
assert _DRAWN is not None
FIGURE = _DRAWN


def packed(**changes: object) -> zipfile.ZipFile:
    settings: dict[str, object] = {
        "run_id": RUN,
        "kind": "literature_profile",
        "result": {"record_count": 20},
        "provenance": {"code": {"version": "0.1.0"}},
        "figures": [FIGURE],
        "pictures": False,
    }
    return zipfile.ZipFile(BytesIO(build_bundle(**(settings | changes))))  # type: ignore[arg-type]


def test_the_archive_holds_the_run_and_says_what_is_in_it() -> None:
    """Results, the report, the figure's specification and the rows behind it."""
    archive = packed(report=b"# Report\n", tables=[BundleTable("features", b"a,b\n1,2\n")])
    names = set(archive.namelist())
    assert names == {
        "README.md",
        "report.md",
        "results.json",
        "figures/journal_shares.vl.json",
        "figures/journal_shares.csv",
        "tables/features.csv",
    }
    body = json.loads(archive.read("results.json"))
    assert body["run_id"] == str(RUN)
    assert body["result"] == {"record_count": 20}
    assert body["provenance"]["code"]["version"] == "0.1.0"
    # The figure carries its own data, so it draws with nothing else present.
    spec = json.loads(archive.read("figures/journal_shares.vl.json"))
    assert spec["data"]["values"][0]["Name"] == "Gut"
    assert b"Gut" in archive.read("figures/journal_shares.csv")
    readme = archive.read("README.md").decode()
    assert "tables/<name>.csv" in readme
    assert "Nothing here is a clinical result" in readme
    assert str(RUN) in readme


def test_a_run_without_a_report_says_so_rather_than_packing_an_empty_one() -> None:
    archive = packed()
    assert "report.md" not in archive.namelist()
    assert "report.md" not in archive.read("README.md").decode()


def test_the_archive_packs_the_same_bytes_every_time() -> None:
    """Two people comparing their copies should be comparing the contents, not the clock."""
    first = build_bundle(
        run_id=RUN,
        kind="literature_profile",
        result={"record_count": 20},
        provenance={},
        figures=[FIGURE],
        pictures=False,
    )
    second = build_bundle(
        run_id=RUN,
        kind="literature_profile",
        result={"record_count": 20},
        provenance={},
        figures=[FIGURE],
        pictures=False,
    )
    assert first == second
    with zipfile.ZipFile(BytesIO(first)) as archive:
        assert {info.date_time for info in archive.infolist()} == {(1980, 1, 1, 0, 0, 0)}


def test_the_drawn_pictures_pack_the_same_bytes_too() -> None:
    """Vega numbers its clip paths per renderer, so a drawing is renumbered on the way out."""
    first = packed(pictures=True).read("figures/journal_shares.svg")
    # Drawing another figure in between moves the renderer's own counter on.
    to_svg(FIGURE.spec)
    to_svg(FIGURE.spec)
    second = packed(pictures=True).read("figures/journal_shares.svg")
    assert first == second
    assert b"being-renumbered" not in first


def test_the_pictures_are_drawn_when_they_are_asked_for() -> None:
    """The optional renderer is installed here, so the archive carries the figures drawn."""
    archive = packed(pictures=True)
    assert "figures/journal_shares.svg" in archive.namelist()
    assert archive.read("figures/journal_shares.png")[:4] == b"\x89PNG"
    assert "and `.png` — the figures drawn" in archive.read("README.md").decode()
