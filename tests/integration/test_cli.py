import json
import shutil
import signal
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pydantic import SecretStr
from sqlalchemy.orm import Session

from apps import cli
from nexus.connectors.pubmed import PubMedQuery, fetch
from nexus.core.config import Settings
from nexus.core.errors import ToolUnavailableError
from nexus.datasets.manifest import DatasetManifest
from tests.unit.test_pubmed import service as pubmed_service
from tests.unit.test_references import BIB

pytestmark = pytest.mark.integration


@pytest.fixture(autouse=True)
def _configured(
    settings: Settings, session: Session, monkeypatch: pytest.MonkeyPatch
) -> Iterator[None]:
    """Point the command at the test database, and restore signal handlers afterwards."""
    handlers = {name: signal.getsignal(name) for name in (signal.SIGINT, signal.SIGTERM)}
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    yield
    for name, handler in handlers.items():
        signal.signal(name, handler)


def run(monkeypatch: pytest.MonkeyPatch, *arguments: str) -> None:
    monkeypatch.setattr("sys.argv", ["nexus", *arguments])
    cli.main()


def test_demo_produces_every_report(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run(monkeypatch, "demo", "--output", str(tmp_path / "out"))
    output = tmp_path / "out"
    names = sorted(path.name.rsplit("-", 5)[0] for path in output.glob("*.md"))
    expected = [
        "activity",
        "compounds",
        "imaging",
        "discovery",
        "external-validation",
        "microbiome",
        "proteins",
        "structures",
        "survival",
    ]
    if shutil.which("blastp") is not None:
        expected.append("database-search")
    assert names == sorted(expected)
    # Every figure is drawn beside its report, so the demo can be looked at and not only read.
    drawn = sorted(path.name for path in (output / "figures").glob("*.svg"))
    assert len(drawn) > 15
    assert "discovery-volcano.svg" in drawn
    assert (output / "figures" / "discovery-volcano.svg").read_bytes().startswith(b"<svg")
    reports = [path.read_text() for path in output.glob("*.md")]
    assert all("## Figures" in text for text in reports if "discovery" in text)
    assert "say nothing about real biology" in capsys.readouterr().out


def test_synth_writes_a_valid_manifest(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    run(monkeypatch, "synth", str(tmp_path), "--subjects", "10", "--features", "20")
    manifest = DatasetManifest.model_validate_json((tmp_path / "manifest.json").read_text())
    assert manifest.study.sample_count == 10


def test_synth_proteins_writes_a_valid_manifest(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    run(monkeypatch, "synth-proteins", str(tmp_path), "--families", "2", "--members", "3")
    manifest = DatasetManifest.model_validate_json((tmp_path / "manifest.json").read_text())
    assert manifest.study.sample_count == 6


def test_fetch_pubmed_reports_a_service_it_cannot_reach(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """With no network, the command must say so rather than write an empty corpus."""
    monkeypatch.setattr(
        cli, "fetch", lambda query: (_ for _ in ()).throw(ToolUnavailableError("PubMed is blocked"))
    )
    with pytest.raises(SystemExit, match="PubMed is blocked"):
        run(monkeypatch, "fetch-pubmed", "example query", str(tmp_path))
    assert not list(tmp_path.iterdir())


def test_fetch_pubmed_writes_what_the_service_returned(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pubmed_service([]) as http:
        fetched = fetch(PubMedQuery(term="example query"), http)
    monkeypatch.setattr(cli, "fetch", lambda query: fetched)
    run(monkeypatch, "fetch-pubmed", "example query", str(tmp_path / "out"))
    assert "Wrote 2 of 137 matching records" in capsys.readouterr().out
    manifest = DatasetManifest.model_validate_json((tmp_path / "out" / "manifest.json").read_text())
    assert manifest.biology.modality == "literature"


def test_import_references_writes_a_dataset_and_says_what_it_left_out(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    library = tmp_path / "library.bib"
    library.write_text(BIB, encoding="utf-8")
    run(monkeypatch, "import-references", str(library), str(tmp_path / "out"))
    printed = capsys.readouterr().out
    assert "Wrote 2 records" in printed
    assert "Left out 1 entries" in printed
    assert "cannot be looked up" in printed
    manifest = DatasetManifest.model_validate_json((tmp_path / "out" / "manifest.json").read_text())
    assert manifest.biology.modality == "literature"
    assert manifest.study.sample_count == 2


def test_worker_exits_when_the_queue_is_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    run(monkeypatch, "worker", "--until-idle")


def test_doctor_prints_json(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    run(monkeypatch, "doctor")
    assert json.loads(capsys.readouterr().out)["cpu_count"] >= 1


def test_problems_are_explained_without_a_traceback(
    settings: Settings, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    with pytest.raises(SystemExit, match="subjects"):
        run(monkeypatch, "synth", str(tmp_path), "--subjects", "1")
    url = SecretStr("postgresql+psycopg://nexus:x@127.0.0.1:1/nexus")
    offline = settings.model_copy(update={"database_url": url})
    monkeypatch.setattr(cli, "get_settings", lambda: offline)
    with pytest.raises(SystemExit, match="Is PostgreSQL running"):
        run(monkeypatch, "worker", "--until-idle")


def test_synth_structures_writes_a_valid_manifest(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    run(monkeypatch, "synth-structures", str(tmp_path), "--families", "2", "--members", "2")
    manifest = DatasetManifest.model_validate_json((tmp_path / "manifest.json").read_text())
    assert len(manifest.files) == 4
    truth = json.loads((tmp_path / "known_truth.json").read_text())
    assert len(truth) == 4
    assert set(truth.values()) == {0, 1}


def test_synth_images_writes_a_valid_manifest(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    run(
        monkeypatch,
        "synth-images",
        str(tmp_path),
        "--images",
        "4",
        "--size",
        "96",
        "--objects",
        "4",
    )
    manifest = DatasetManifest.model_validate_json((tmp_path / "manifest.json").read_text())
    assert manifest.biology.modality == "imaging"
    assert manifest.study.sample_count == 4
    assert len(manifest.files) == 5
    truth = json.loads((tmp_path / "known_truth.json").read_text())
    assert len(truth) == 4


def test_synth_compounds_writes_a_valid_manifest(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    run(monkeypatch, "synth-compounds", str(tmp_path), "--series", "2", "--members", "4")
    manifest = DatasetManifest.model_validate_json((tmp_path / "manifest.json").read_text())
    assert manifest.biology.modality == "compound"
    assert manifest.study.sample_count == 8
    truth = json.loads((tmp_path / "known_truth.json").read_text())
    assert set(truth.values()) == {0, 1}


def test_synth_microbiome_writes_a_valid_manifest(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    run(monkeypatch, "synth-microbiome", str(tmp_path), "--samples", "20", "--taxa", "30")
    manifest = DatasetManifest.model_validate_json((tmp_path / "manifest.json").read_text())
    assert manifest.biology.modality == "microbiome"
    assert manifest.study.sample_count == 20


def test_key_commands_create_list_and_revoke(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    run(monkeypatch, "key", "create", "cli-key", "--role", "writer")
    created = capsys.readouterr().out
    assert "nxs_" in created
    assert "cannot be shown again" in created
    key_id = created.splitlines()[0].rsplit(" ", 1)[1]

    run(monkeypatch, "key", "list")
    listed = capsys.readouterr().out
    assert "cli-key" in listed
    assert "active" in listed
    assert "nxs_" not in listed

    run(monkeypatch, "key", "revoke", key_id)
    assert "revoked cli-key" in capsys.readouterr().out
    run(monkeypatch, "key", "list")
    assert "revoked" in capsys.readouterr().out


def test_measure_bleed_prints_a_matrix_for_a_run_to_use(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The command reads a directory of single-stain controls and prints the matrix."""
    from tests.scientific.test_imaging import _controls

    planted = np.array([[1.00, 0.08, 0.00], [0.30, 1.00, 0.05], [0.00, 0.12, 1.00]])
    directory = tmp_path / "controls"
    manifest, _, _ = _controls(directory, planted)
    (directory / "manifest.json").write_text(manifest.model_dump_json(indent=1), encoding="utf-8")

    run(monkeypatch, "measure-bleed", str(directory), "--stain-column", "stained_channel")

    printed = capsys.readouterr().out
    assert "Share of each channel's signal" in printed
    matrix = json.loads(printed.rsplit("\n", 2)[-2])
    assert np.allclose(np.asarray(matrix), planted, atol=0.01)


def test_measure_large_image_reads_a_plate_in_tiles(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The command measures one large image without holding it, and writes its objects."""
    import tifffile

    from tests.scientific.test_tiled_imaging import _planted

    image, planted = _planted(700, 700, 40, 12, 9)
    path = tmp_path / "plate.tif"
    tifffile.imwrite(
        path, (image * 65535).astype(np.uint16), photometric="minisblack", compression=None
    )
    objects = tmp_path / "objects.csv"

    run(
        monkeypatch,
        "measure-large-image",
        str(path),
        "--tile",
        "256",
        "--margin",
        "48",
        "--output",
        str(objects),
    )

    printed = capsys.readouterr().out
    assert "700 x 700 pixels, memory-mapped, measured in 9 tiles" in printed
    assert f"{planted} objects found" in printed
    written = pd.read_csv(objects)
    assert len(written) == planted
    assert {"area", "centroid_row", "centroid_column", "solidity"} <= set(written.columns)


def test_measure_bleed_says_which_image_names_a_channel_it_cannot_read(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A stain column holding a word, not a channel number, is named rather than skipped."""
    from tests.scientific.test_imaging import _controls

    planted = np.array([[1.00, 0.08, 0.00], [0.30, 1.00, 0.05], [0.00, 0.12, 1.00]])
    directory = tmp_path / "controls"
    manifest, _, _ = _controls(directory, planted)
    (directory / "manifest.json").write_text(manifest.model_dump_json(indent=1), encoding="utf-8")
    table = next(directory.glob("*.csv"))
    rows = pd.read_csv(table)
    rows["stained_channel"] = rows["stained_channel"].astype(object)
    rows.loc[0, "stained_channel"] = "green"
    rows.to_csv(table, index=False)

    with pytest.raises(SystemExit, match="not a channel number"):
        run(monkeypatch, "measure-bleed", str(directory), "--stain-column", "stained_channel")


def test_measure_large_image_falls_back_to_the_file_s_own_tiles_when_compressed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A compressed file cannot be memory-mapped, so it is decoded tile by tile instead."""
    import tifffile

    from tests.scientific.test_tiled_imaging import _planted

    image, planted = _planted(700, 700, 40, 12, 9)
    path = tmp_path / "plate.tif"
    tifffile.imwrite(
        path,
        (image * 65535).astype(np.uint16),
        photometric="minisblack",
        tile=(256, 256),
        compression="zlib",
    )

    run(monkeypatch, "measure-large-image", str(path), "--tile", "256", "--margin", "48")

    printed = capsys.readouterr().out
    assert "read through the file's own tiles" in printed
    assert f"{planted} objects found" in printed


def test_measure_large_image_says_which_objects_the_margin_was_too_narrow_for(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Objects wider than the margin are read again in a grown window, and counted either way."""
    import tifffile

    from tests.scientific.test_tiled_imaging import _planted

    image, _ = _planted(600, 600, 12, 40, 4)
    path = tmp_path / "plate.tif"
    tifffile.imwrite(
        path, (image * 65535).astype(np.uint16), photometric="minisblack", compression=None
    )

    run(monkeypatch, "measure-large-image", str(path), "--tile", "200", "--margin", "4")

    printed = capsys.readouterr().out
    assert "were read again in a window grown around each of them" in printed


def test_index_entities_runs_against_the_database_and_says_what_it_found(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Nothing has finished here, so the count is zero; what is pinned is that it connects."""
    run(monkeypatch, "index-entities")
    assert "Indexed 0 named things from 0 finished runs" in capsys.readouterr().out
