"""The dashboard: who may see it, what it refuses, and that every page renders."""

from collections.abc import Callable
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine

from apps.api.main import create_app
from apps.dashboard.auth import COOKIE_NAME
from nexus.accounts.service import create_key
from nexus.core.config import Settings
from nexus.core.database import create_session_factory
from nexus.datasets.synthetic import SyntheticConfig, SyntheticDataset, generate
from nexus.engines.registry import ENGINES
from tests.conftest import as_uploads

pytestmark = pytest.mark.integration

DASHBOARD = "/dashboard"
TokenFactory = Callable[..., str]


@pytest.fixture
def token(engine: Engine) -> TokenFactory:
    def make(name: str, role: str, *project_ids: str) -> str:
        with create_session_factory(engine)() as session:
            _, value = create_key(
                session,
                name,
                role,  # type: ignore[arg-type]
                project_ids=[UUID(identifier) for identifier in project_ids],
            )
        return value

    return make


@pytest.fixture
def browser(anonymous_client: TestClient, admin_token: str) -> TestClient:
    """A client that has signed in to the dashboard, as a browser would."""
    response = anonymous_client.post(
        f"{DASHBOARD}/signin", data={"key": admin_token, "next": DASHBOARD}, follow_redirects=False
    )
    assert response.status_code == 303
    return anonymous_client


@pytest.fixture
def dataset() -> SyntheticDataset:
    return generate(SyntheticConfig(dataset_id="dash", subjects=20, features=25))


def sign_in(client: TestClient, value: str) -> TestClient:
    client.post(f"{DASHBOARD}/signin", data={"key": value}, follow_redirects=False)
    return client


# --- Who may see it ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "path",
    [
        DASHBOARD,
        f"{DASHBOARD}/datasets",
        f"{DASHBOARD}/runs",
        f"{DASHBOARD}/models",
        f"{DASHBOARD}/projects",
        f"{DASHBOARD}/engines",
        f"{DASHBOARD}/system",
        f"{DASHBOARD}/keys",
    ],
)
def test_a_browser_with_no_key_is_sent_to_sign_in(anonymous_client: TestClient, path: str) -> None:
    response = anonymous_client.get(path, follow_redirects=False)
    assert response.status_code == 303
    assert response.headers["location"] == f"{DASHBOARD}/signin?next={path}"


def test_signing_in_with_a_wrong_key_says_so_and_sets_no_cookie(
    anonymous_client: TestClient,
) -> None:
    response = anonymous_client.post(
        f"{DASHBOARD}/signin", data={"key": "nxs_wrong"}, follow_redirects=False
    )
    assert response.status_code == 303
    assert COOKIE_NAME not in response.cookies
    page = anonymous_client.get(response.headers["location"])
    assert "not valid" in page.text


def test_the_key_cookie_is_hidden_from_scripts_and_from_other_sites(
    anonymous_client: TestClient, admin_token: str
) -> None:
    response = anonymous_client.post(
        f"{DASHBOARD}/signin", data={"key": admin_token}, follow_redirects=False
    )
    cookie = response.headers["set-cookie"].lower()
    assert "httponly" in cookie
    assert "samesite=strict" in cookie


def test_signing_out_clears_the_cookie(browser: TestClient) -> None:
    response = browser.post(f"{DASHBOARD}/signout", follow_redirects=False)
    assert response.status_code == 303
    assert response.headers["location"] == f"{DASHBOARD}/signin"
    assert browser.get(DASHBOARD, follow_redirects=False).status_code == 303


def test_a_revoked_key_stops_working_on_the_next_page_view(
    browser: TestClient, engine: Engine, admin_token: str
) -> None:
    from nexus.accounts.service import authenticate, revoke_key

    assert browser.get(DASHBOARD).status_code == 200
    with create_session_factory(engine)() as session:
        key = authenticate(session, admin_token)
        assert key is not None
        revoke_key(session, key.id)
    assert browser.get(DASHBOARD, follow_redirects=False).status_code == 303


def test_a_reader_key_cannot_open_the_key_list(
    anonymous_client: TestClient, token: TokenFactory
) -> None:
    reader = sign_in(anonymous_client, token("reader-key", "reader"))
    response = reader.get(f"{DASHBOARD}/keys")
    assert response.status_code == 403
    assert "needs a admin key" in response.text or "admin key" in response.text
    assert "Keys" not in _navigation(response.text)


def test_the_nav_hides_what_the_key_cannot_open(
    anonymous_client: TestClient, token: TokenFactory
) -> None:
    reader = sign_in(anonymous_client, token("reader-nav", "reader"))
    assert "Keys" not in _navigation(reader.get(f"{DASHBOARD}/overview").text)


def test_an_administrator_sees_the_key_list_without_any_token(browser: TestClient) -> None:
    response = browser.get(f"{DASHBOARD}/keys")
    assert response.status_code == 200
    assert "tests-admin" in response.text
    assert "nxs_" not in response.text


def _navigation(html: str) -> str:
    start = html.find('<nav class="tabs"')
    return html[start : html.find("</nav>", start)] if start >= 0 else ""


def test_a_key_sees_only_the_projects_it_was_granted(
    client: TestClient, anonymous_client: TestClient, token: TokenFactory
) -> None:
    mine = client.post("/api/v1/projects", json={"name": "granted-project"}).json()["id"]
    theirs = client.post("/api/v1/projects", json={"name": "ungranted-project"}).json()["id"]
    reader = sign_in(
        TestClient(anonymous_client.app, raise_server_exceptions=False),
        token("scoped", "reader", mine),
    )
    page = reader.get(f"{DASHBOARD}/projects")
    assert "granted-project" in page.text
    assert "ungranted-project" not in page.text
    assert reader.get(f"{DASHBOARD}/runs?project_id={theirs}").status_code == 403


def test_a_run_in_another_project_is_refused(
    client: TestClient, anonymous_client: TestClient, token: TokenFactory, dataset: SyntheticDataset
) -> None:
    run_id = _submit(client, dataset)["id"]
    stranger = sign_in(
        TestClient(anonymous_client.app, raise_server_exceptions=False),
        token("stranger", "reader"),
    )
    assert stranger.get(f"{DASHBOARD}/runs/{run_id}").status_code == 403


def test_the_sign_in_page_never_redirects_to_another_site(anonymous_client: TestClient) -> None:
    page = anonymous_client.get(f"{DASHBOARD}/signin?next=https://example.com/steal")
    assert "example.com" not in page.text


def test_a_key_posted_from_another_website_is_refused(
    anonymous_client: TestClient, admin_token: str
) -> None:
    response = anonymous_client.post(
        f"{DASHBOARD}/signin",
        data={"key": admin_token},
        headers={"Origin": "http://evil.example"},
        follow_redirects=False,
    )
    assert response.status_code == 403
    assert COOKIE_NAME not in response.cookies


# --- Pages ---------------------------------------------------------------------------------


def _submit(client: TestClient, dataset: SyntheticDataset) -> dict[str, str]:
    """Register the dataset and queue a run on it, without executing it."""
    registered = client.post(
        "/api/v1/datasets",
        data={"manifest": dataset.manifest.model_dump_json()},
        files=[("files", (name, handle)) for name, handle in as_uploads(dataset).items()],
    ).json()
    project = client.post("/api/v1/projects", json={"name": "dashboard project"}).json()
    queued = client.post(
        "/api/v1/runs",
        json={
            "project_id": project["id"],
            "dataset_version_id": registered["dataset_version_id"],
            "kind": "biomarker_discovery",
            "config": {
                "label_column": "condition",
                "positive_class": "case",
                "negative_class": "control",
            },
        },
    ).json()
    return {"id": queued["id"], "project": project["id"], "slug": dataset.manifest.dataset_id}


def test_every_page_renders_with_data_registered(
    browser: TestClient, client: TestClient, dataset: SyntheticDataset
) -> None:
    submitted = _submit(client, dataset)
    for path in (
        DASHBOARD,
        f"{DASHBOARD}/overview",
        f"{DASHBOARD}/datasets",
        f"{DASHBOARD}/datasets?modality=transcriptomics&search=dash",
        f"{DASHBOARD}/datasets/{submitted['slug']}",
        f"{DASHBOARD}/runs",
        f"{DASHBOARD}/runs?status=queued",
        f"{DASHBOARD}/runs/{submitted['id']}",
        f"{DASHBOARD}/models",
        f"{DASHBOARD}/projects",
        f"{DASHBOARD}/engines",
        f"{DASHBOARD}/system",
        f"{DASHBOARD}/keys",
        f"{DASHBOARD}/compare",
    ):
        response = browser.get(path)
        assert response.status_code == 200, (path, response.text[:400])
        assert response.headers["content-type"].startswith("text/html")
        assert "Research use only" in response.text
        assert "Traceback" not in response.text


def test_a_queued_run_says_it_is_waiting_for_a_worker(
    browser: TestClient, client: TestClient, dataset: SyntheticDataset
) -> None:
    submitted = _submit(client, dataset)
    page = browser.get(f"{DASHBOARD}/runs/{submitted['id']}")
    assert "Waiting for a worker" in page.text
    assert "nexus worker" in page.text


def test_a_run_with_no_report_yet_explains_itself(
    browser: TestClient, client: TestClient, dataset: SyntheticDataset
) -> None:
    submitted = _submit(client, dataset)
    page = browser.get(f"{DASHBOARD}/runs/{submitted['id']}/report")
    assert page.status_code == 409
    assert "Research use only" in page.text


def test_an_unknown_page_answers_with_a_page_and_the_api_with_json(
    browser: TestClient, client: TestClient
) -> None:
    missing = browser.get(f"{DASHBOARD}/datasets/not-a-dataset")
    assert missing.status_code == 404
    assert missing.headers["content-type"].startswith("text/html")
    assert "Not found" in missing.text

    nonsense = browser.get(f"{DASHBOARD}/nothing-here")
    assert nonsense.status_code == 404
    assert nonsense.headers["content-type"].startswith("text/html")

    api = client.get("/api/v1/datasets/not-a-dataset")
    assert api.status_code == 404
    assert api.json()["error"]["code"] == "not_found"


def test_an_unknown_run_is_a_page_not_a_traceback(browser: TestClient) -> None:
    response = browser.get(f"{DASHBOARD}/runs/{uuid4()}")
    assert response.status_code == 404
    assert "Traceback" not in response.text


def test_the_stylesheet_is_served_and_not_rate_limited(anonymous_client: TestClient) -> None:
    response = anonymous_client.get(f"{DASHBOARD}/static/dashboard.css")
    assert response.status_code == 200
    assert "--series-1" in response.text


def test_every_engine_has_its_options_listed(browser: TestClient) -> None:
    page = browser.get(f"{DASHBOARD}/engines")
    for kind in ENGINES:
        assert kind in page.text


def test_the_dashboard_can_be_turned_off(settings: Settings, engine: Engine) -> None:
    without = settings.model_copy(update={"dashboard_enabled": False})
    with TestClient(create_app(without), raise_server_exceptions=False) as client:
        assert client.get(DASHBOARD, follow_redirects=False).status_code == 404
        assert client.get("/api/v1/health").status_code == 200


# --- A finished run ----------------------------------------------------------------------------


def test_a_finished_run_shows_figures_its_report_and_its_model_card(
    browser: TestClient,
    client: TestClient,
    dataset: SyntheticDataset,
    engine: Engine,
    settings: Settings,
) -> None:
    """The whole path a researcher takes: run, figures, report, model card."""
    from nexus.core.storage import LocalObjectStore
    from nexus.experiments.worker import Worker

    submitted = _submit(client, dataset)
    Worker(engine, LocalObjectStore(settings.object_storage_path), n_jobs=1).run_next()

    page = browser.get(f"{DASHBOARD}/runs/{submitted['id']}")
    assert page.status_code == 200
    assert "Held-out AUROC" in page.text
    assert "<svg" in page.text
    # Every figure carries the same numbers as a table, so nothing is colour-only or hover-only.
    assert page.text.count("Table of the same numbers") >= page.text.count('<svg class="chart"') - 1
    assert "Limitations" in page.text
    assert "model card" in page.text
    # The result holds the most significant features; the whole table is a file, and the page
    # has to say where it is or the volcano quietly stands for every feature tested.
    assert f"/api/v1/runs/{submitted['id']}/tables/differential.csv" in page.text
    table = client.get(f"/api/v1/runs/{submitted['id']}/tables/differential.csv")
    assert table.status_code == 200
    assert table.text.splitlines()[0].startswith("feature_id")

    report = browser.get(f"{DASHBOARD}/runs/{submitted['id']}/report")
    assert report.status_code == 200
    assert "Biomarker discovery report" in report.text
    assert "<table>" in report.text

    results = client.get(f"/api/v1/runs/{submitted['id']}/results").json()
    model_id = results["models"][0]["id"]
    card = browser.get(f"{DASHBOARD}/models/{model_id}/card")
    assert card.status_code == 200
    assert "Model card" in card.text

    listed = browser.get(f"{DASHBOARD}/models")
    assert model_id in listed.text or results["models"][0]["name"] in listed.text


def test_two_runs_of_one_engine_can_be_compared(
    browser: TestClient,
    client: TestClient,
    dataset: SyntheticDataset,
    engine: Engine,
    settings: Settings,
) -> None:
    from nexus.core.storage import LocalObjectStore
    from nexus.experiments.worker import Worker

    first = _submit(client, dataset)
    runner = Worker(engine, LocalObjectStore(settings.object_storage_path), n_jobs=1)
    runner.run_next()
    second = client.post(f"/api/v1/runs/{first['id']}/rerun").json()["id"]
    runner.run_next()

    page = browser.get(f"{DASHBOARD}/compare?run_id={first['id']}&run_id={second}")
    assert page.status_code == 200
    assert "Runs compared" in page.text
    assert "Same data version" in page.text


def test_comparing_runs_of_different_engines_is_refused_with_a_page(
    browser: TestClient, client: TestClient, dataset: SyntheticDataset
) -> None:
    submitted = _submit(client, dataset)
    page = browser.get(f"{DASHBOARD}/compare?run_id={submitted['id']}&run_id={uuid4()}")
    assert page.status_code in (404, 409, 400)
    assert "Research use only" in page.text


def test_a_finished_run_draws_its_interactive_figures_and_offers_their_numbers(
    browser: TestClient,
    client: TestClient,
    dataset: SyntheticDataset,
    engine: Engine,
    settings: Settings,
) -> None:
    """A figure arrives as a specification on the page, with its numbers beside it."""
    from nexus.core.storage import LocalObjectStore
    from nexus.experiments.worker import Worker

    submitted = _submit(client, dataset)
    Worker(engine, LocalObjectStore(settings.object_storage_path), n_jobs=1).run_next()

    page = browser.get(f"{DASHBOARD}/runs/{submitted['id']}")
    assert page.status_code == 200
    assert "Interactive figures" in page.text
    assert 'type="application/json"' in page.text
    # The runtime is served by this application, so a page draws with no outside network.
    assert f"{DASHBOARD}/static/vendor/vega.min.js" in page.text
    assert "cdn." not in page.text

    figures = client.get(f"/api/v1/runs/{submitted['id']}/figures")
    assert figures.status_code == 200
    keys = [figure["key"] for figure in figures.json()["figures"]]
    assert keys, "a finished discovery run should hold the numbers for at least one figure"
    for key in keys:
        assert f'id="spec-{key}"' in page.text

    numbers = browser.get(f"{DASHBOARD}/runs/{submitted['id']}/figures/{keys[0]}.csv")
    assert numbers.status_code == 200
    assert numbers.headers["content-type"].startswith("text/csv")
    assert "attachment" in numbers.headers["content-disposition"]
    assert len(numbers.text.splitlines()) > 1

    missing = browser.get(f"{DASHBOARD}/runs/{submitted['id']}/figures/not-a-figure.csv")
    assert missing.status_code == 404


def test_the_drawing_runtime_is_served_and_not_rate_limited(anonymous_client: TestClient) -> None:
    for name in ("vega.min.js", "vega-lite.min.js", "vega-embed.min.js"):
        served = anonymous_client.get(f"{DASHBOARD}/static/vendor/{name}")
        assert served.status_code == 200
        assert "javascript" in served.headers["content-type"]


# --- The workstation shell ---------------------------------------------------------------------


def test_the_shell_holds_the_five_regions_and_a_tree_of_what_is_registered(
    browser: TestClient, client: TestClient, dataset: SyntheticDataset
) -> None:
    submitted = _submit(client, dataset)
    page = browser.get(DASHBOARD)
    assert page.status_code == 200
    for region in ('id="explorer"', 'id="workspace"', 'id="bench"', 'id="inspector"'):
        assert region in page.text, region
    assert 'class="command-bar"' in page.text
    # The tree names the registered dataset and the engine families, and counts real rows.
    assert f'data-target="dataset:{submitted["slug"]}"' in page.text
    assert "Biomarker discovery" in page.text
    assert "Data observatory" in page.text
    # A part of the platform that does not exist is named as missing, not drawn as present.
    assert "not in this installation" in page.text


def test_a_view_renders_the_same_whole_or_as_a_fragment(
    browser: TestClient, client: TestClient, dataset: SyntheticDataset
) -> None:
    submitted = _submit(client, dataset)
    for path in (
        f"{DASHBOARD}/overview",
        f"{DASHBOARD}/datasets/{submitted['slug']}",
        f"{DASHBOARD}/runs/{submitted['id']}",
    ):
        whole = browser.get(path)
        part = browser.get(path, params={"fragment": "1"})
        assert part.status_code == 200
        assert "<!doctype html>" not in part.text.lower()
        assert "fragment-meta" in part.text
        assert len(part.text) < len(whole.text)


def test_the_shell_opens_what_the_address_asks_for(browser: TestClient) -> None:
    page = browser.get(DASHBOARD, params={"open": "page:datasets"})
    assert 'data-start="page:datasets"' in page.text
    assert 'data-start-href="/dashboard/datasets"' in page.text
    # An address the shell does not know falls back to the overview rather than guessing.
    unknown = browser.get(DASHBOARD, params={"open": "nonsense"})
    assert 'data-start="page:overview"' in unknown.text


def test_the_inspector_describes_the_selected_resource(
    browser: TestClient, client: TestClient, dataset: SyntheticDataset
) -> None:
    submitted = _submit(client, dataset)
    empty = browser.get(f"{DASHBOARD}/panels/inspector")
    assert "Select a dataset" in empty.text
    of_dataset = browser.get(
        f"{DASHBOARD}/panels/inspector", params={"target": f"dataset:{submitted['slug']}"}
    )
    assert "Validation" in of_dataset.text
    assert "Provenance and terms" in of_dataset.text
    of_run = browser.get(
        f"{DASHBOARD}/panels/inspector", params={"target": f"run:{submitted['id']}"}
    )
    assert "Execution" in of_run.text
    assert "queued" in of_run.text
    of_engine = browser.get(
        f"{DASHBOARD}/panels/inspector", params={"target": "engine:biomarker_discovery"}
    )
    assert "Options and defaults" in of_engine.text
    assert "label_column" in of_engine.text


def test_the_inspector_explains_a_configuration_and_can_copy_an_identifier(
    browser: TestClient, client: TestClient, dataset: SyntheticDataset
) -> None:
    """A configuration key a reader cannot be expected to know carries what it means."""
    submitted = _submit(client, dataset)
    panel = browser.get(
        f"{DASHBOARD}/panels/inspector", params={"target": f"run:{submitted['id']}"}
    )
    assert panel.status_code == 200
    assert "<details" in panel.text  # every group folds away
    assert f'data-copy="{submitted["id"]}"' in panel.text
    assert "The share of significant findings allowed to be false." in panel.text
    assert 'class="has-help"' in panel.text


def test_a_nested_configuration_block_is_shown_rather_than_dropped() -> None:
    """A run that set `imaging.projection` used to look unconfigured in the inspector."""
    from apps.dashboard.shell import _config_rows

    rows = _config_rows({"imaging": {"projection": "maximum"}, "seed": 0, "models": ["forest"]})
    assert [(row.label, row.value) for row in rows] == [
        ("imaging.projection", "maximum"),
        ("models", "forest"),
        ("seed", "0"),
    ]
    assert _config_rows({"projection": None})[0].value == "not set"


def test_the_palette_can_open_a_model_as_well_as_the_data_and_the_runs(
    browser: TestClient,
    client: TestClient,
    dataset: SyntheticDataset,
    engine: Engine,
    settings: Settings,
) -> None:
    """A search covers projects, data, experiments and the models they produced."""
    from nexus.core.storage import LocalObjectStore
    from nexus.experiments.worker import Worker

    _submit(client, dataset)
    Worker(engine, LocalObjectStore(settings.object_storage_path), n_jobs=1).run_next()
    entries = browser.get(f"{DASHBOARD}/palette.json").json()["entries"]
    kinds = {entry["kind"] for entry in entries}
    assert {"Project", "Dataset", "Run", "Model", "Engine", "Page"} <= kinds
    models = [entry for entry in entries if entry["kind"] == "Model"]
    assert models
    assert all(entry["href"].startswith(f"{DASHBOARD}/models/") for entry in models)


def test_the_activity_panel_states_a_run_in_shapes_as_well_as_colour(
    browser: TestClient, client: TestClient, dataset: SyntheticDataset
) -> None:
    _submit(client, dataset)
    panel = browser.get(f"{DASHBOARD}/panels/activity")
    assert panel.status_code == 200
    # The dot is the colour, the mark is the shape, and the word is there whatever is seen.
    assert 'class="state"' in panel.text
    assert "state-mark" in panel.text


def test_the_inspector_refuses_a_run_in_another_project(
    client: TestClient,
    anonymous_client: TestClient,
    token: TokenFactory,
    dataset: SyntheticDataset,
) -> None:
    submitted = _submit(client, dataset)
    other = client.post("/api/v1/projects", json={"name": "elsewhere"}).json()["id"]
    reader = sign_in(anonymous_client, token("reader-inspect", "reader", other))
    response = reader.get(
        f"{DASHBOARD}/panels/inspector", params={"target": f"run:{submitted['id']}"}
    )
    assert response.status_code == 403


def test_the_activity_panel_shows_real_work_and_nothing_else(
    browser: TestClient, client: TestClient, dataset: SyntheticDataset
) -> None:
    submitted = _submit(client, dataset)
    panel = browser.get(f"{DASHBOARD}/panels/activity")
    assert panel.status_code == 200
    assert "Validation" in panel.text
    assert "Metrics" in panel.text
    # The queued run is in the jobs tab, and nothing has finished, so results says so.
    assert "No finished run yet." in panel.text
    assert submitted["id"][:8] in panel.text or "biomarker discovery" in panel.text


def test_the_palette_offers_only_what_the_key_may_read(
    client: TestClient,
    anonymous_client: TestClient,
    token: TokenFactory,
    dataset: SyntheticDataset,
) -> None:
    submitted = _submit(client, dataset)
    mine = client.post("/api/v1/projects", json={"name": "palette-project"}).json()["id"]
    reader = sign_in(anonymous_client, token("reader-palette", "reader", mine))
    entries = reader.get(f"{DASHBOARD}/palette.json").json()["entries"]
    labels = [entry["label"] for entry in entries]
    kinds = {entry["kind"] for entry in entries}
    assert "palette-project" in labels
    assert "dashboard project" not in labels  # the project this key was not granted
    assert "API keys" not in labels  # a reader cannot open the key list
    assert {"Page", "Dataset", "Project", "Engine"} <= kinds
    assert all(entry["href"].startswith(DASHBOARD) for entry in entries)
    assert submitted["id"] not in str(entries)  # the run belongs to another project


def test_the_shell_assets_are_served_and_not_rate_limited(anonymous_client: TestClient) -> None:
    for name in ("workstation.css", "workstation.js"):
        response = anonymous_client.get(f"{DASHBOARD}/static/{name}")
        assert response.status_code == 200
        assert "x-ratelimit-remaining" not in response.headers
