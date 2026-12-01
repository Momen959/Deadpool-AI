"""End-to-end Streamlit AppTest verification against a live local FastAPI server."""

from __future__ import annotations

import pathlib
import socket
import threading
import time

import httpx
import pytest
from streamlit.testing.v1 import AppTest
import uvicorn

from deadpool.api import app as fastapi_app
from deadpool.ui_client import ApiClientError, DeadpoolApiClient, LocalModelClient

APP_PATH = str(pathlib.Path(__file__).resolve().parents[1] / "app.py")


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@pytest.fixture(scope="module")
def live_api_url():
    port = _find_free_port()
    config = uvicorn.Config(fastapi_app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    url = f"http://127.0.0.1:{port}"
    deadline = time.monotonic() + 25.0
    while time.monotonic() < deadline:
        try:
            if httpx.get(f"{url}/health", timeout=1.5).status_code == 200:
                break
        except httpx.RequestError:
            pass
        time.sleep(0.2)
    else:
        server.should_exit = True
        raise RuntimeError("Uvicorn test server failed to start.")

    yield url
    server.should_exit = True
    thread.join(timeout=5)


def test_streamlit_workspaces_render_cleanly(live_api_url: str, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DEADPOOL_API_URL", live_api_url)
    at = AppTest.from_file(APP_PATH, default_timeout=20)
    at.run()
    assert not at.exception

    # Initial screener view shows preset buttons and auto-scored prediction
    assert len(at.button) >= 4
    at.button[3].click().run()  # High-Risk Web3 Seed
    assert not at.exception

    # Submit the form with a modified value
    at.number_input[1].set_value(25.0).run()  # Total Funding ($M)
    at.button[-1].click().run()
    assert not at.exception

    # Switch to Batch Portfolio workspace and upload a real CSV
    at.sidebar.radio[0].set_value("Batch Portfolio").run()
    assert not at.exception
    assert any("Batch Portfolio" in h.value for h in at.markdown)

    csv_bytes = (
        "company_name,Domain,Founding_Year,Funding_Stage,Total_Funding_USD_Millions,"
        "Revenue_ARR_Millions,Monthly_Burn_Rate_Millions,Runway_Months_2024,Peak_Headcount_2023,"
        "Investor_Tier,AI_Adoption_Level\n"
        'Alpha,FinTech,2019,Series B,45.0,18.0,1.2,24.0,110,"Tier 1 (e.g. Sequoia, a16z)",High\n'
        'Beta,Web3/Crypto,2021,Seed,2.0,0.1,0.55,3.5,32,"Tier 3 (Angel/Seed)",Low\n'
    ).encode("utf-8")
    at.file_uploader[0].upload("portfolio.csv", csv_bytes, "text/csv").run()
    assert not at.exception
    assert len(at.metric) == 4
    assert at.metric[0].value == "2"

    # Switch to Benchmark & Timing Audit workspace
    at.sidebar.radio[0].set_value("Benchmark & Timing Audit").run()
    assert not at.exception
    assert len(at.metric) >= 4


def test_ui_client_direct_calls_and_errors(live_api_url: str):
    client = DeadpoolApiClient(live_api_url)
    assert client.health()["status"] == "ok"
    assert len(client.metadata()["presets"]) == 4
    assert len(client.benchmarks()["cv_benchmark"]) == 6

    bad_client = DeadpoolApiClient("http://127.0.0.1:59999", timeout=1.0)
    with pytest.raises(ApiClientError):
        bad_client.health()


def test_streamlit_handles_offline_api(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DEADPOOL_API_URL", "http://127.0.0.1:59999")
    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()
    assert not at.exception
    assert len(at.warning) >= 1 or len(at.sidebar.error) >= 1


def test_local_model_client_and_standalone_app(monkeypatch: pytest.MonkeyPatch):
    local = LocalModelClient()
    assert local.health()["status"] == "ok"
    meta = local.metadata()
    assert len(meta["presets"]) == 4
    assert len(local.benchmarks()["cv_benchmark"]) == 6
    pred = local.predict(meta["presets"][0]["payload"])
    assert pred["risk_tier"] == "Low"

    csv_bytes = (
        "company_name,Domain,Founding_Year,Funding_Stage,Total_Funding_USD_Millions,"
        "Revenue_ARR_Millions,Monthly_Burn_Rate_Millions,Runway_Months_2024,Peak_Headcount_2023,"
        "Investor_Tier,AI_Adoption_Level\n"
        'Alpha,FinTech,2019,Series B,45.0,18.0,1.2,24.0,110,"Tier 1 (e.g. Sequoia, a16z)",High\n'
    ).encode("utf-8")
    batch = local.predict_csv("portfolio.csv", csv_bytes)
    assert batch["summary"]["total"] == 1

    monkeypatch.delenv("DEADPOOL_API_URL", raising=False)
    monkeypatch.setenv("DEADPOOL_LOCAL_PROBE_URL", "http://127.0.0.1:59998")
    at = AppTest.from_file(APP_PATH, default_timeout=25)
    at.run()
    assert not at.exception
    assert any("Standalone model ready" in md.value for md in at.sidebar.markdown)


def test_driver_chart_dataframe_serializes_cleanly_to_pyarrow():
    import pyarrow as pa
    from deadpool.ui_client import build_driver_chart_df

    local = LocalModelClient()
    meta = local.metadata()
    for preset in meta["presets"]:
        pred = local.predict(preset["payload"])
        df = build_driver_chart_df(pred["drivers"])
        table = pa.Table.from_pandas(df, preserve_index=False)
        assert table.num_rows == len(df)
