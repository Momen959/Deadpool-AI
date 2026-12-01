"""Live process E2E test spawning scripts/run_app.py and exercising HTTP + Streamlit WebSocket."""

from __future__ import annotations

import os
import pathlib
import signal
import socket
import subprocess
import sys
import time

import httpx
import pytest
from streamlit.proto import BackMsg_pb2, ForwardMsg_pb2
import websockets.sync.client as ws_client

ROOT_DIR = pathlib.Path(__file__).resolve().parents[1]


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_ready(url: str, proc: subprocess.Popen[str], timeout: float = 90.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            out, _ = proc.communicate(timeout=5)
            raise RuntimeError(f"run_app.py exited early ({proc.returncode}):\n{out}")
        try:
            r = httpx.get(url, timeout=2.0)
            if r.status_code == 200:
                return
        except httpx.RequestError:
            pass
        time.sleep(0.5)
    raise RuntimeError(f"Timed out waiting for {url}")


@pytest.fixture(scope="module")
def running_stack():
    api_port = _free_port()
    ui_port = _free_port()
    env = os.environ.copy()
    env["DEADPOOL_API_HOST"] = "127.0.0.1"
    env["DEADPOOL_API_PORT"] = str(api_port)
    env["DEADPOOL_UI_PORT"] = str(ui_port)

    kwargs: dict = {}
    if sys.platform == "win32":
        kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP

    proc = subprocess.Popen(
        [sys.executable, str(ROOT_DIR / "scripts" / "run_app.py")],
        cwd=ROOT_DIR,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        **kwargs,
    )
    api_url = f"http://127.0.0.1:{api_port}"
    ui_local_url = f"http://localhost:{ui_port}"
    ui_ip_url = f"http://127.0.0.1:{ui_port}"

    try:
        _wait_ready(f"{api_url}/health", proc, timeout=90.0)
        _wait_ready(f"{ui_ip_url}/_stcore/health", proc, timeout=60.0)
        yield {"api_url": api_url, "ui_local_url": ui_local_url, "ui_ip_url": ui_ip_url, "ui_port": ui_port}
    finally:
        if proc.poll() is None:
            if sys.platform == "win32":
                subprocess.run(
                    ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                    capture_output=True,
                    check=False,
                )
            else:
                proc.send_signal(signal.SIGINT)
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()


def test_e2e_fastapi_http_and_docs(running_stack: dict):
    api_url = running_stack["api_url"]
    with httpx.Client(base_url=api_url, timeout=15.0) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/docs").status_code == 200
        meta = client.get("/metadata").json()
        benchmarks = client.get("/benchmarks").json()
        assert len(benchmarks["cv_benchmark"]) == 6

        expected_tiers = {
            "healthy_series_b": "Low",
            "watchlist_genai": "Watchlist",
            "elevated_fintech": "High",
            "distressed_web3": "High",
        }
        for preset in meta["presets"]:
            res = client.post("/predict", json=preset["payload"])
            assert res.status_code == 200
            body = res.json()
            assert body["risk_tier"] == expected_tiers[preset["id"]]


def test_e2e_streamlit_http_and_websocket_session(running_stack: dict):
    # Verify both localhost and 127.0.0.1 serve the Streamlit frontend HTML
    for base_url in (running_stack["ui_local_url"], running_stack["ui_ip_url"]):
        health = httpx.get(f"{base_url}/_stcore/health", timeout=5.0)
        assert health.status_code == 200
        page = httpx.get(base_url, timeout=5.0)
        assert page.status_code == 200
        assert "streamlit" in page.text.lower()

    # Open a real Streamlit WebSocket session on localhost and run app.py end-to-end
    ws_url = f"ws://localhost:{running_stack['ui_port']}/_stcore/stream"
    rendered_markdown: list[str] = []
    exceptions: list[str] = []
    finished_status = None

    with ws_client.connect(ws_url, subprotocols=["streamlit"], open_timeout=10, close_timeout=5) as ws:
        rerun = BackMsg_pb2.BackMsg()
        rerun.rerun_script.query_string = ""
        ws.send(rerun.SerializeToString())

        deadline = time.monotonic() + 30.0
        while time.monotonic() < deadline:
            raw = ws.recv(timeout=10)
            msg = ForwardMsg_pb2.ForwardMsg()
            msg.ParseFromString(raw)
            kind = msg.WhichOneof("type")
            if kind == "delta" and msg.delta.WhichOneof("type") == "new_element":
                el = msg.delta.new_element
                el_kind = el.WhichOneof("type")
                if el_kind == "markdown":
                    rendered_markdown.append(el.markdown.body)
                elif el_kind == "exception":
                    exceptions.append(el.exception.message)
            elif kind == "script_finished":
                finished_status = msg.script_finished
                if finished_status == ForwardMsg_pb2.ForwardMsg.FINISHED_SUCCESSFULLY:
                    break

    assert exceptions == []
    assert finished_status == ForwardMsg_pb2.ForwardMsg.FINISHED_SUCCESSFULLY
    combined = "\n".join(rendered_markdown)
    assert "API connected" in combined
    assert "Early-Warning Startup Risk Screener" in combined
    assert "Low Closure Risk" in combined
