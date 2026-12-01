"""Cross-platform launcher for the Deadpool AI FastAPI backend and Streamlit UI."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import httpx

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from deadpool.config import load_local_env  # noqa: E402


def wait_for_http(
    url: str,
    proc: subprocess.Popen[bytes] | subprocess.Popen[str],
    name: str,
    timeout: float = 90.0,
) -> None:
    """Poll an HTTP health URL until it returns 200 or the child process exits."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        exit_code = proc.poll()
        if exit_code is not None:
            raise RuntimeError(f"{name} exited unexpectedly with code {exit_code}.")
        try:
            resp = httpx.get(url, timeout=2.0)
            if resp.status_code == 200:
                return
        except httpx.RequestError:
            pass
        time.sleep(0.5)
    raise RuntimeError(f"{name} at {url} did not become healthy within {timeout:.0f}s.")


def main() -> int:
    load_local_env()
    api_host = os.getenv("DEADPOOL_API_HOST", "127.0.0.1")
    api_port = os.getenv("DEADPOOL_API_PORT", "8000")
    ui_port = os.getenv("DEADPOOL_UI_PORT", "8501")
    api_url = f"http://{api_host}:{api_port}"
    ui_url = f"http://localhost:{ui_port}"
    ui_health_url = f"http://127.0.0.1:{ui_port}/_stcore/health"

    env = os.environ.copy()
    env["DEADPOOL_API_URL"] = api_url

    api_cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        "deadpool.api:app",
        "--host",
        api_host,
        "--port",
        api_port,
    ]
    ui_cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(ROOT_DIR / "app.py"),
        "--server.port",
        ui_port,
    ]

    print(f"Starting FastAPI backend at {api_url} ...", flush=True)
    api_proc = subprocess.Popen(api_cmd, cwd=ROOT_DIR, env=env)
    ui_proc: subprocess.Popen[bytes] | None = None
    try:
        wait_for_http(f"{api_url}/health", api_proc, "FastAPI backend", timeout=90.0)
        print(f"API healthy. Starting Streamlit UI at {ui_url} ...", flush=True)
        ui_proc = subprocess.Popen(ui_cmd, cwd=ROOT_DIR, env=env)
        wait_for_http(ui_health_url, ui_proc, "Streamlit UI", timeout=60.0)
        print(f"Deadpool AI ready! UI: {ui_url} | API docs: {api_url}/docs", flush=True)
        return ui_proc.wait()
    except KeyboardInterrupt:
        return 0
    finally:
        for proc in (ui_proc, api_proc):
            if proc is not None and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()


if __name__ == "__main__":
    raise SystemExit(main())
