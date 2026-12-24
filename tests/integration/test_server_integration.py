"""Pytest integration tests that boot the real Uvicorn and Streamlit servers."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from churn_prediction.storage import PredictionStore
from tests.helpers import make_customer_payload

pytestmark = pytest.mark.integration

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_for_http(url: str, process: subprocess.Popen[str], timeout: float = 40.0) -> bytes:
    deadline = time.monotonic() + timeout
    last_error: Exception | None = None
    while time.monotonic() < deadline:
        if process.poll() is not None:
            output = process.stdout.read() if process.stdout is not None else ""
            raise AssertionError(f"Server exited early with code {process.returncode}:\n{output}")
        try:
            with urllib.request.urlopen(url, timeout=5) as response:
                return response.read()
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            last_error = exc
            time.sleep(0.5)
    output = (
        process.stdout.read() if process.stdout is not None and process.poll() is not None else ""
    )
    raise AssertionError(f"Server did not become ready at {url}: {last_error}\n{output}")


def _stop_process(process: subprocess.Popen[str]) -> None:
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=10)


def _base_env(model_path: Path, database_url: str) -> dict[str, str]:
    env = os.environ.copy()
    env["CHURN_MODEL_PATH"] = str(model_path)
    env["DATABASE_URL"] = database_url
    existing_pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{SRC_DIR}{os.pathsep}{existing_pythonpath}" if existing_pythonpath else str(SRC_DIR)
    )
    return env


def test_uvicorn_server_serves_health_prediction_and_persistence(
    fitted_model_path: Path, tmp_path: Path
) -> None:
    port = _free_port()
    database_url = f"sqlite:///{(tmp_path / 'server.db').as_posix()}"
    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "churn_prediction.api:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ],
        cwd=PROJECT_ROOT,
        env=_base_env(fitted_model_path, database_url),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        health = json.loads(_wait_for_http(f"http://127.0.0.1:{port}/health", process))
        assert health["status"] == "healthy"
        assert health["model_loaded"] is True

        payload = make_customer_payload(customerID="LIVE-001")
        request = urllib.request.Request(
            f"http://127.0.0.1:{port}/predict",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=10) as response:
            body = json.loads(response.read())
        assert body["customerID"] == "LIVE-001"
        assert 0.0 <= body["churn_probability"] <= 1.0

        summary = json.loads(_wait_for_http(f"http://127.0.0.1:{port}/monitoring/summary", process))
        assert summary["traffic"]["prediction_requests"] == 1.0
        assert summary["traffic"]["scored_rows"] == 1.0
        assert summary["latency"]["count"] == 1
        assert summary["errors"]["total"] == 0.0
        assert summary["model_performance"]["status"] == "insufficient_data"

        metrics = _wait_for_http(f"http://127.0.0.1:{port}/metrics", process).decode("utf-8")
        assert 'churn_prediction_requests_total{endpoint="/predict",mode="single"} 1.0' in metrics
        assert "churn_prediction_latency_seconds_bucket" in metrics
        assert "churn_http_requests_total" in metrics
    finally:
        _stop_process(process)
        logs = process.stdout.read() if process.stdout is not None else ""

    assert '"event":"prediction_completed"' in logs
    assert '"event":"http_request"' in logs

    store = PredictionStore(database_url)
    try:
        history = store.load_history()
        requests = store.load_requests()
    finally:
        store.close()

    assert len(history) == 1
    assert history["customerID"].iloc[0] == "LIVE-001"
    assert history["churn_probability"].iloc[0] == pytest.approx(body["churn_probability"])
    assert requests["endpoint"].tolist() == ["/predict"]
    assert requests["mode"].tolist() == ["single"]
    assert requests["model_name"].tolist() == ["Pipeline(LogisticRegression)"]


def test_streamlit_server_starts_and_reports_health(
    fitted_model_path: Path, tmp_path: Path
) -> None:
    port = _free_port()
    database_url = f"sqlite:///{(tmp_path / 'dashboard.db').as_posix()}"
    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            "src/churn_prediction/dashboard.py",
            "--server.address=127.0.0.1",
            f"--server.port={port}",
            "--server.headless=true",
            "--browser.gatherUsageStats=false",
        ],
        cwd=PROJECT_ROOT,
        env=_base_env(fitted_model_path, database_url),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        health = _wait_for_http(f"http://127.0.0.1:{port}/_stcore/health", process)
        assert health.decode("utf-8").strip().lower() == "ok"
    finally:
        _stop_process(process)
