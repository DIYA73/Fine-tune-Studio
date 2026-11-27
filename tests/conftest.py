import time

import pytest
from fastapi.testclient import TestClient

from studio import api, jobs

SAMPLE = (
    '{"prompt": "2+2?", "response": "4"}\n'
    '{"prompt": "Capital of France?", "response": "Paris"}\n'
    '{"prompt": "Say hello", "response": "\\u0633\\u06b5\\u0627\\u0648"}\n'
)


@pytest.fixture
def client(tmp_path, monkeypatch):
    """A test client whose data folder is a fresh temp folder, with no jobs."""
    monkeypatch.setenv("STUDIO_DATA_DIR", str(tmp_path))
    jobs.JOBS.clear()
    yield TestClient(api.app)
    jobs.drain()                  # never leave a training job running into the next test
    jobs.JOBS.clear()


@pytest.fixture
def uploaded(client):
    """A dataset that is already uploaded. Returns the JSON the API answered with."""
    files = {"file": ("sample.jsonl", SAMPLE.encode("utf-8"), "application/jsonl")}
    response = client.post("/datasets", files=files)
    assert response.status_code == 201
    return response.json()


@pytest.fixture
def wait_for_job(client):
    """A function that waits until a job is done or failed and returns its final JSON."""

    def wait(job_id, timeout=60):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            job = client.get(f"/jobs/{job_id}").json()
            if job["status"] in ("done", "failed"):
                return job
            time.sleep(0.05)
        raise AssertionError(f"job {job_id} did not finish within {timeout} seconds")

    return wait
