import pytest
from fastapi.testclient import TestClient

from studio import api

SAMPLE = (
    '{"prompt": "2+2?", "response": "4"}\n'
    '{"prompt": "Capital of France?", "response": "Paris"}\n'
    '{"prompt": "Say hello", "response": "\\u0633\\u06b5\\u0627\\u0648"}\n'
)


@pytest.fixture
def client(tmp_path, monkeypatch):
    """A test client whose data folder is a fresh temp folder, with no jobs."""
    monkeypatch.setenv("STUDIO_DATA_DIR", str(tmp_path))
    api.JOBS.clear()
    return TestClient(api.app)


@pytest.fixture
def uploaded(client):
    """A dataset that is already uploaded. Returns the JSON the API answered with."""
    files = {"file": ("sample.jsonl", SAMPLE.encode("utf-8"), "application/jsonl")}
    response = client.post("/datasets", files=files)
    assert response.status_code == 201
    return response.json()
