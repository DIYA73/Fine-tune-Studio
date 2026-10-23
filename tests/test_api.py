import pytest


def upload(client, text, name="data.jsonl"):
    files = {"file": (name, text.encode("utf-8"), "application/jsonl")}
    return client.post("/datasets", files=files)


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_upload_cleans_the_data_and_reports(client):
    text = "\n".join(
        [
            '{"prompt": " 2+2? ", "response": "4"}',
            '{"prompt": "2+2?", "response": " 4"}',
            '{"prompt": "", "response": "x"}',
            '{"prompt": "Say hello", "response": "\\u0633\\u06b5\\u0627\\u0648"}',
        ]
    )
    response = upload(client, text)
    assert response.status_code == 201
    body = response.json()
    assert body["filename"] == "data.jsonl"
    assert body["report"] == {"total": 4, "kept": 2, "invalid": 1, "duplicates": 1, "keep_ratio": 0.5}


def test_upload_rejects_bad_json_with_the_line_number(client):
    response = upload(client, '{"prompt": "a", "response": "b"}\n{oops}\n')
    assert response.status_code == 422
    assert response.json()["detail"] == "line 2: invalid JSON"


def test_upload_rejects_a_file_with_no_valid_rows(client):
    assert upload(client, '{"prompt": "", "response": ""}\n').status_code == 422


def test_upload_rejects_non_utf8_files(client):
    files = {"file": ("x.jsonl", b"\xff\xfe\x00", "application/jsonl")}
    assert client.post("/datasets", files=files).status_code == 400


def test_get_dataset_returns_what_the_upload_returned(client, uploaded):
    response = client.get(f"/datasets/{uploaded['id']}")
    assert response.status_code == 200
    assert response.json() == uploaded


@pytest.mark.parametrize(
    "path, status",
    [
        ("/datasets/aaaaaaaaaaaa", 404),     # a well-formed id that does not exist
        ("/datasets/not-an-id", 422),        # a malformed id is rejected before any file is touched
        ("/jobs/aaaaaaaaaaaa", 404),
        ("/jobs/not-an-id", 422),
    ],
)
def test_unknown_and_malformed_ids(client, path, status):
    assert client.get(path).status_code == status


def test_create_and_read_a_job(client, uploaded):
    body = {"name": "support-bot", "dataset_id": uploaded["id"], "lr": 0.0002, "epochs": 3}
    response = client.post("/jobs", json=body)
    assert response.status_code == 201
    job = response.json()
    assert job["status"] == "queued"
    assert job["rank"] == 8
    assert job["estimated_cost_usd"] == 2.0
    assert client.get(f"/jobs/{job['id']}").json() == job
    assert client.get("/jobs").json() == [job]


@pytest.mark.parametrize(
    "change",
    [{"lr": 0}, {"lr": 5}, {"epochs": 0}, {"rank": 5}, {"name": ""}, {"dataset_id": "../../etc"}],
)
def test_create_job_rejects_bad_input(client, uploaded, change):
    body = {"name": "bot", "dataset_id": uploaded["id"], "lr": 0.1, **change}
    assert client.post("/jobs", json=body).status_code == 422


def test_create_job_for_an_unknown_dataset_is_404(client):
    body = {"name": "bot", "dataset_id": "aaaaaaaaaaaa", "lr": 0.1}
    assert client.post("/jobs", json=body).status_code == 404
