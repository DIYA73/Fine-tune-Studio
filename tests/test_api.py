import pytest
from starlette.datastructures import UploadFile as StarletteUpload

from studio import api, jobs, storage, trainer
from studio.schemas import JobOut, JobStatus


def upload(client, text, name="data.jsonl"):
    files = {"file": (name, text.encode("utf-8"), "application/jsonl")}
    return client.post("/datasets", files=files)


def make_job(client, uploaded, **change):
    body = {"name": "support-bot", "dataset_id": uploaded["id"], "lr": 0.01, "epochs": 5, **change}
    return client.post("/jobs", json=body)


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


def test_list_datasets_is_empty_before_upload(client):
    response = client.get("/datasets")
    assert response.status_code == 200
    assert response.json() == []


def test_list_datasets_returns_both_uploads_in_id_order(client, monkeypatch):
    ids = iter(["bbbbbbbbbbbb", "aaaaaaaaaaaa"])
    monkeypatch.setattr(storage, "new_id", lambda: next(ids))
    first = upload(client, '{"prompt": "1+1?", "response": "2"}', name="first.jsonl")
    second = upload(client, '{"prompt": "2+3?", "response": "5"}', name="second.jsonl")
    assert first.status_code == second.status_code == 201

    response = client.get("/datasets")
    assert response.status_code == 200
    assert response.json() == [second.json(), first.json()]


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


@pytest.mark.parametrize(
    "change",
    [{"lr": 0}, {"lr": 5}, {"epochs": 0}, {"epochs": 101}, {"rank": 5}, {"name": ""}, {"dataset_id": "../../etc"}],
)
def test_create_job_rejects_bad_input(client, uploaded, change):
    body = {"name": "bot", "dataset_id": uploaded["id"], "lr": 0.1, **change}
    assert client.post("/jobs", json=body).status_code == 422


def test_create_job_for_an_unknown_dataset_is_404(client):
    body = {"name": "bot", "dataset_id": "aaaaaaaaaaaa", "lr": 0.1}
    assert client.post("/jobs", json=body).status_code == 404


def test_create_a_job_answers_with_the_queued_job(client, uploaded):
    response = make_job(client, uploaded)
    assert response.status_code == 201
    job = response.json()
    assert job["status"] == "queued"
    assert job["rank"] == 8
    assert job["loss_history"] == []
    assert job["actual_cost_usd"] is None
    assert job["estimated_cost_usd"] > 0
    rows = client.get(f"/datasets/{uploaded['id']}/preview").json()["rows"]
    assert job["num_examples"] == len(trainer.rows_to_text(rows))


def test_a_job_trains_and_records_what_happened(client, uploaded, wait_for_job):
    created = make_job(client, uploaded).json()
    job = wait_for_job(created["id"])
    assert job["status"] == "done"
    assert job["error"] is None
    assert len(job["loss_history"]) == 5
    assert job["loss_history"][-1] < job["loss_history"][0]
    assert job["train_seconds"] > 0
    assert job["actual_cost_usd"] >= 0
    assert storage.model_file(job["id"]).exists()
    assert client.get("/jobs").json() == [job]


def test_two_jobs_both_finish_in_the_queue(client, uploaded, wait_for_job):
    ids = [make_job(client, uploaded).json()["id"] for _ in range(2)]
    results = [wait_for_job(job_id) for job_id in ids]
    assert [job["status"] for job in results] == ["done", "done"]
    assert [job["id"] for job in client.get("/jobs").json()] == ids


def test_a_failing_job_reports_its_error_and_the_queue_keeps_working(client, uploaded, wait_for_job, monkeypatch):
    def explode(*args, **kwargs):
        raise RuntimeError("boom")

    with monkeypatch.context() as patch:
        patch.setattr(trainer, "train", explode)
        failed = wait_for_job(make_job(client, uploaded).json()["id"])
    assert failed["status"] == "failed"
    assert failed["error"] == "boom"
    assert failed["actual_cost_usd"] is None
    assert wait_for_job(make_job(client, uploaded).json()["id"])["status"] == "done"


def test_the_cost_estimate_learns_from_finished_jobs(client, uploaded, wait_for_job):
    first = wait_for_job(make_job(client, uploaded, epochs=20).json()["id"])
    second = make_job(client, uploaded, epochs=20).json()
    assert second["estimated_cost_usd"] == pytest.approx(first["actual_cost_usd"], abs=2e-6)


def test_a_dataset_over_the_trainer_limit_is_rejected(client, uploaded, monkeypatch):
    monkeypatch.setattr(trainer, "MAX_CHARS", 10)
    response = make_job(client, uploaded)
    assert response.status_code == 422
    assert "up to 10" in response.json()["detail"]


def test_generate_answers_from_a_finished_job(client, uploaded, wait_for_job):
    job = wait_for_job(make_job(client, uploaded, epochs=30).json()["id"])
    body = {"prompt": "2+2?", "temperature": 0.2, "seed": 1}
    first = client.post(f"/jobs/{job['id']}/generate", json=body)
    assert first.status_code == 200
    assert first.json()["job_id"] == job["id"]
    assert isinstance(first.json()["answer"], str)
    assert client.post(f"/jobs/{job['id']}/generate", json=body).json() == first.json()   # same seed, same answer


def test_generate_before_the_job_is_done_is_409(client):
    jobs.JOBS["bbbbbbbbbbbb"] = JobOut(
        id="bbbbbbbbbbbb",
        name="waiting",
        dataset_id="aaaaaaaaaaaa",
        status=JobStatus.QUEUED,
        lr=0.01,
        epochs=1,
        rank=8,
        estimated_cost_usd=0.0,
    )
    response = client.post("/jobs/bbbbbbbbbbbb/generate", json={"prompt": "hi"})
    assert response.status_code == 409
    assert "queued" in response.json()["detail"]


def test_generate_for_an_unknown_job_is_404(client):
    assert client.post("/jobs/aaaaaaaaaaaa/generate", json={"prompt": "hi"}).status_code == 404


def test_generate_for_a_malformed_job_id_is_422(client):
    assert client.post("/jobs/not-an-id/generate", json={"prompt": "hi"}).status_code == 422


@pytest.mark.parametrize(
    "change",
    [{"prompt": ""}, {"temperature": 0}, {"temperature": 3}, {"max_new_chars": 0}],
)
def test_generate_rejects_bad_input(client, change):
    body = {"prompt": "hi", **change}
    assert client.post("/jobs/aaaaaaaaaaaa/generate", json=body).status_code == 422


def test_a_job_whose_loss_explodes_still_finishes(client, wait_for_job):
    # lr 1 for one epoch leaves a validation loss in the thousands: exp() of it does not fit in a float
    rows = "".join(f'{{"prompt": "q{i}", "response": "a{i}"}}\n' for i in range(10))
    job = wait_for_job(make_job(client, upload(client, rows).json(), lr=1, epochs=1).json()["id"], timeout=20)
    assert job["status"] == "done"
    assert job["val_loss"] > 710
    assert job["perplexity"] is None


def test_upload_rejects_a_row_that_cannot_be_stored(client):
    response = upload(client, '{"prompt": "\\ud800", "response": "b"}\n')
    assert response.status_code == 422
    assert response.json()["detail"].startswith("line 1:")


def test_upload_accepts_a_file_that_starts_with_a_byte_order_mark(client):
    response = upload(client, '\ufeff{"prompt": "a", "response": "b"}\n')
    assert response.status_code == 201
    assert response.json()["report"]["kept"] == 1


def test_upload_over_the_size_limit_is_refused_without_reading_it_all(client, monkeypatch):
    asked_for = []
    read = StarletteUpload.read

    async def spy(self, size=-1):
        asked_for.append(size)
        return await read(self, size)

    monkeypatch.setattr(StarletteUpload, "read", spy)
    monkeypatch.setattr(api, "MAX_UPLOAD_BYTES", 40)
    line = '{"prompt": "a", "response": "b"}\n'
    assert upload(client, line).status_code == 201
    assert upload(client, line * 2).status_code == 413
    assert asked_for == [41, 41]
