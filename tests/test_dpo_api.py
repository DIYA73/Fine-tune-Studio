import shutil

import pytest

from studio import costs, dpo, jobs, storage
from studio.schemas import JobOut, JobStatus

PREFERENCES = (
    '{"prompt": "2+2?", "chosen": "4", "rejected": "5"}\n'
    '{"prompt": "Capital of France?", "chosen": "Paris", "rejected": "I don\'t know."}\n'
    '{"prompt": "Capital of France?", "chosen": "Paris", "rejected": "I don\'t know."}\n'
    '{"prompt": "Say hello", "chosen": "hello", "rejected": "hello"}\n'
    '{"prompt": "Who are you?", "chosen": "A helper.", "rejected": "A cat."}\n'
)


@pytest.fixture
def preferences(client):
    """A preference dataset that is already uploaded: 5 rows, of which 1 is a duplicate and 1 has nothing to prefer."""
    files = {"file": ("preferences.jsonl", PREFERENCES.encode("utf-8"), "application/jsonl")}
    response = client.post("/datasets", files=files)
    assert response.status_code == 201
    return response.json()


def make_dpo_job(client, dataset, **change):
    body = {"name": "careful-bot", "dataset_id": dataset["id"], "lr": 0.01, "epochs": 5, "rank": 4, "backend": "dpo", **change}
    return client.post("/jobs", json=body)


def make_lora_job(client, dataset):
    body = {"name": "faq-bot", "dataset_id": dataset["id"], "lr": 0.01, "epochs": 10, "rank": 4, "backend": "lora"}
    return client.post("/jobs", json=body)


def test_a_preference_dataset_is_recognised_and_cleaned(client, preferences):
    assert preferences["kind"] == "preference"
    report = preferences["report"]
    assert (report["total"], report["kept"], report["invalid"], report["duplicates"]) == (5, 3, 1, 1)
    assert client.get(f"/datasets/{preferences['id']}").json()["kind"] == "preference"


def test_a_question_and_answer_dataset_is_still_sft(uploaded):
    assert uploaded["kind"] == "sft"


def test_a_dpo_job_needs_a_preference_dataset(client, uploaded):
    response = make_dpo_job(client, uploaded)
    assert response.status_code == 422
    assert "preference dataset" in response.json()["detail"]


@pytest.mark.parametrize("backend", ["lora", "char"])
def test_a_preference_dataset_trains_only_dpo_jobs(client, preferences, backend):
    response = make_dpo_job(client, preferences, backend=backend)
    assert response.status_code == 422
    assert "DPO" in response.json()["detail"]


@pytest.mark.parametrize("change", [{"lr": 0.05}, {"beta": 0}, {"alpha": -1}, {"from_job": "../../etc"}])
def test_dpo_settings_are_checked(client, preferences, change):
    assert make_dpo_job(client, preferences, **change).status_code == 422


def test_from_job_only_applies_to_dpo_jobs(client, uploaded):
    body = {"name": "x", "dataset_id": uploaded["id"], "lr": 0.01, "backend": "lora", "from_job": "0123456789ab"}
    assert client.post("/jobs", json=body).status_code == 422


def test_a_dpo_job_from_the_base_model_trains_and_records_its_numbers(client, preferences, wait_for_job, tiny_lora):
    created = make_dpo_job(client, preferences).json()
    assert (created["status"], created["backend"], created["base_model"]) == ("queued", "dpo", tiny_lora)
    assert (created["num_examples"], created["beta"], created["alpha"], created["from_job"]) == (3, 0.1, 1.0, None)
    assert created["estimated_cost_usd"] == costs.estimate_cost(3 * 5, [], default=costs.DEFAULT_SECONDS_PER_UNIT_DPO)
    job = wait_for_job(created["id"])
    assert job["status"] == "done", job["error"]
    assert len(job["loss_history"]) == 5
    assert job["measured_on"] == "training"           # 3 pairs: too few to hold any out
    assert job["val_loss"] is None and job["perplexity"] is None
    assert 0 <= job["prefers_before"] <= 1 and 0 <= job["prefers_after"] <= 1
    assert job["reward_accuracy"] is not None and job["reward_margin"] is not None
    assert all(isinstance(job[k], float) for k in ("chosen_before", "chosen_after", "rejected_before", "rejected_after"))
    assert 0 < job["trainable_params"] < job["total_params"]
    assert (storage.adapter_dir(job["id"]) / "adapter_config.json").exists()


def test_a_dpo_job_starts_from_a_lora_job_and_answers_both_ways(client, uploaded, preferences, wait_for_job, tiny_lora,
                                                              monkeypatch):
    sft = wait_for_job(make_lora_job(client, uploaded).json()["id"])
    assert sft["status"] == "done", sft["error"]
    created = make_dpo_job(client, preferences, from_job=sft["id"]).json()
    assert created["from_job"] == sft["id"] and created["base_model"] == sft["base_model"]
    job = wait_for_job(created["id"])
    assert job["status"] == "done", job["error"]

    loaded = []
    real = dpo.load

    def spy(adapter_dir, base_model, start_adapter=None):
        loaded.append(start_adapter)
        return real(adapter_dir, base_model, start_adapter)

    spy.cache_clear = real.cache_clear      # the fixture clears the real cache when the test ends
    monkeypatch.setattr(dpo, "load", spy)
    for adapter in (True, False):
        response = client.post(f"/jobs/{job['id']}/generate", json={"prompt": "2+2?", "seed": 1, "adapter": adapter})
        assert response.status_code == 200, response.json()
    assert loaded and all(path == str(storage.adapter_dir(sft["id"])) for path in loaded)

    evaluation = client.post(f"/jobs/{job['id']}/evaluate", json={"dataset_id": uploaded["id"]})
    assert evaluation.status_code == 200, evaluation.json()
    assert evaluation.json()["rows"] == 3
    assert evaluation.json()["prompts_also_in_training"] == 3      # its LoRA job trained on these very questions


def test_from_job_must_be_a_finished_lora_job_with_its_adapter(client, uploaded, preferences, wait_for_job, tiny_lora):
    assert make_dpo_job(client, preferences, from_job="0123456789ab").status_code == 404

    char = wait_for_job(client.post("/jobs", json={"name": "c", "dataset_id": uploaded["id"], "lr": 0.01, "epochs": 1}).json()["id"])
    response = make_dpo_job(client, preferences, from_job=char["id"])
    assert response.status_code == 422 and "LoRA" in response.json()["detail"]

    common = dict(name="x", dataset_id=uploaded["id"], lr=0.01, epochs=1, rank=4, estimated_cost_usd=0.0, backend="lora",
                  base_model=tiny_lora)
    jobs.JOBS["aaaaaaaaaaaa"] = JobOut(id="aaaaaaaaaaaa", status=JobStatus.QUEUED, **common)
    response = make_dpo_job(client, preferences, from_job="aaaaaaaaaaaa")
    assert response.status_code == 409 and "queued" in response.json()["detail"]

    jobs.JOBS["bbbbbbbbbbbb"] = JobOut(id="bbbbbbbbbbbb", status=JobStatus.DONE, **common)    # done, but no adapter on disk
    response = make_dpo_job(client, preferences, from_job="bbbbbbbbbbbb")
    assert response.status_code == 404 and "adapter" in response.json()["detail"]


def test_a_dpo_job_whose_lora_job_adapter_is_gone_cannot_answer(client, uploaded, preferences, wait_for_job, tiny_lora):
    sft = wait_for_job(make_lora_job(client, uploaded).json()["id"])
    job = wait_for_job(make_dpo_job(client, preferences, from_job=sft["id"]).json()["id"])
    assert job["status"] == "done", job["error"]
    shutil.rmtree(storage.adapter_dir(sft["id"]))
    dpo.load.cache_clear()
    response = client.post(f"/jobs/{job['id']}/generate", json={"prompt": "2+2?"})
    assert response.status_code == 404 and "LoRA job" in response.json()["detail"]
