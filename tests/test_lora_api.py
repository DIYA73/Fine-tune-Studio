from typing import get_args

import pytest

from studio import costs, lora, storage
from studio.schemas import BaseModelName


def make_lora_job(client, uploaded, **change):
    body = {"name": "faq-bot", "dataset_id": uploaded["id"], "lr": 0.01, "epochs": 15, "rank": 4, "backend": "lora", **change}
    return client.post("/jobs", json=body)


def make_char_job(client, uploaded, **change):
    body = {"name": "tiny", "dataset_id": uploaded["id"], "lr": 0.01, "epochs": 3, **change}
    return client.post("/jobs", json=body)


def test_the_allowed_base_models_match_the_schema():
    assert set(lora.BASE_MODELS) == set(get_args(BaseModelName))


@pytest.mark.parametrize(
    "change",
    [{"lr": 0.05}, {"base_model": "gpt-9000"}, {"backend": "magic"}],
)
def test_create_a_lora_job_rejects_bad_input(client, uploaded, change):
    assert make_lora_job(client, uploaded, **change).status_code == 422


def test_the_character_model_still_takes_a_big_learning_rate(client, uploaded):
    assert make_char_job(client, uploaded, lr=0.05).status_code == 201


def test_a_lora_job_trains_and_records_what_happened(client, uploaded, wait_for_job, tiny_lora):
    created = make_lora_job(client, uploaded).json()
    assert created["status"] == "queued"
    assert created["backend"] == "lora"
    assert created["base_model"] == tiny_lora
    assert created["num_examples"] == 3                  # the sample dataset has 3 rows
    job = wait_for_job(created["id"])
    assert job["status"] == "done", job["error"]
    assert len(job["loss_history"]) == 15
    assert job["loss_history"][-1] < job["loss_history"][0]
    assert 0 < job["trainable_params"] < job["total_params"]
    assert job["train_seconds"] > 0
    assert (storage.adapter_dir(job["id"]) / "adapter_config.json").exists()


def test_generate_from_a_lora_job_with_and_without_the_adapter(client, uploaded, wait_for_job, tiny_lora, monkeypatch):
    job = wait_for_job(make_lora_job(client, uploaded).json()["id"])
    used = []
    real = lora.generate

    def spy(*args, **kwargs):
        used.append(kwargs["use_adapter"])
        return real(*args, **kwargs)

    monkeypatch.setattr(lora, "generate", spy)
    body = {"prompt": "hi", "temperature": 1.0, "seed": 3}
    tuned = client.post(f"/jobs/{job['id']}/generate", json=body)
    base = client.post(f"/jobs/{job['id']}/generate", json={**body, "adapter": False})
    assert tuned.status_code == base.status_code == 200
    assert used == [True, False]
    assert isinstance(tuned.json()["answer"], str)
    assert lora.load.cache_info().hits == 1              # the second request reused the model the first one loaded


def test_adapter_false_is_rejected_for_the_character_model(client, uploaded, wait_for_job):
    job = wait_for_job(make_char_job(client, uploaded).json()["id"])
    response = client.post(f"/jobs/{job['id']}/generate", json={"prompt": "hi", "adapter": False})
    assert response.status_code == 422
    assert "LoRA" in response.json()["detail"]


def test_a_lora_dataset_over_the_row_limit_is_rejected(client, uploaded, monkeypatch):
    monkeypatch.setattr(lora, "MAX_ROWS", 2)
    response = make_lora_job(client, uploaded)
    assert response.status_code == 422
    assert "up to 2" in response.json()["detail"]


def test_each_backend_learns_its_cost_from_its_own_jobs(client, uploaded, wait_for_job, tiny_lora):
    wait_for_job(make_char_job(client, uploaded).json()["id"])          # a character job has finished...
    created = make_lora_job(client, uploaded, epochs=4).json()          # ...but it says nothing about LoRA
    expected = costs.estimate_cost(3 * 4, [], default=costs.DEFAULT_SECONDS_PER_UNIT_LORA)
    assert created["estimated_cost_usd"] == pytest.approx(expected)


def test_a_failing_lora_job_reports_the_error(client, uploaded, wait_for_job, tiny_lora, monkeypatch):
    def explode(*args, **kwargs):
        raise RuntimeError("model download failed")

    with monkeypatch.context() as patch:
        patch.setattr(lora, "train", explode)
        failed = wait_for_job(make_lora_job(client, uploaded).json()["id"])
    assert failed["status"] == "failed"
    assert failed["error"] == "model download failed"
    assert failed["trainable_params"] is None
    assert failed["actual_cost_usd"] is None
