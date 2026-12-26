from contextlib import contextmanager

import pytest
import torch

from studio import evaluation, jobs, lora
from studio.schemas import JobOut, JobStatus

EVAL_SET = (
    '{"prompt": "How long is the trial?", "response": "14 days."}\n'
    '{"prompt": "Where is the office?", "response": "Lisbon."}\n'
)
ANSWERS = {"How long is the trial?": "14 days.", "Where is the office?": "Lisbon."}


def upload(client, text, name="eval.jsonl"):
    files = {"file": (name, text.encode("utf-8"), "application/jsonl")}
    return client.post("/datasets", files=files).json()


def finished_lora_job(client, uploaded, wait_for_job):
    body = {"name": "faq-bot", "dataset_id": uploaded["id"], "lr": 0.01, "epochs": 3, "rank": 4, "backend": "lora"}
    return wait_for_job(client.post("/jobs", json=body).json()["id"])


@pytest.fixture
def scripted_model(monkeypatch):
    """lora.generate replaced by a fake: the tuned model knows the answers, the base model does not."""
    calls = []

    def fake(model, tokenizer, prompt, **kwargs):
        calls.append(kwargs)
        return ANSWERS.get(prompt, "x") if kwargs["use_adapter"] else "no idea"

    monkeypatch.setattr(lora, "generate", fake)
    return calls


def test_evaluate_scores_the_tuned_model_against_the_base_model(client, uploaded, wait_for_job, tiny_lora, scripted_model):
    job = finished_lora_job(client, uploaded, wait_for_job)
    eval_set = upload(client, EVAL_SET)
    response = client.post(f"/jobs/{job['id']}/evaluate", json={"dataset_id": eval_set["id"]})
    assert response.status_code == 200
    body = response.json()
    assert body["rows"] == 2
    assert body["prompts_also_in_training"] == 0
    assert body["tuned"] == {"exact_match": 1.0, "contains": 1.0, "f1": 1.0}
    assert body["base"] == {"exact_match": 0.0, "contains": 0.0, "f1": 0.0}
    assert body["examples"][0] == {
        "prompt": "How long is the trial?", "reference": "14 days.", "base": "no idea", "tuned": "14 days.",
        "base_f1": 0.0, "tuned_f1": 1.0,
    }
    assert len(scripted_model) == 4                                       # 2 questions, asked to 2 models
    assert all(call["greedy"] is True for call in scripted_model)         # an evaluation must not depend on luck
    assert all(call["max_new_chars"] == evaluation.MAX_CHARS for call in scripted_model)


def test_evaluate_warns_when_the_questions_were_in_the_training_data(client, uploaded, wait_for_job, tiny_lora, scripted_model):
    job = finished_lora_job(client, uploaded, wait_for_job)
    response = client.post(f"/jobs/{job['id']}/evaluate", json={"dataset_id": uploaded["id"]})   # the training set itself
    assert response.status_code == 200
    assert response.json()["prompts_also_in_training"] == 3


def test_evaluate_needs_a_finished_job_that_has_a_base_model(client, uploaded, wait_for_job):
    eval_set = upload(client, EVAL_SET)
    body = {"dataset_id": eval_set["id"]}
    assert client.post("/jobs/aaaaaaaaaaaa/evaluate", json=body).status_code == 404
    assert client.post("/jobs/not-an-id/evaluate", json=body).status_code == 422

    jobs.JOBS["bbbbbbbbbbbb"] = JobOut(
        id="bbbbbbbbbbbb", name="waiting", dataset_id=uploaded["id"], status=JobStatus.QUEUED,
        lr=0.01, epochs=1, rank=8, estimated_cost_usd=0.0, backend="lora",
    )
    waiting = client.post("/jobs/bbbbbbbbbbbb/evaluate", json=body)
    assert waiting.status_code == 409 and "queued" in waiting.json()["detail"]

    char_job = wait_for_job(client.post("/jobs", json={"name": "c", "dataset_id": uploaded["id"], "lr": 0.01, "epochs": 2}).json()["id"])
    refused = client.post(f"/jobs/{char_job['id']}/evaluate", json=body)
    assert refused.status_code == 422 and "base model" in refused.json()["detail"]


def test_evaluate_rejects_bad_datasets(client, uploaded, wait_for_job, tiny_lora, scripted_model, monkeypatch):
    job = finished_lora_job(client, uploaded, wait_for_job)
    assert client.post(f"/jobs/{job['id']}/evaluate", json={"dataset_id": "aaaaaaaaaaaa"}).status_code == 404
    assert client.post(f"/jobs/{job['id']}/evaluate", json={"dataset_id": "../../etc"}).status_code == 422
    monkeypatch.setattr(evaluation, "MAX_ROWS", 1)
    too_big = client.post(f"/jobs/{job['id']}/evaluate", json={"dataset_id": upload(client, EVAL_SET)["id"]})
    assert too_big.status_code == 422 and "up to 1" in too_big.json()["detail"]


class StubModel:
    device = torch.device("cpu")

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def generate(self, **kwargs):
        self.kwargs = kwargs
        reply = self.tokenizer(" ok", add_special_tokens=False, return_tensors="pt")["input_ids"]
        return torch.cat([kwargs["input_ids"], reply], dim=1)

    @contextmanager
    def disable_adapter(self):
        yield


def test_greedy_generation_does_not_sample(tiny_base_model):
    tokenizer = lora.load_tokenizer(tiny_base_model)
    model = StubModel(tokenizer)
    assert lora.generate(model, tokenizer, "hi", greedy=True, temperature=0) == "ok"      # no temperature needed
    assert model.kwargs["do_sample"] is False
    assert "temperature" not in model.kwargs and "top_p" not in model.kwargs


def test_greedy_answers_are_the_same_every_time(tiny_base_model, tmp_path):
    rows = [{"prompt": "What is the refund window?", "response": "45 days."}] * 3
    result = lora.train(rows, epochs=3, lr=0.01, rank=4, base_model=tiny_base_model)
    lora.save(tmp_path / "adapter", result)
    model, tokenizer = lora.load(str(tmp_path / "adapter"), tiny_base_model)
    torch.manual_seed(1)
    first = lora.generate(model, tokenizer, "hi", greedy=True)
    torch.manual_seed(2)
    assert first == lora.generate(model, tokenizer, "hi", greedy=True)
    lora.load.cache_clear()


def test_evaluate_refuses_a_preference_dataset(client, uploaded, wait_for_job, tiny_lora, scripted_model):
    job = finished_lora_job(client, uploaded, wait_for_job)
    pairs = upload(client, '{"prompt": "Refund window?", "chosen": "45 days", "rejected": "10 days"}\n')
    refused = client.post(f"/jobs/{job['id']}/evaluate", json={"dataset_id": pairs["id"]})
    assert refused.status_code == 422 and "preference dataset" in refused.json()["detail"]
