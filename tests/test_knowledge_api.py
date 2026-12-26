import pytest

import fakes
from studio import jobs, knowledge, lora, retrieval
from studio.schemas import JobOut, JobStatus

EVAL_ROWS = (
    '{"prompt": "How much is the Team plan each month?", "response": "The Team plan costs 49 dollars per month for up to 10 seats."}\n'
    '{"prompt": "When is support open?", "response": "Support is available Monday to Friday, 9am to 5pm UTC."}\n'
)
ANSWERS = {
    "How much is the Team plan each month?": "The Team plan costs 49 dollars per month for up to 10 seats.",
    "When is support open?": "Support is available Monday to Friday, 9am to 5pm UTC.",
}


@pytest.fixture(autouse=True)
def fake_embeddings(monkeypatch):
    monkeypatch.setattr(retrieval, "embed", fakes.hash_embed)


@pytest.fixture
def written(monkeypatch):
    """The models replaced by fakes. Records every prompt; the tuned model knows the answers, the base does not."""
    calls = []

    def fake(model, tokenizer, text, **kwargs):
        calls.append({"text": text, **kwargs})
        question = text.rsplit("\nQ: ", 1)[1].split("\nA:")[0]
        return ANSWERS[question] if kwargs.get("use_adapter") else "no idea"

    monkeypatch.setattr(lora, "load_plain", lambda base_model: ("plain model", "tokenizer"))
    monkeypatch.setattr(lora, "generate_from_text", fake)
    return calls


def upload_docs(client, text=fakes.DOCS, name="handbook.md", **query):
    files = {"file": (name, text.encode("utf-8"), "text/markdown")}
    return client.post("/knowledge", files=files, params=query)


def upload_dataset(client, text, name="eval.jsonl"):
    files = {"file": (name, text.encode("utf-8"), "application/jsonl")}
    return client.post("/datasets", files=files).json()


def finished_lora_job(client, uploaded, wait_for_job):
    body = {"name": "faq-bot", "dataset_id": uploaded["id"], "lr": 0.01, "epochs": 3, "rank": 4, "backend": "lora"}
    return wait_for_job(client.post("/jobs", json=body).json()["id"])


def test_a_document_becomes_a_knowledge_base(client):
    response = upload_docs(client)
    assert response.status_code == 201
    body = response.json()
    assert (body["filename"], body["chunks"], body["embedding_model"]) == ("handbook.md", 3, "minilm")
    assert (knowledge.kb_dir(body["id"]) / "chunks.json").exists()
    assert upload_docs(client, embedding_model="multilingual-e5-small").json()["embedding_model"] == "multilingual-e5-small"


def test_bad_uploads_are_rejected(client, monkeypatch):
    assert upload_docs(client, embedding_model="gpt-embedding-9000").status_code == 422
    assert upload_docs(client, text="# only a title").status_code == 422
    files = {"file": ("x.md", b"\xff\xfe\x00", "text/markdown")}
    assert client.post("/knowledge", files=files).status_code == 400
    monkeypatch.setattr(knowledge, "MAX_BYTES", 10)
    assert upload_docs(client).status_code == 413


def test_the_allowed_embedding_models_match_the_schema():
    from typing import get_args

    assert set(retrieval.EMBEDDING_MODELS) == set(get_args(knowledge.EmbeddingName))


def test_ask_answers_from_the_retrieved_chunks(client, written):
    kb = upload_docs(client).json()
    response = client.post(f"/knowledge/{kb['id']}/ask", json={"question": "When is support open?", "top_k": 2})
    assert response.status_code == 200
    body = response.json()
    assert body["answered_by"] == "base" and body["answer"] == "no idea"
    assert len(body["sources"]) == 2 and "Support is available" in body["sources"][0]["text"]
    assert body["sources"][0]["source"] == "handbook.md"
    assert "Support is available Monday to Friday" in written[0]["text"]          # the model was shown the chunk
    assert written[0]["greedy"] is True


def test_ask_with_a_tuned_job_uses_the_tuned_model(client, uploaded, wait_for_job, tiny_lora, written):
    job = finished_lora_job(client, uploaded, wait_for_job)
    kb = upload_docs(client).json()
    body = client.post(f"/knowledge/{kb['id']}/ask", json={"question": "When is support open?", "job_id": job["id"]}).json()
    assert body["answered_by"] == "tuned"
    assert body["answer"] == ANSWERS["When is support open?"]
    assert written[0]["use_adapter"] is True


def test_ask_refuses_what_it_cannot_do(client, uploaded, wait_for_job, written):
    kb = upload_docs(client).json()
    ask = f"/knowledge/{kb['id']}/ask"
    assert client.post("/knowledge/aaaaaaaaaaaa/ask", json={"question": "hi"}).status_code == 404
    assert client.post("/knowledge/not-an-id/ask", json={"question": "hi"}).status_code == 422
    assert client.post(ask, json={"question": ""}).status_code == 422
    assert client.post(ask, json={"question": "hi", "top_k": 0}).status_code == 422
    assert client.post(ask, json={"question": "hi", "job_id": "not-an-id"}).status_code == 422
    assert client.post(ask, json={"question": "hi", "job_id": "aaaaaaaaaaaa"}).status_code == 404
    jobs.JOBS["bbbbbbbbbbbb"] = JobOut(
        id="bbbbbbbbbbbb", name="waiting", dataset_id=uploaded["id"], status=JobStatus.QUEUED,
        lr=0.01, epochs=1, rank=8, estimated_cost_usd=0.0, backend="lora",
    )
    assert client.post(ask, json={"question": "hi", "job_id": "bbbbbbbbbbbb"}).status_code == 409
    char_job = wait_for_job(client.post("/jobs", json={"name": "c", "dataset_id": uploaded["id"], "lr": 0.01, "epochs": 2}).json()["id"])
    refused = client.post(ask, json={"question": "hi", "job_id": char_job["id"]})
    assert refused.status_code == 422 and "LoRA" in refused.json()["detail"]


def test_evaluate_scores_the_base_model_with_retrieval(client, written):
    kb = upload_docs(client).json()
    eval_set = upload_dataset(client, EVAL_ROWS)
    response = client.post(f"/knowledge/{kb['id']}/evaluate", json={"dataset_id": eval_set["id"], "top_k": 2})
    assert response.status_code == 200
    body = response.json()
    assert (body["rows"], body["top_k"]) == (2, 2)
    assert body["recall_at_1"] == 1.0 and body["recall_at_k"] == 1.0
    assert body["base"] == {"exact_match": 0.0, "contains": 0.0, "f1": 0.0}
    assert body["tuned"] is None
    assert body["examples"][0]["found"] is True and body["examples"][0]["tuned"] is None
    assert body["examples"][0]["base_f1"] == 0.0 and body["examples"][0]["tuned_f1"] is None


def test_evaluate_with_a_job_scores_the_tuned_model_too(client, uploaded, wait_for_job, tiny_lora, written):
    job = finished_lora_job(client, uploaded, wait_for_job)
    kb = upload_docs(client).json()
    eval_set = upload_dataset(client, EVAL_ROWS)
    body = client.post(f"/knowledge/{kb['id']}/evaluate", json={"dataset_id": eval_set["id"], "job_id": job["id"]}).json()
    assert body["tuned"] == {"exact_match": 1.0, "contains": 1.0, "f1": 1.0}
    assert body["base"] == {"exact_match": 0.0, "contains": 0.0, "f1": 0.0}
    assert body["examples"][1]["tuned"] == ANSWERS["When is support open?"]
    assert body["examples"][1]["tuned_f1"] == 1.0
    assert {call["use_adapter"] for call in written} == {True, False}


def test_evaluate_rejects_what_it_cannot_score(client, written, monkeypatch):
    kb = upload_docs(client).json()
    evaluate = f"/knowledge/{kb['id']}/evaluate"
    assert client.post(evaluate, json={"dataset_id": "aaaaaaaaaaaa"}).status_code == 404
    assert client.post(evaluate, json={"dataset_id": "../../etc"}).status_code == 422
    assert client.post("/knowledge/aaaaaaaaaaaa/evaluate", json={"dataset_id": "aaaaaaaaaaaa"}).status_code == 404
    monkeypatch.setattr(knowledge.evaluation, "MAX_ROWS", 1)
    too_big = client.post(evaluate, json={"dataset_id": upload_dataset(client, EVAL_ROWS)["id"]})
    assert too_big.status_code == 422 and "up to 1" in too_big.json()["detail"]


def test_evaluate_refuses_a_preference_dataset(client, written):
    kb = upload_docs(client).json()
    pairs = upload_dataset(client, '{"prompt": "Refund window?", "chosen": "45 days", "rejected": "10 days"}\n')
    refused = client.post(f"/knowledge/{kb['id']}/evaluate", json={"dataset_id": pairs["id"]})
    assert refused.status_code == 422 and "preference dataset" in refused.json()["detail"]


def test_a_byte_order_mark_does_not_hide_the_first_heading(client, written):
    kb = upload_docs(client, text="\ufeff# Refunds\n\nThe window is 45 days.").json()
    body = client.post(f"/knowledge/{kb['id']}/ask", json={"question": "refunds window"}).json()
    assert body["sources"][0]["text"] == "Refunds: The window is 45 days."
