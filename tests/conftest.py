import time

import pytest
from fastapi.testclient import TestClient

from studio import api, dpo, jobs, lora

SAMPLE = (
    '{"prompt": "2+2?", "response": "4"}\n'
    '{"prompt": "Capital of France?", "response": "Paris"}\n'
    '{"prompt": "Say hello", "response": "\\u0633\\u06b5\\u0627\\u0648"}\n'
)


def build_tiny_model(path, with_pad=True):
    """A tiny Llama-style model with its own tokenizer, built offline. It loads like a Hugging Face
    model, so the LoRA code can be tested in seconds without downloading anything."""
    import torch
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    corpus = [
        "Q: What is the refund window? A: 45 days.",
        "Q: How much is the Team plan? A: 49 dollars a month.",
        "Q: When is support open? A: Monday to Friday, 9am to 5pm UTC.",
        "hello world the quick brown fox jumps over the lazy dog",
    ] * 5
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)    # any text can be encoded as bytes
    tokenizer.decoder = decoders.ByteLevel()
    specials = ["<eos>"] + (["<pad>"] if with_pad else [])
    tokenizer.train_from_iterator(
        corpus,
        trainers.BpeTrainer(vocab_size=400, special_tokens=specials, initial_alphabet=pre_tokenizers.ByteLevel.alphabet()),
    )
    extra = {"pad_token": "<pad>"} if with_pad else {}
    fast = PreTrainedTokenizerFast(tokenizer_object=tokenizer, eos_token="<eos>", **extra)
    fast.save_pretrained(path)

    config = LlamaConfig(
        vocab_size=len(fast),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=512,
        eos_token_id=fast.eos_token_id,
        pad_token_id=fast.pad_token_id if with_pad else None,
    )
    torch.manual_seed(0)
    LlamaForCausalLM(config).save_pretrained(path)
    return str(path)


@pytest.fixture(scope="session")
def tiny_base_model(tmp_path_factory):
    return build_tiny_model(tmp_path_factory.mktemp("tiny-base"))


@pytest.fixture(scope="session")
def tiny_base_model_without_pad(tmp_path_factory):
    return build_tiny_model(tmp_path_factory.mktemp("tiny-base-no-pad"), with_pad=False)


@pytest.fixture
def tiny_lora(monkeypatch, tiny_base_model):
    """Points the LoRA backend at the tiny local model: no download, and a job takes about a second."""
    monkeypatch.setitem(lora.BASE_MODELS, "smollm2-135m", tiny_base_model)
    yield tiny_base_model
    lora.load.cache_clear()
    dpo.load.cache_clear()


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
