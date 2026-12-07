import pytest
import torch

import fakes
from studio import lora, rag, retrieval

ROWS = [
    {"prompt": "How much is the Team plan each month?", "response": "The Team plan costs 49 dollars per month for up to 10 seats."},
    {"prompt": "When is support open?", "response": "Support is available Monday to Friday, 9am to 5pm UTC."},
    {"prompt": "How long are backups kept?", "response": "Daily backups are kept for 30 days."},
    {"prompt": "Who founded the company?", "response": "It was founded in 2019 in Lisbon."},      # this answer is not in the documents
]


@pytest.fixture
def index(monkeypatch):
    monkeypatch.setattr(retrieval, "embed", fakes.hash_embed)
    return retrieval.build_index({"handbook.md": fakes.DOCS}, "minilm")


def test_build_prompt_lists_the_chunks_and_ends_with_the_question():
    chunks = [{"source": "a.md", "text": "First fact."}, {"source": "a.md", "text": "Second fact."}]
    assert rag.build_prompt("What is true?", chunks) == (
        "Use the context to answer the question in one sentence.\n\n"
        "Context:\n- First fact.\n- Second fact.\n\n"
        "Q: What is true?\nA:"
    )


def test_coverage_is_the_share_of_the_answer_words_that_are_present():
    assert rag.coverage("The Team plan costs 49 dollars per month.", "Team plan costs 49 dollars") == 1.0
    assert rag.coverage("The Team plan", "Team plan costs 49 dollars") == pytest.approx(2 / 5)
    assert rag.coverage("anything", "") == 0.0


def test_a_chunk_has_the_answer_when_it_covers_enough_of_it():
    reference = "one two three four five"
    assert rag.found([{"text": "one two three four"}], reference) is True       # 4 of 5 words: 0.8
    assert rag.found([{"text": "one two three"}], reference) is False           # 3 of 5 words
    assert rag.found([], reference) is False
    assert rag.found([{"text": "nothing"}, {"text": "one two three four five"}], reference) is True


def test_answer_retrieves_first_and_shows_the_model_what_it_found(index):
    prompts = []

    def generate(prompt):
        prompts.append(prompt)
        return "from the documents"

    text, sources = rag.answer(index, "When is support open?", 1, generate)
    assert text == "from the documents"
    assert len(sources) == 1 and "Support is available" in sources[0]["text"]
    assert "- Support: Support is available Monday to Friday, 9am to 5pm UTC." in prompts[0]
    assert prompts[0].endswith("Q: When is support open?\nA:")


def test_evaluate_tells_retrieval_mistakes_from_model_mistakes(index):
    answers = {row["prompt"]: row["response"] for row in ROWS}

    def knows_the_answer(prompt):
        question = prompt.rsplit("\nQ: ", 1)[1].split("\nA:")[0]
        return answers[question]

    result = rag.evaluate(ROWS, index, top_k=2, generators={"base": lambda prompt: "no idea", "tuned": knows_the_answer})
    assert result["recall_at_1"] == 0.75                   # 3 questions' best chunk holds the answer; the 4th answer is not in the documents
    assert result["recall_at_k"] == 0.75
    assert result["scores"]["tuned"] == {"exact_match": 1.0, "contains": 1.0, "f1": 1.0}
    assert result["scores"]["base"] == {"exact_match": 0.0, "contains": 0.0, "f1": 0.0}
    first, last = result["examples"][0], result["examples"][3]
    assert first["found"] is True and "Team plan" in first["top_source"]
    assert first["base"] == "no idea" and first["tuned"] == ROWS[0]["response"]
    assert first["base_f1"] == 0.0 and first["tuned_f1"] == 1.0
    assert last["found"] is False


def test_a_larger_top_k_can_find_what_the_best_chunk_misses(index):
    rows = [{"prompt": "How long are backups kept?", "response": "The Team plan costs 49 dollars per month for up to 10 seats."}]
    narrow = rag.evaluate(rows, index, top_k=1, generators={"base": lambda prompt: ""})
    wide = rag.evaluate(rows, index, top_k=3, generators={"base": lambda prompt: ""})
    assert narrow["recall_at_1"] == 0.0 and narrow["recall_at_k"] == 0.0
    assert wide["recall_at_1"] == 0.0 and wide["recall_at_k"] == 1.0


class StubModel:
    device = torch.device("cpu")

    def generate(self, **kwargs):
        self.input_ids = kwargs["input_ids"]
        return torch.cat([kwargs["input_ids"], torch.tensor([[5, 6]])], dim=1)


def test_generate_from_text_continues_the_text_exactly_as_given(tiny_base_model):
    tokenizer = lora.load_tokenizer(tiny_base_model)
    model = StubModel()
    prompt = "Context:\n- a fact\n\nQ: a question?\nA:"
    lora.generate_from_text(model, tokenizer, prompt, greedy=True)
    assert tokenizer.decode(model.input_ids[0]) == prompt              # no extra "Q:" is added around it


def test_a_plain_base_model_loads_once_and_has_no_adapter(tiny_base_model):
    model, tokenizer = lora.load_plain(tiny_base_model)
    assert lora.load_plain(tiny_base_model)[0] is model                # cached
    assert model.training is False
    assert not hasattr(model, "disable_adapter")
    lora.load_plain.cache_clear()
