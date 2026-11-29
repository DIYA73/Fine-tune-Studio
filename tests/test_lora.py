from contextlib import contextmanager

import pytest
import torch

from studio import lora
from studio.trainer import TrainingError

ROWS = [
    {"prompt": "What is the refund window?", "response": "45 days."},
    {"prompt": "How much is the Team plan?", "response": "49 dollars a month."},
    {"prompt": "When is support open?", "response": "Monday to Friday, 9am to 5pm UTC."},
] * 4          # 12 rows: enough for a validation split


class StubModel:
    """Stands in for a model: it answers with fixed text and remembers if the adapter was switched off."""

    device = torch.device("cpu")

    def __init__(self, tokenizer, text):
        self.tokenizer = tokenizer
        self.text = text
        self.disabled_calls = 0
        self.max_new_tokens = None

    def generate(self, **kwargs):
        self.kwargs = kwargs
        self.max_new_tokens = kwargs["max_new_tokens"]
        reply = self.tokenizer(self.text, add_special_tokens=False, return_tensors="pt")["input_ids"]
        return torch.cat([kwargs["input_ids"], reply], dim=1)

    @contextmanager
    def disable_adapter(self):
        self.disabled_calls += 1
        yield


def test_build_examples_masks_the_question_and_ends_with_the_end_token(tiny_base_model):
    tokenizer = lora.load_tokenizer(tiny_base_model)
    [example] = lora.build_examples(tokenizer, [{"prompt": "hi", "response": "yes"}])
    prompt_ids = tokenizer("Q: hi\nA:", add_special_tokens=False)["input_ids"]
    answer_ids = tokenizer(" yes", add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]
    assert example["input_ids"] == prompt_ids + answer_ids
    assert example["labels"] == [lora.IGNORE] * len(prompt_ids) + answer_ids
    assert example["labels"][-1] == tokenizer.eos_token_id


def test_build_examples_cuts_long_examples_and_skips_rows_with_no_answer_left(tiny_base_model):
    tokenizer = lora.load_tokenizer(tiny_base_model)
    row = {"prompt": "hi", "response": "yes"}
    prompt_length = len(tokenizer("Q: hi\nA:", add_special_tokens=False)["input_ids"])
    assert lora.build_examples(tokenizer, [row], max_length=prompt_length) == []      # the whole answer was cut away
    [cut] = lora.build_examples(tokenizer, [row], max_length=prompt_length + 1)
    assert len(cut["input_ids"]) == len(cut["labels"]) == prompt_length + 1
    assert cut["labels"][-1] != lora.IGNORE                                            # one answer token is left


def test_collate_pads_to_the_longest_example_and_the_loss_ignores_the_padding():
    batch = [
        {"input_ids": [5, 6, 7], "labels": [-100, 6, 7]},
        {"input_ids": [8, 9], "labels": [-100, 9]},
    ]
    out = lora.collate(batch, pad_id=0)
    assert out["input_ids"].tolist() == [[5, 6, 7], [8, 9, 0]]
    assert out["attention_mask"].tolist() == [[1, 1, 1], [1, 1, 0]]
    assert out["labels"].tolist() == [[-100, 6, 7], [-100, 9, -100]]


def test_supervised_tokens_skip_the_first_position():
    labels = torch.tensor([[-100, -100, 5, 6], [7, -100, 8, -100]])
    assert lora.supervised_tokens(labels) == 3


def test_a_tokenizer_without_a_padding_token_borrows_the_end_token(tiny_base_model_without_pad):
    tokenizer = lora.load_tokenizer(tiny_base_model_without_pad)
    assert tokenizer.pad_token_id == tokenizer.eos_token_id


def test_train_learns_and_reports_every_epoch(tiny_base_model):
    seen = []
    result = lora.train(
        ROWS, epochs=25, lr=0.02, rank=8, base_model=tiny_base_model,
        on_epoch=lambda epoch, loss: seen.append(epoch),
    )
    assert seen == list(range(1, 26))
    assert len(result.losses) == 25
    assert result.losses[-1] < result.losses[0] - 0.2
    assert result.val_loss is not None and result.val_loss > 0       # 12 rows: one is held out
    assert result.seconds > 0


def test_only_the_adapter_is_trained(tiny_base_model):
    result = lora.train(ROWS[:3], epochs=1, lr=0.01, rank=4, base_model=tiny_base_model)
    trained = [name for name, p in result.model.named_parameters() if p.requires_grad]
    assert trained and all("lora_" in name for name in trained)
    assert 0 < result.trainable_params < result.total_params


def test_every_step_clears_the_old_gradients_first(tiny_base_model, monkeypatch):
    """Without zero_grad, PyTorch ADDS every new gradient to the old ones (Lesson 12's gotcha)."""
    calls = []

    class Spy(torch.optim.AdamW):
        def zero_grad(self, *args, **kwargs):
            calls.append("zero_grad")
            super().zero_grad(*args, **kwargs)

        def step(self, *args, **kwargs):
            calls.append("step")
            super().step(*args, **kwargs)

    monkeypatch.setattr(torch.optim, "AdamW", Spy)
    lora.train(ROWS[:3], epochs=2, lr=0.01, rank=4, base_model=tiny_base_model)
    assert len(calls) >= 2
    assert calls == ["zero_grad", "step"] * (len(calls) // 2)


def test_gradients_are_clipped_before_every_step(tiny_base_model, monkeypatch):
    clipped = []
    real = torch.nn.utils.clip_grad_norm_

    def spy(parameters, max_norm, *args, **kwargs):
        clipped.append(max_norm)
        return real(parameters, max_norm, *args, **kwargs)

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", spy)
    lora.train(ROWS[:3], epochs=3, lr=0.01, rank=4, base_model=tiny_base_model)
    assert clipped == [1.0] * 3                  # 3 rows fit in one batch: one step per epoch


def test_training_is_reproducible_with_the_same_seed(tiny_base_model):
    first = lora.train(ROWS, epochs=3, lr=0.01, rank=4, base_model=tiny_base_model, seed=3)
    second = lora.train(ROWS, epochs=3, lr=0.01, rank=4, base_model=tiny_base_model, seed=3)
    assert first.losses == pytest.approx(second.losses)


def test_train_rejects_empty_and_oversized_datasets(tiny_base_model, monkeypatch):
    with pytest.raises(TrainingError, match="no rows"):
        lora.train([], epochs=1, lr=0.01, rank=4, base_model=tiny_base_model)
    monkeypatch.setattr(lora, "MAX_ROWS", 2)
    with pytest.raises(TrainingError, match="accepts up to 2"):
        lora.train(ROWS, epochs=1, lr=0.01, rank=4, base_model=tiny_base_model)


def test_train_rejects_a_dataset_where_no_answer_fits(tiny_base_model, monkeypatch):
    monkeypatch.setattr(lora, "MAX_LENGTH", 3)
    with pytest.raises(TrainingError, match="room left"):
        lora.train(ROWS[:3], epochs=1, lr=0.01, rank=4, base_model=tiny_base_model)


def test_save_and_load_give_back_the_same_adapter(tiny_base_model, tmp_path):
    result = lora.train(ROWS, epochs=3, lr=0.01, rank=4, base_model=tiny_base_model)
    lora.save(tmp_path / "adapter", result)
    assert (tmp_path / "adapter" / "adapter_config.json").exists()
    model, tokenizer = lora.load(str(tmp_path / "adapter"), tiny_base_model)
    x = torch.tensor([tokenizer("Q: hi\nA:", add_special_tokens=False)["input_ids"]])
    result.model.eval()
    with torch.no_grad():
        assert torch.allclose(model(x).logits, result.model(x).logits, atol=1e-5)
    lora.load.cache_clear()


def test_generation_is_reproducible_and_the_adapter_changes_it(tiny_base_model, tmp_path):
    result = lora.train(ROWS, epochs=25, lr=0.02, rank=8, base_model=tiny_base_model)
    lora.save(tmp_path / "adapter", result)
    model, tokenizer = lora.load(str(tmp_path / "adapter"), tiny_base_model)
    tuned = lora.generate(model, tokenizer, "hi", temperature=1.0, seed=7)
    assert tuned == lora.generate(model, tokenizer, "hi", temperature=1.0, seed=7)
    assert tuned != lora.generate(model, tokenizer, "hi", temperature=1.0, seed=8)
    assert tuned != lora.generate(model, tokenizer, "hi", temperature=1.0, seed=7, use_adapter=False)
    lora.load.cache_clear()


def test_generate_cuts_the_answer_at_the_next_question(tiny_base_model):
    tokenizer = lora.load_tokenizer(tiny_base_model)
    model = StubModel(tokenizer, " 45 days.\nQ: and the next one?\nA: no")
    assert lora.generate(model, tokenizer, "refund?", temperature=0.5) == "45 days."


def test_generate_keeps_at_most_max_new_chars(tiny_base_model):
    tokenizer = lora.load_tokenizer(tiny_base_model)
    model = StubModel(tokenizer, " 45 days of refunds")
    assert lora.generate(model, tokenizer, "refund?", max_new_chars=7) == "45 days"
    assert model.max_new_tokens == 7
    lora.generate(model, tokenizer, "refund?", max_new_chars=1000)
    assert model.max_new_tokens == lora.MAX_NEW_TOKENS


def test_generate_switches_the_adapter_off_only_when_asked(tiny_base_model):
    tokenizer = lora.load_tokenizer(tiny_base_model)
    model = StubModel(tokenizer, " ok")
    lora.generate(model, tokenizer, "hi", use_adapter=True)
    assert model.disabled_calls == 0
    lora.generate(model, tokenizer, "hi", use_adapter=False)
    assert model.disabled_calls == 1


def test_generate_passes_the_sampling_settings_to_the_model(tiny_base_model):
    tokenizer = lora.load_tokenizer(tiny_base_model)
    model = StubModel(tokenizer, " ok")
    lora.generate(model, tokenizer, "hi", temperature=0.3)
    assert model.kwargs["temperature"] == 0.3
    assert model.kwargs["do_sample"] is True
    assert model.kwargs["eos_token_id"] == tokenizer.eos_token_id      # stop at the end token the model was trained to write
    assert model.kwargs["pad_token_id"] == tokenizer.pad_token_id


def test_generate_rejects_a_temperature_of_zero(tiny_base_model):
    tokenizer = lora.load_tokenizer(tiny_base_model)
    with pytest.raises(ValueError):
        lora.generate(StubModel(tokenizer, " ok"), tokenizer, "hi", temperature=0)
