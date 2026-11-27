import pytest
import torch

from studio import trainer
from studio.trainer import CharModel, TrainingError

ROWS = [{"prompt": "2+2?", "response": "4"}, {"prompt": "Capital of France?", "response": "Paris"}]


@pytest.fixture(scope="module")
def memorised():
    """A model trained until it has memorised one question and answer."""
    rows = [{"prompt": "hi", "response": "hello"}] * 30
    return trainer.train(rows, epochs=60, lr=0.01)


def test_rows_to_text_formats_every_row_as_a_question_and_answer():
    assert trainer.rows_to_text(ROWS) == "Q: 2+2?\nA: 4\n\nQ: Capital of France?\nA: Paris\n\n"


def test_vocab_is_sorted_and_always_contains_the_pad_character():
    assert trainer.build_vocab("ba") == {"\n": 0, "a": 1, "b": 2}


def test_encode_sends_unknown_characters_to_a_space():
    stoi = trainer.build_vocab("a b\n")
    assert trainer.encode("a?b", stoi) == [stoi["a"], stoi[" "], stoi["b"]]


def test_build_windows_slides_over_the_text_with_padding():
    X, Y = trainer.build_windows([1, 2, 3], pad_id=0, context_length=2)
    assert X.tolist() == [[0, 0], [0, 1], [1, 2]]
    assert Y.tolist() == [1, 2, 3]
    assert X.dtype == Y.dtype == torch.long


def test_char_model_shapes_and_parameter_count():
    model = CharModel(vocab_size=10, context_length=4, embed_dim=8, hidden=32)
    logits = model(torch.randint(0, 10, (5, 4)))
    assert logits.shape == (5, 10)
    assert sum(p.numel() for p in model.parameters()) == 10 * 8 + (4 * 8 * 32 + 32) + (32 * 10 + 10)


def test_split_rows_keeps_small_datasets_whole_and_holds_out_a_tenth_of_big_ones():
    small = [{"prompt": str(i), "response": "x"} for i in range(9)]
    assert trainer.split_rows(small) == (small, [])
    big = [{"prompt": str(i), "response": "x"} for i in range(50)]
    train_rows, val_rows = trainer.split_rows(big)
    assert (len(train_rows), len(val_rows)) == (45, 5)
    assert sorted(r["prompt"] for r in train_rows + val_rows) == sorted(r["prompt"] for r in big)


def test_train_lowers_the_loss_and_reports_every_epoch():
    seen = []
    result = trainer.train(ROWS * 3, epochs=8, lr=0.01, on_epoch=lambda epoch, loss: seen.append(epoch))
    assert len(result.losses) == 8
    assert result.losses[-1] < result.losses[0]
    assert seen == list(range(1, 9))
    assert result.seconds > 0
    assert result.val_loss is None                  # 6 rows: too small to hold any out


def test_every_step_clears_the_old_gradients_first(monkeypatch):
    """Without zero_grad, PyTorch ADDS every new gradient to the old ones (Lesson 12's gotcha)."""
    calls = []

    class Spy(torch.optim.Adam):
        def zero_grad(self, *args, **kwargs):
            calls.append("zero_grad")
            super().zero_grad(*args, **kwargs)

        def step(self, *args, **kwargs):
            calls.append("step")
            super().step(*args, **kwargs)

    monkeypatch.setattr(torch.optim, "Adam", Spy)
    trainer.train(ROWS * 3, epochs=2, lr=0.01)
    assert len(calls) >= 2
    assert calls == ["zero_grad", "step"] * (len(calls) // 2)


def test_train_measures_validation_loss_on_big_enough_datasets():
    rows = [{"prompt": f"question {i}", "response": f"answer {i}"} for i in range(20)]
    result = trainer.train(rows, epochs=3, lr=0.01)
    assert result.val_loss is not None and result.val_loss > 0


def test_training_is_reproducible_with_the_same_seed():
    first = trainer.train(ROWS * 3, epochs=4, lr=0.01, seed=3)
    second = trainer.train(ROWS * 3, epochs=4, lr=0.01, seed=3)
    assert first.losses == pytest.approx(second.losses)


def test_train_rejects_empty_and_oversized_datasets(monkeypatch):
    with pytest.raises(TrainingError, match="no rows"):
        trainer.train([], epochs=1, lr=0.01)
    monkeypatch.setattr(trainer, "MAX_CHARS", 10)
    with pytest.raises(TrainingError, match="accepts up to 10"):
        trainer.train(ROWS, epochs=1, lr=0.01)


def test_save_and_load_give_back_the_same_model(tmp_path):
    result = trainer.train(ROWS * 3, epochs=2, lr=0.01)
    path = tmp_path / "model.pt"
    trainer.save_model(path, result)
    model, stoi = trainer.load_model(path)
    assert stoi == result.stoi
    x = torch.randint(0, len(stoi), (3, model.context_length))
    result.model.eval()
    assert torch.allclose(model(x), result.model(x))


def test_a_trained_model_answers_the_prompt_it_learned(memorised):
    answer = trainer.generate(memorised.model, memorised.stoi, "hi", temperature=0.1, seed=0)
    assert answer == "hello"


def test_generation_is_reproducible_with_a_seed(memorised):
    first = trainer.generate(memorised.model, memorised.stoi, "hi", temperature=1.0, seed=7)
    second = trainer.generate(memorised.model, memorised.stoi, "hi", temperature=1.0, seed=7)
    assert first == second


def test_generation_stops_after_max_new_chars(memorised):
    # four characters: the space after "A:", then h, e, l
    answer = trainer.generate(memorised.model, memorised.stoi, "hi", max_new_chars=4, temperature=0.1, seed=0)
    assert answer == "hel"


def test_generate_handles_characters_the_model_never_saw(memorised):
    answer = trainer.generate(memorised.model, memorised.stoi, "h\u00e9llo \U0001F642", max_new_chars=5, seed=0)
    assert isinstance(answer, str)


class FavoriteB(torch.nn.Module):
    """A fake model that mildly prefers the character 'b' whatever it is shown."""

    context_length = 4

    def forward(self, x):
        logits = torch.zeros(x.shape[0], 6)
        logits[:, 3] = 2.0                         # id 3 is "b"
        return logits


FAKE_STOI = {"\n": 0, " ": 1, "a": 2, "b": 3, "c": 4, "d": 5}


def sample(temperature, seed, length=20):
    return trainer.generate(FavoriteB(), FAKE_STOI, "a", max_new_chars=length, temperature=temperature, seed=seed)


def test_a_low_temperature_always_picks_the_favorite_and_a_high_one_does_not():
    assert sample(temperature=0.05, seed=1, length=10) == "b" * 10
    assert len({sample(temperature=100, seed=seed, length=5) for seed in range(10)}) > 1


def test_the_seed_makes_sampling_repeatable():
    assert sample(temperature=100, seed=5) == sample(temperature=100, seed=5)
    assert sample(temperature=100, seed=5) != sample(temperature=100, seed=6)


def test_generate_rejects_a_temperature_of_zero(memorised):
    with pytest.raises(ValueError):
        trainer.generate(memorised.model, memorised.stoi, "hi", temperature=0)
