import math

import pytest
import torch

from studio import dpo, lora
from studio.trainer import TrainingError

PAIRS = [
    {"prompt": "What is the refund window?", "chosen": "45 days.", "rejected": "10 days."},
    {"prompt": "How much is the Team plan?", "chosen": "49 dollars a month.", "rejected": "I don't know."},
    {"prompt": "When is support open?", "chosen": "Monday to Friday, 9am to 5pm UTC.", "rejected": "Always."},
]
SFT_ROWS = [{"prompt": p["prompt"], "response": p["chosen"]} for p in PAIRS]


def test_build_pairs_masks_the_question_in_both_answers(tiny_base_model):
    tokenizer = lora.load_tokenizer(tiny_base_model)
    pairs = dpo.build_pairs(tokenizer, PAIRS)
    assert len(pairs) == 3
    for row, pair in zip(PAIRS, pairs):
        prompt_len = len(tokenizer(lora.prompt_text(row["prompt"]), add_special_tokens=False)["input_ids"])
        for side in ("chosen", "rejected"):
            example = pair[side]
            assert example["labels"][:prompt_len] == [lora.IGNORE] * prompt_len
            assert example["labels"][prompt_len:] == example["input_ids"][prompt_len:]
            assert example["input_ids"][-1] == tokenizer.eos_token_id
        assert pair["chosen"]["input_ids"][:prompt_len] == pair["rejected"]["input_ids"][:prompt_len]
        assert pair["chosen"]["input_ids"] != pair["rejected"]["input_ids"]


def test_build_pairs_skips_a_pair_with_an_answer_cut_away(tiny_base_model):
    tokenizer = lora.load_tokenizer(tiny_base_model)
    prompt_len = len(tokenizer(lora.prompt_text(PAIRS[0]["prompt"]), add_special_tokens=False)["input_ids"])
    assert dpo.build_pairs(tokenizer, PAIRS[:1], max_length=prompt_len) == []
    assert len(dpo.build_pairs(tokenizer, PAIRS[:1], max_length=prompt_len + 1)) == 1


def test_collate_pairs_puts_every_chosen_answer_first():
    pairs = [
        {"chosen": {"input_ids": [1, 2], "labels": [-100, 2]}, "rejected": {"input_ids": [1, 3, 4], "labels": [-100, 3, 4]}},
        {"chosen": {"input_ids": [5], "labels": [5]}, "rejected": {"input_ids": [6, 7], "labels": [-100, 7]}},
    ]
    batch = dpo.collate_pairs(pairs, pad_id=0)
    assert batch["input_ids"].tolist() == [[1, 2, 0], [5, 0, 0], [1, 3, 4], [6, 7, 0]]
    assert batch["labels"].tolist() == [[-100, 2, -100], [5, -100, -100], [-100, 3, 4], [-100, 7, -100]]


def test_answer_logprobs_adds_up_the_answer_tokens_only(tiny_base_model):
    tokenizer = lora.load_tokenizer(tiny_base_model)
    model = lora.load_base(tiny_base_model, torch.device("cpu"))
    pair = dpo.build_pairs(tokenizer, PAIRS[:1])[0]
    batch = dpo.collate_pairs([pair], tokenizer.pad_token_id)
    logps, lengths = dpo.answer_logprobs(model, batch)
    for row, side in enumerate(("chosen", "rejected")):
        ids, labels = pair[side]["input_ids"], pair[side]["labels"]
        with torch.no_grad():
            logits = model(input_ids=torch.tensor([ids])).logits[0]
        expected = sum(torch.log_softmax(logits[i - 1], -1)[ids[i]].item() for i in range(1, len(ids)) if labels[i] != lora.IGNORE)
        assert logps[row].item() == pytest.approx(expected, abs=1e-4)
        assert lengths[row].item() == sum(label != lora.IGNORE for label in labels[1:])


def test_dpo_loss_is_log_2_when_the_model_equals_its_reference():
    same = torch.tensor([-3.0, -7.5])
    loss, chosen, rejected = dpo.dpo_loss(same, same - 1, same, same - 1, beta=0.1)
    assert loss.item() == pytest.approx(math.log(2))
    assert chosen.tolist() == [0.0, 0.0] and rejected.tolist() == [0.0, 0.0]


def test_dpo_loss_matches_its_formula():
    pc, pr, rc, rr = torch.tensor([-2.0, -4.0]), torch.tensor([-6.0, -1.0]), torch.tensor([-3.0, -3.5]), torch.tensor([-5.0, -2.0])
    loss, chosen, rejected = dpo.dpo_loss(pc, pr, rc, rr, beta=0.5)
    margins = 0.5 * ((pc - rc) - (pr - rr))
    assert loss.item() == pytest.approx(-torch.nn.functional.logsigmoid(margins).mean().item())
    assert (chosen - rejected).tolist() == pytest.approx(margins.tolist())


def test_chosen_nll_is_minus_the_log_probability_per_token():
    nll = dpo.chosen_nll(torch.tensor([-4.0, -9.0]), torch.tensor([2, 3]))
    assert nll.item() == pytest.approx((2.0 + 3.0) / 2)


def test_per_token_averages_each_pairs_log_probability_per_token():
    scores = [(-4.0, -9.0, 2, 3), (-2.0, -6.0, 1, 2)]              # chosen, rejected, their lengths
    assert dpo.per_token(scores) == pytest.approx((-2.0, -3.0))
    assert dpo.per_token([]) == (0.0, 0.0)


def test_plain_dpo_starts_at_log_2_and_learns(tiny_base_model):
    losses = []
    result = dpo.train(PAIRS, epochs=25, lr=0.01, rank=4, base_model=tiny_base_model, alpha=0,
                       on_epoch=lambda epoch, loss: losses.append(loss))
    assert losses[0] == pytest.approx(math.log(2), abs=1e-4)      # one batch, before the first update
    assert result.losses == losses and losses[-1] < losses[0] - 0.2
    assert result.measured_on == "training" and result.val_loss is None    # 3 pairs: too few to split
    assert result.reward_accuracy == 1.0 and result.reward_margin > 0
    assert result.prefers_before < result.prefers_after == 1.0     # the tuned model prefers every chosen answer
    assert result.rejected_after < result.rejected_before           # the rejected answers were pushed down...
    assert result.chosen_after - result.rejected_after > result.chosen_before - result.rejected_before + 0.5   # ...the gap grew
    assert 0 < result.trainable_params < result.total_params


def test_alpha_keeps_the_chosen_answers_more_likely_than_plain_dpo(tiny_base_model):
    plain = dpo.train(PAIRS, epochs=25, lr=0.01, rank=4, base_model=tiny_base_model, alpha=0)
    mixed = dpo.train(PAIRS, epochs=25, lr=0.01, rank=4, base_model=tiny_base_model, alpha=1.0)
    assert mixed.chosen_before == plain.chosen_before               # the same start model
    assert mixed.chosen_after > plain.chosen_after


def test_alpha_adds_the_chosen_answers_own_loss(tiny_base_model):
    plain = dpo.train(PAIRS, epochs=1, lr=0.01, rank=4, base_model=tiny_base_model, alpha=0)
    mixed = dpo.train(PAIRS, epochs=1, lr=0.01, rank=4, base_model=tiny_base_model, alpha=2.0)
    tokenizer = lora.load_tokenizer(tiny_base_model)
    scores = dpo.score_pairs(mixed.model, tokenizer, dpo.build_pairs(tokenizer, PAIRS), torch.device("cpu"), use_adapter=False)
    nll = sum(-c / nc for c, _, nc, _ in scores) / len(scores)       # at the start, before any update
    assert mixed.losses[0] == pytest.approx(plain.losses[0] + 2.0 * nll, abs=1e-3)


def test_a_validation_split_is_measured_when_there_are_enough_pairs(tiny_base_model):
    rows = [{"prompt": f"Question {i}?", "chosen": f"Answer {i}.", "rejected": "No idea."} for i in range(12)]
    result = dpo.train(rows, epochs=2, lr=0.005, rank=4, base_model=tiny_base_model)
    assert result.measured_on == "validation" and result.val_loss is not None


def test_the_reference_is_the_lora_job_it_started_from(tiny_base_model, tmp_path):
    sft = lora.train(SFT_ROWS, epochs=10, lr=0.01, rank=4, base_model=tiny_base_model)
    lora.save(tmp_path / "sft", sft)
    result = dpo.train(PAIRS, epochs=5, lr=0.01, rank=4, base_model=tiny_base_model, start_adapter=str(tmp_path / "sft"))
    tokenizer = lora.load_tokenizer(tiny_base_model)
    pairs = dpo.build_pairs(tokenizer, PAIRS)
    off = dpo.score_pairs(result.model, tokenizer, pairs, torch.device("cpu"), use_adapter=False)
    sft_model, _ = lora.load(str(tmp_path / "sft"), tiny_base_model)
    start = dpo.score_pairs(sft_model, tokenizer, pairs, torch.device("cpu"))
    for a, b in zip(off, start):
        assert a[:2] == pytest.approx(b[:2], abs=1e-3)               # the DPO adapter off: the LoRA model
    on = dpo.score_pairs(result.model, tokenizer, pairs, torch.device("cpu"), use_adapter=True)
    assert any(abs(a[0] - b[0]) > 1e-3 for a, b in zip(on, off))   # on: something changed
    lora.load.cache_clear()


def test_save_and_load_give_back_the_same_model(tiny_base_model, tmp_path):
    sft = lora.train(SFT_ROWS, epochs=10, lr=0.01, rank=4, base_model=tiny_base_model)
    lora.save(tmp_path / "sft", sft)
    result = dpo.train(PAIRS, epochs=5, lr=0.01, rank=4, base_model=tiny_base_model, start_adapter=str(tmp_path / "sft"))
    dpo.save(tmp_path / "dpo", result)
    assert (tmp_path / "dpo" / "adapter_config.json").exists()
    model, tokenizer = dpo.load(str(tmp_path / "dpo"), tiny_base_model, str(tmp_path / "sft"))
    for use_adapter in (True, False):
        here = lora.generate(result.model, result.tokenizer, "What is the refund window?", use_adapter=use_adapter, greedy=True)
        there = lora.generate(model, tokenizer, "What is the refund window?", use_adapter=use_adapter, greedy=True)
        assert here == there
    sft_model, _ = lora.load(str(tmp_path / "sft"), tiny_base_model)
    assert lora.generate(model, tokenizer, "When is support open?", use_adapter=False, greedy=True) == \
        lora.generate(sft_model, tokenizer, "When is support open?", greedy=True)
    dpo.load.cache_clear()
    lora.load.cache_clear()


def test_training_is_reproducible_with_the_same_seed(tiny_base_model):
    first = dpo.train(PAIRS, epochs=3, lr=0.01, rank=4, base_model=tiny_base_model, seed=7)
    second = dpo.train(PAIRS, epochs=3, lr=0.01, rank=4, base_model=tiny_base_model, seed=7)
    assert first.losses == second.losses


def test_train_rejects_empty_oversized_and_unfittable_datasets(tiny_base_model, monkeypatch):
    with pytest.raises(TrainingError, match="no rows"):
        dpo.train([], epochs=1, lr=0.01, rank=4, base_model=tiny_base_model)
    monkeypatch.setattr(dpo, "MAX_ROWS", 2)
    with pytest.raises(TrainingError, match="up to 2"):
        dpo.train(PAIRS, epochs=1, lr=0.01, rank=4, base_model=tiny_base_model)
    monkeypatch.setattr(dpo, "MAX_ROWS", 500)
    monkeypatch.setattr(lora, "MAX_LENGTH", 3)
    with pytest.raises(TrainingError, match="no pair fits"):
        dpo.train(PAIRS, epochs=1, lr=0.01, rank=4, base_model=tiny_base_model)
