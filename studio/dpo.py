"""The DPO backend: teach a model which of two answers you prefer (Direct Preference Optimization).

A preference row is a prompt with two answers: the one you want ("chosen") and one you don't
("rejected"). DPO raises the chosen answer's probability against the rejected one's, each measured
against a frozen copy of the starting model (the reference), so the model moves only where the
pairs ask it to:

    loss = -log sigmoid(beta * ((policy_chosen - ref_chosen) - (policy_rejected - ref_rejected)))

where each term is the log-probability of a whole answer. beta sets how strongly the reference
holds the model back: small beta lets it move further. There is no reward model and no sampling,
just two forward passes per pair, which is why DPO fits on a laptop.

DPO only asks for the chosen answer to beat the rejected one, and it often gets there by pushing
both down: the model can then wander off and answer with neither. alpha adds the chosen answer's own
next-token loss (RPO: Liu et al. 2024, Pang et al. 2024; Llama 3 adds it too, and TRL added it as
rpo_alpha), which keeps the chosen answer the one the model actually writes. alpha=0 is plain DPO.

DPO polishes a model that already does the task, so a job usually starts from a finished LoRA job:
that adapter is merged into the base model, and a new LoRA adapter on top learns the preferences.
The reference is the same model with the new adapter switched off, so only one copy is in memory.
Training, saving and generating work like studio/lora.py.
"""
import time
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import torch
import torch.nn.functional as F

from studio import lora
from studio.trainer import TrainingError, split_rows

MAX_ROWS = 500           # pairs: each is two answers through the model, twice the work of a LoRA row
BATCH_SIZE = 4           # pairs per step: 8 answers through the model
DEFAULT_BETA = 0.1
DEFAULT_ALPHA = 1.0      # weight of the chosen answers' own loss (RPO); 0 is plain DPO


# ---------------------------------------------------------------- pairs to tokens

def build_pairs(tokenizer, rows: list[dict], max_length: int = lora.MAX_LENGTH) -> list[dict]:
    """Two examples per row, built like LoRA's: the prompt followed by the chosen answer, and the
    prompt followed by the rejected one, each with the prompt masked in its labels so that only the
    answers count. A row whose answers don't fit in max_length tokens is skipped."""
    pairs = []
    for row in rows:
        chosen = lora.build_examples(tokenizer, [{"prompt": row["prompt"], "response": row["chosen"]}], max_length)
        rejected = lora.build_examples(tokenizer, [{"prompt": row["prompt"], "response": row["rejected"]}], max_length)
        if chosen and rejected:
            pairs.append({"chosen": chosen[0], "rejected": rejected[0]})
    return pairs


def collate_pairs(batch: list[dict], pad_id: int) -> dict:
    """One padded batch with every chosen answer first, then every rejected one: one forward pass
    scores both halves of every pair."""
    return lora.collate([pair["chosen"] for pair in batch] + [pair["rejected"] for pair in batch], pad_id)


def answer_logprobs(model, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """The log-probability of each row's answer (the sum over its answer tokens), and how many
    tokens that answer has. Position i predicts token i+1, so the labels are shifted by one."""
    logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits[:, :-1].float()
    labels = batch["labels"][:, 1:]
    mask = labels != lora.IGNORE
    picked = torch.gather(F.log_softmax(logits, dim=-1), 2, labels.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    return (picked * mask).sum(dim=1), mask.sum(dim=1)


def dpo_loss(policy_chosen, policy_rejected, ref_chosen, ref_rejected, beta: float):
    """DPO's loss for a batch of pairs, and each answer's implicit reward: how much more likely the
    model has made it than the reference, times beta. Training pushes the chosen rewards above the
    rejected ones."""
    chosen_rewards = beta * (policy_chosen - ref_chosen)
    rejected_rewards = beta * (policy_rejected - ref_rejected)
    loss = -F.logsigmoid(chosen_rewards - rejected_rewards).mean()
    return loss, chosen_rewards, rejected_rewards


def chosen_nll(policy_chosen, chosen_lengths) -> torch.Tensor:
    """The chosen answers' own loss: minus their log-probability per token, averaged over the batch.
    It is LoRA's training loss on the chosen answers."""
    return -(policy_chosen / chosen_lengths.clamp(min=1)).mean()


# ------------------------------------------------------------- the starting model

def load_start(base_model: str, start_adapter: str | None, device: torch.device):
    """The model DPO starts from, and its reference: the base model, with a finished LoRA job's
    adapter merged into its weights when there is one."""
    from peft import PeftModel

    model = lora.load_base(base_model, device)
    if start_adapter is not None:
        model = PeftModel.from_pretrained(model, start_adapter).merge_and_unload()
    return model


# ------------------------------------------------------------- training and evaluation

@dataclass
class DpoResult:
    model: object                  # the start model with the DPO adapter on top
    tokenizer: object
    losses: list[float]            # average loss of each epoch: DPO's (it starts at log 2 = 0.693), plus alpha times the chosen answers' own
    val_loss: float | None         # on pairs it never trained on, or None for datasets too small to split
    reward_accuracy: float         # share of those pairs where the chosen answer's reward beats the rejected one's
    reward_margin: float           # average chosen reward minus rejected reward
    prefers_before: float          # share of pairs where the start model finds the chosen answer more likely
    prefers_after: float           # ...and the tuned model (per token, so length doesn't decide)
    chosen_before: float           # the chosen answers' log-probability per token with the start model
    chosen_after: float            # ...and with the tuned model
    rejected_before: float         # the same for the rejected answers
    rejected_after: float
    measured_on: str               # "validation" or "training": which pairs the eight numbers above come from
    seconds: float
    trainable_params: int
    total_params: int


@torch.no_grad()
def score_pairs(model, tokenizer, pairs: list[dict], device: torch.device, use_adapter: bool = True):
    """Per pair: the answers' log-probabilities and lengths, chosen and rejected."""
    model.eval()
    out = []
    for start in range(0, len(pairs), lora.EVAL_BATCH_SIZE):
        chunk = pairs[start:start + lora.EVAL_BATCH_SIZE]
        batch = {k: v.to(device) for k, v in collate_pairs(chunk, tokenizer.pad_token_id).items()}
        with nullcontext() if use_adapter else model.disable_adapter():
            logps, lengths = answer_logprobs(model, batch)
        n = len(chunk)
        out += [(logps[i].item(), logps[n + i].item(), lengths[i].item(), lengths[n + i].item()) for i in range(n)]
    model.train()
    return out


def prefers_chosen(scores) -> float:
    """Share of pairs where the chosen answer has the higher average log-probability per token."""
    if not scores:
        return 0.0
    return sum(c / max(nc, 1) > r / max(nr, 1) for c, r, nc, nr in scores) / len(scores)


def per_token(scores) -> tuple[float, float]:
    """The chosen answers' and the rejected answers' log-probability per token, averaged over the pairs.
    DPO should push the rejected one down; if the chosen one falls too, the model is moving away from both."""
    if not scores:
        return 0.0, 0.0
    chosen = sum(c / max(nc, 1) for c, _, nc, _ in scores) / len(scores)
    rejected = sum(r / max(nr, 1) for _, r, _, nr in scores) / len(scores)
    return chosen, rejected


def train(
    rows: list[dict],
    epochs: int,
    lr: float,
    rank: int,
    base_model: str,
    beta: float = DEFAULT_BETA,
    alpha: float = DEFAULT_ALPHA,
    start_adapter: str | None = None,
    seed: int = 0,
    on_epoch: Callable[[int, float], None] | None = None,
) -> DpoResult:
    from peft import LoraConfig, get_peft_model

    if not rows:
        raise TrainingError("the dataset has no rows")
    if len(rows) > MAX_ROWS:
        raise TrainingError(f"the dataset has {len(rows):,} pairs; the built-in DPO trainer accepts up to {MAX_ROWS:,}")

    device = lora.pick_device()
    torch.manual_seed(seed)
    tokenizer = lora.load_tokenizer(base_model)
    train_rows, val_rows = split_rows(rows, seed)
    pairs = build_pairs(tokenizer, train_rows, lora.MAX_LENGTH)
    val_pairs = build_pairs(tokenizer, val_rows, lora.MAX_LENGTH)
    if not pairs:
        raise TrainingError(f"no pair fits in {lora.MAX_LENGTH} tokens with room left for its answers")

    # No dropout: at the start the tuned model and its reference must give the same numbers
    config = LoraConfig(r=rank, lora_alpha=2 * rank, lora_dropout=0.0, target_modules="all-linear", task_type="CAUSAL_LM")
    model = get_peft_model(load_start(base_model, start_adapter, device), config)
    trainable = [p for p in model.parameters() if p.requires_grad]

    # The reference never changes, so its log-probabilities are worked out once, before training
    reference = score_pairs(model, tokenizer, pairs, device, use_adapter=False)
    ref = torch.tensor([[c, r] for c, r, _, _ in reference], dtype=torch.float32)

    optimizer = torch.optim.AdamW(trainable, lr=lr)
    generator = torch.Generator().manual_seed(seed)
    started = time.perf_counter()
    model.train()
    losses = []
    for epoch in range(1, epochs + 1):
        total, count = 0.0, 0
        for chunk in torch.randperm(len(pairs), generator=generator).split(BATCH_SIZE):
            batch = {k: v.to(device) for k, v in collate_pairs([pairs[i] for i in chunk], tokenizer.pad_token_id).items()}
            logps, lengths = answer_logprobs(model, batch)
            n = len(chunk)
            ref_chosen, ref_rejected = ref[chunk, 0].to(device), ref[chunk, 1].to(device)
            loss, _, _ = dpo_loss(logps[:n], logps[n:], ref_chosen, ref_rejected, beta)
            if alpha:
                loss = loss + alpha * chosen_nll(logps[:n], lengths[:n])
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            total += loss.item() * n
            count += n
        losses.append(total / count)
        if on_epoch is not None:
            on_epoch(epoch, losses[-1])
    seconds = time.perf_counter() - started

    measured = val_pairs if val_pairs else pairs
    before = score_pairs(model, tokenizer, measured, device, use_adapter=False)
    after = score_pairs(model, tokenizer, measured, device, use_adapter=True)
    b = torch.tensor([[c, r] for c, r, _, _ in before])
    a = torch.tensor([[c, r] for c, r, _, _ in after])
    val_loss, chosen_rewards, rejected_rewards = dpo_loss(a[:, 0], a[:, 1], b[:, 0], b[:, 1], beta)
    chosen_before, rejected_before = per_token(before)
    chosen_after, rejected_after = per_token(after)
    return DpoResult(
        model=model,
        tokenizer=tokenizer,
        losses=losses,
        val_loss=val_loss.item() if val_pairs else None,
        reward_accuracy=(chosen_rewards > rejected_rewards).float().mean().item(),
        reward_margin=(chosen_rewards - rejected_rewards).mean().item(),
        prefers_before=prefers_chosen(before),
        prefers_after=prefers_chosen(after),
        chosen_before=chosen_before,
        chosen_after=chosen_after,
        rejected_before=rejected_before,
        rejected_after=rejected_after,
        measured_on="validation" if val_pairs else "training",
        seconds=seconds,
        trainable_params=sum(p.numel() for p in trainable),
        total_params=sum(p.numel() for p in model.parameters()),
    )


# ------------------------------------------------------------------ saving and loading

def save(path: Path, result: DpoResult) -> None:
    """Only the DPO adapter is saved. The adapter it started from stays in its own job's folder."""
    result.model.save_pretrained(path)


@lru_cache(maxsize=2)
def load(adapter_dir: str, base_model: str, start_adapter: str | None = None):
    """The start model with the DPO adapter on top, ready for lora.generate(). With use_adapter=False,
    generate() answers with the start model: the "before" of a before/after comparison."""
    from peft import PeftModel

    tokenizer = lora.load_tokenizer(base_model)
    model = PeftModel.from_pretrained(load_start(base_model, start_adapter, lora.pick_device()), adapter_dir)
    model.eval()
    return model, tokenizer
