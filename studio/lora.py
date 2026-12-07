"""The LoRA backend: fine-tune a small open model from the Hugging Face Hub with LoRA.

LoRA freezes the base model and trains two small matrices next to each of its linear layers, so
only about 1% of the parameters change and the result is a tiny "adapter" file. The base model
is downloaded once (about 270 MB for the default) and cached by Hugging Face.

Same shape as trainer.py: train() returns a result, save() and load() keep it, generate() uses it.
transformers and peft are imported inside the functions: the server starts faster, and the
character model never needs them.
"""
import os
import time
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass
from functools import lru_cache, partial
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from studio.trainer import TrainingError, split_rows

BASE_MODELS = {
    "smollm2-135m": "HuggingFaceTB/SmolLM2-135M-Instruct",   # 135M parameters, about 270 MB
    "qwen2.5-0.5b": "Qwen/Qwen2.5-0.5B-Instruct",            # 494M parameters, about 1 GB
}
MAX_ROWS = 1000          # the built-in trainer runs on the CPU: bigger datasets belong on a GPU
MAX_LENGTH = 256         # tokens per example, question and answer together; longer ones are cut
BATCH_SIZE = 4
EVAL_BATCH_SIZE = 8
MAX_NEW_TOKENS = 160     # cap on the tokens one answer may use
IGNORE = -100            # a label PyTorch's loss skips: used to mask the question


def pick_device() -> torch.device:
    """The CPU unless a CUDA GPU is present. STUDIO_DEVICE=mps tries the Mac GPU."""
    wanted = os.environ.get("STUDIO_DEVICE")
    if wanted:
        return torch.device(wanted)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------- text to tokens

def load_tokenizer(base_model: str):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    if tokenizer.eos_token_id is None:
        raise TrainingError(f"{base_model} has no end-of-text token, so it cannot learn where an answer ends")
    if tokenizer.pad_token_id is None:           # many models have no padding token: reuse the end token
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def prompt_text(prompt: str) -> str:
    return f"Q: {prompt}\nA:"


def build_examples(tokenizer, rows: list[dict], max_length: int = MAX_LENGTH) -> list[dict]:
    """One example per row: question and answer as token ids, plus labels. The labels are the
    same ids, except that the question is masked, so the loss only judges the answer (and the
    end-of-text token that tells the model where to stop)."""
    examples = []
    for row in rows:
        prompt_ids = tokenizer(prompt_text(row["prompt"]), add_special_tokens=False)["input_ids"]
        answer_ids = tokenizer(f" {row['response']}", add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]
        ids = (prompt_ids + answer_ids)[:max_length]
        labels = ([IGNORE] * len(prompt_ids) + answer_ids)[:max_length]
        if any(label != IGNORE for label in labels):     # skip rows whose answer was cut away completely
            examples.append({"input_ids": ids, "labels": labels})
    return examples


def collate(batch: list[dict], pad_id: int) -> dict:
    """Pad every example to the longest one in the batch."""
    longest = max(len(item["input_ids"]) for item in batch)

    def pad(values, filler):
        return values + [filler] * (longest - len(values))

    return {
        "input_ids": torch.tensor([pad(item["input_ids"], pad_id) for item in batch]),
        "attention_mask": torch.tensor([pad([1] * len(item["input_ids"]), 0) for item in batch]),
        "labels": torch.tensor([pad(item["labels"], IGNORE) for item in batch]),
    }


def load_base(base_model: str, device: torch.device):
    from transformers import AutoModelForCausalLM

    # float32: the checkpoint is stored in bfloat16, which is slow on a CPU
    return AutoModelForCausalLM.from_pretrained(base_model).to(device=device, dtype=torch.float32)


# ------------------------------------------------------------- training and evaluation

@dataclass
class LoraResult:
    model: object                # the base model with the LoRA layers added
    tokenizer: object
    losses: list[float]          # average training loss of each epoch
    val_loss: float | None       # loss on held-out rows, or None for datasets too small to split
    seconds: float               # measured training time: the input of cost tracking
    trainable_params: int        # what LoRA trains...
    total_params: int            # ...out of everything in the model


def supervised_tokens(labels: torch.Tensor) -> int:
    """How many tokens the loss counts: the model predicts token i+1 from the tokens before it."""
    return int((labels[:, 1:] != IGNORE).sum())


@torch.no_grad()
def evaluate(model, tokenizer, rows: list[dict], device: torch.device) -> float | None:
    """Average loss per answer token on rows the model never trained on. exp(loss) is the perplexity."""
    examples = build_examples(tokenizer, rows, MAX_LENGTH)
    if not examples:
        return None
    loader = DataLoader(examples, batch_size=EVAL_BATCH_SIZE, collate_fn=partial(collate, pad_id=tokenizer.pad_token_id))
    model.eval()
    total, count = 0.0, 0
    for batch in loader:
        batch = {key: value.to(device) for key, value in batch.items()}
        tokens = supervised_tokens(batch["labels"])
        total += model(**batch).loss.item() * tokens
        count += tokens
    model.train()
    return total / count


def train(
    rows: list[dict],
    epochs: int,
    lr: float,
    rank: int,
    base_model: str,
    seed: int = 0,
    on_epoch: Callable[[int, float], None] | None = None,
) -> LoraResult:
    from peft import LoraConfig, get_peft_model

    if not rows:
        raise TrainingError("the dataset has no rows")
    if len(rows) > MAX_ROWS:
        raise TrainingError(f"the dataset has {len(rows):,} rows; the built-in LoRA trainer accepts up to {MAX_ROWS:,}")

    device = pick_device()
    torch.manual_seed(seed)                      # same seed, same adapter: results can be reproduced
    tokenizer = load_tokenizer(base_model)
    train_rows, val_rows = split_rows(rows, seed)
    examples = build_examples(tokenizer, train_rows, MAX_LENGTH)
    if not examples:
        raise TrainingError(f"no row fits in {MAX_LENGTH} tokens with room left for its answer")

    config = LoraConfig(r=rank, lora_alpha=2 * rank, lora_dropout=0.05, target_modules="all-linear", task_type="CAUSAL_LM")
    model = get_peft_model(load_base(base_model, device), config)
    trainable = [p for p in model.parameters() if p.requires_grad]
    trainable_params = sum(p.numel() for p in trainable)
    total_params = sum(p.numel() for p in model.parameters())

    loader = DataLoader(examples, batch_size=BATCH_SIZE, shuffle=True, collate_fn=partial(collate, pad_id=tokenizer.pad_token_id))
    optimizer = torch.optim.AdamW(trainable, lr=lr)

    started = time.perf_counter()
    model.train()
    losses = []
    for epoch in range(1, epochs + 1):
        total, count = 0.0, 0
        for batch in loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            loss = model(**batch).loss           # the model computes the cross-entropy of the unmasked tokens itself
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            tokens = supervised_tokens(batch["labels"])
            total += loss.item() * tokens
            count += tokens
        losses.append(total / count)
        if on_epoch is not None:
            on_epoch(epoch, losses[-1])
    seconds = time.perf_counter() - started

    val_loss = evaluate(model, tokenizer, val_rows, device) if val_rows else None
    return LoraResult(model, tokenizer, losses, val_loss, seconds, trainable_params, total_params)


# ------------------------------------------------------------------ saving and loading

def save(path: Path, result: LoraResult) -> None:
    """Only the adapter is saved: a few megabytes. The base model stays on the Hugging Face cache."""
    result.model.save_pretrained(path)


@lru_cache(maxsize=2)
def load(adapter_dir: str, base_model: str):
    """The base model with the saved adapter on top, ready for generate(). Cached: loading takes seconds."""
    from peft import PeftModel

    tokenizer = load_tokenizer(base_model)
    model = PeftModel.from_pretrained(load_base(base_model, pick_device()), adapter_dir)
    model.eval()
    return model, tokenizer


@lru_cache(maxsize=1)
def load_plain(base_model: str):
    """The base model on its own, with no adapter: for answering from documents without any fine-tuning."""
    tokenizer = load_tokenizer(base_model)
    model = load_base(base_model, pick_device())
    model.eval()
    return model, tokenizer


# -------------------------------------------------------------------------- generating

@torch.no_grad()
def generate(
    model,
    tokenizer,
    prompt: str,
    max_new_chars: int = 200,
    temperature: float = 0.8,
    seed: int | None = None,
    use_adapter: bool = True,
    greedy: bool = False,
) -> str:
    """Answer a question: the model is shown "Q: prompt" and continues after "A:"."""
    return generate_from_text(model, tokenizer, prompt_text(prompt), max_new_chars, temperature, seed, use_adapter, greedy)


@torch.no_grad()
def generate_from_text(
    model,
    tokenizer,
    text: str,
    max_new_chars: int = 200,
    temperature: float = 0.8,
    seed: int | None = None,
    use_adapter: bool = True,
    greedy: bool = False,
) -> str:
    """Continue text. With use_adapter=False the adapter is switched off, so the answer comes
    from the untouched base model: the "before" of a before/after comparison. With greedy=True
    the model always takes its most likely next token, so the answer is the same every time:
    that is what an evaluation needs."""
    if not greedy and temperature <= 0:
        raise ValueError("temperature must be above 0")
    inputs = tokenizer(text, add_special_tokens=False, return_tensors="pt").to(model.device)
    if seed is not None:
        torch.manual_seed(seed)
    settings = {"do_sample": False} if greedy else {"do_sample": True, "temperature": temperature, "top_p": 0.9, "top_k": 0}
    with nullcontext() if use_adapter else model.disable_adapter():
        output = model.generate(
            **inputs,
            max_new_tokens=min(max_new_chars, MAX_NEW_TOKENS),
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
            **settings,
        )
    text = tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    return text.split("\nQ:")[0].strip()[:max_new_chars].strip()      # a base model may carry on with a new question
