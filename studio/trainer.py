"""The training engine: a tiny character-level language model in PyTorch (Lesson 15).

It learns to continue text. Every dataset row becomes a little document, "Q: prompt" then
"A: response", so after training it can answer prompts in the style of the dataset.

It runs on the CPU (for a model this small the CPU is faster than the GPU) and proves the whole
pipeline end to end: upload, clean, train, evaluate, serve. The LoRA fine-tune of a real open
model replaces `train` later and keeps the same inputs and outputs.
"""
import random
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

CONTEXT_LENGTH = 16          # how many previous characters the model looks at
EMBED_DIM = 32               # size of each character's vector
HIDDEN = 256                 # width of the hidden layer
BATCH_SIZE = 64
MAX_CHARS = 200_000          # the built-in trainer is for small datasets
MIN_ROWS_FOR_VALIDATION = 10
VALIDATION_FRACTION = 0.1
PAD = "\n"                   # filler before the first character
STOP = "\n\n"                # every training example ends with a blank line: the model learns to stop


class TrainingError(Exception):
    """The dataset cannot be trained on."""


# ---------------------------------------------------------------- text to numbers

def rows_to_text(rows: list[dict]) -> str:
    """Every row as one little document: 'Q: prompt', 'A: response', then a blank line."""
    return "".join(f"Q: {row['prompt']}\nA: {row['response']}\n\n" for row in rows)


def build_vocab(text: str) -> dict[str, int]:
    """Every distinct character, in a fixed order, mapped to an id."""
    return {ch: i for i, ch in enumerate(sorted(set(text) | {PAD}))}


def encode(text: str, stoi: dict[str, int]) -> list[int]:
    fallback = stoi.get(" ", stoi[PAD])          # a character the model never saw becomes a space
    return [stoi.get(ch, fallback) for ch in text]


def build_windows(ids: list[int], pad_id: int, context_length: int = CONTEXT_LENGTH):
    """Every character is predicted from the context_length characters before it
    (padded at the start). Returns X (n, context_length) and Y (n,), both torch.long."""
    padded = [pad_id] * context_length + ids
    xs = [padded[i:i + context_length] for i in range(len(ids))]
    return torch.tensor(xs, dtype=torch.long), torch.tensor(ids, dtype=torch.long)


# ---------------------------------------------------------------------- the model

class CharModel(nn.Module):
    """Embed each of the previous characters, flatten, then two Linear layers (Lesson 15)."""

    def __init__(self, vocab_size, context_length=CONTEXT_LENGTH, embed_dim=EMBED_DIM, hidden=HIDDEN):
        super().__init__()
        self.context_length = context_length
        self.embed = nn.Embedding(vocab_size, embed_dim)
        self.net = nn.Sequential(
            nn.Linear(context_length * embed_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, vocab_size),
        )

    def forward(self, x):                        # x: (batch, context_length) of character ids
        e = self.embed(x)                        # (batch, context_length, embed_dim)
        return self.net(e.reshape(e.shape[0], -1))   # (batch, vocab_size) logits


# ------------------------------------------------------------- training and evaluation

@dataclass
class TrainResult:
    model: CharModel
    stoi: dict[str, int]
    losses: list[float]          # average training loss of each epoch
    val_loss: float | None       # loss on held-out rows, or None for datasets too small to split
    seconds: float               # measured training time: the input of cost tracking


def split_rows(rows: list[dict], seed: int = 0):
    """Hold out about 10% of the rows to measure the model on data it never trained on.
    Datasets under 10 rows are too small to split: everything is used for training."""
    if len(rows) < MIN_ROWS_FOR_VALIDATION:
        return list(rows), []
    shuffled = list(rows)
    random.Random(seed).shuffle(shuffled)
    n_val = max(1, round(len(rows) * VALIDATION_FRACTION))
    return shuffled[n_val:], shuffled[:n_val]


@torch.no_grad()
def evaluate(model: CharModel, stoi: dict[str, int], rows: list[dict]) -> float:
    """Average cross-entropy (nats per character) on rows. exp(loss) is the perplexity."""
    X, Y = build_windows(encode(rows_to_text(rows), stoi), stoi[PAD], model.context_length)
    model.eval()
    loss = F.cross_entropy(model(X), Y).item()
    model.train()
    return loss


def train(
    rows: list[dict],
    epochs: int,
    lr: float,
    seed: int = 0,
    on_epoch: Callable[[int, float], None] | None = None,
) -> TrainResult:
    if not rows:
        raise TrainingError("the dataset has no rows")
    chars = len(rows_to_text(rows))
    if chars > MAX_CHARS:
        raise TrainingError(f"the dataset has {chars:,} characters; the built-in trainer accepts up to {MAX_CHARS:,}")

    train_rows, val_rows = split_rows(rows, seed)
    train_text = rows_to_text(train_rows)
    stoi = build_vocab(train_text)
    X, Y = build_windows(encode(train_text, stoi), stoi[PAD])

    torch.manual_seed(seed)                      # same seed, same model: results can be reproduced
    loader = DataLoader(TensorDataset(X, Y), batch_size=BATCH_SIZE, shuffle=True)
    model = CharModel(len(stoi))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    started = time.perf_counter()
    losses = []
    for epoch in range(1, epochs + 1):
        total = 0.0
        for batch_x, batch_y in loader:
            loss = F.cross_entropy(model(batch_x), batch_y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch_x)
        losses.append(total / len(X))
        if on_epoch is not None:
            on_epoch(epoch, losses[-1])
    seconds = time.perf_counter() - started

    val_loss = evaluate(model, stoi, val_rows) if val_rows else None
    return TrainResult(model, stoi, losses, val_loss, seconds)


# ------------------------------------------------------------------ saving and loading

def save_model(path: Path, result: TrainResult) -> None:
    torch.save(
        {
            "state_dict": result.model.state_dict(),
            "stoi": result.stoi,
            "config": {
                "context_length": result.model.context_length,
                "embed_dim": result.model.embed.embedding_dim,
                "hidden": result.model.net[0].out_features,
            },
        },
        path,
    )


def load_model(path: Path):
    data = torch.load(path, weights_only=True)   # weights_only: loading can never run code from the file
    stoi = data["stoi"]
    model = CharModel(len(stoi), **data["config"])
    model.load_state_dict(data["state_dict"])
    model.eval()
    return model, stoi


# -------------------------------------------------------------------------- generating

@torch.no_grad()
def generate(
    model: CharModel,
    stoi: dict[str, int],
    prompt: str,
    max_new_chars: int = 200,
    temperature: float = 0.8,
    seed: int | None = None,
) -> str:
    """Answer a prompt: write 'Q: prompt', 'A:' and let the model continue one character at a
    time (Lesson 11's temperature sampling) until it ends the answer or runs out of room."""
    if temperature <= 0:
        raise ValueError("temperature must be above 0")
    itos = {i: ch for ch, i in stoi.items()}
    ids = encode(f"Q: {prompt}\nA:", stoi)
    window = ([stoi[PAD]] * model.context_length + ids)[-model.context_length:]
    generator = torch.Generator().manual_seed(seed) if seed is not None else None

    answer = ""
    for _ in range(max_new_chars):
        logits = model(torch.tensor([window]))[0]
        probs = F.softmax(logits / temperature, dim=0)
        next_id = torch.multinomial(probs, 1, generator=generator).item()
        answer += itos[next_id]
        window = window[1:] + [next_id]          # slide the window: drop the oldest character, add the new one
        if answer.endswith(STOP):
            break
    return answer.removesuffix(STOP).strip()
