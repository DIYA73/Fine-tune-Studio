"""Retrieval: find the pieces of a document that are relevant to a question.

The documents are cut into chunks, an embedding model turns every chunk into a vector, and a
question is answered by turning it into a vector too and comparing it with all the chunk vectors.
The chunks pointing in the most similar direction (the highest cosine similarity, Lesson 7) are
the most relevant ones. transformers is imported inside the functions, like in lora.py.
"""
import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import torch
import torch.nn.functional as F

from studio.lora import pick_device

EMBEDDING_MODELS = {
    # some models want a short prefix in front of a question and another in front of a passage
    "minilm": {"id": "sentence-transformers/all-MiniLM-L6-v2", "query_prefix": "", "passage_prefix": ""},      # 22M parameters, about 90 MB, English
    "multilingual-e5-small": {"id": "intfloat/multilingual-e5-small", "query_prefix": "query: ", "passage_prefix": "passage: "},   # 118M parameters, about 470 MB, many languages
}
MAX_WORDS = 80           # words in a chunk
MAX_TOKENS = 256         # the longest text the embedding model reads
MAX_CHUNKS = 2000
BATCH_SIZE = 16

HEADING = re.compile(r"#{1,6}(\s|$)")                    # a markdown heading: 1 to 6 # signs, then a space
SENTENCE_END = re.compile(r"(?<=[.!?\u061f])\s+")       # whitespace after . ! ? or the Arabic question mark


# --------------------------------------------------------------------------- chunking

def chunk_text(text: str, max_words: int = MAX_WORDS) -> list[str]:
    """Cut a document into chunks of at most max_words words. A markdown heading stays in front of
    the paragraphs under it, and a sentence is only cut in two when it is longer than max_words."""
    paragraphs, heading, lines = [], "", []

    def finish_paragraph():
        if lines:
            paragraphs.append((heading, " ".join(" ".join(lines).split())))
            lines.clear()

    for line in text.splitlines():
        stripped = line.strip()
        if HEADING.match(stripped):
            finish_paragraph()
            heading = stripped.lstrip("#").strip()
        elif stripped:
            lines.append(stripped)
        else:
            finish_paragraph()
    finish_paragraph()

    chunks = []
    for heading, paragraph in paragraphs:
        pieces, count = [], 0
        for sentence in SENTENCE_END.split(paragraph):
            words = sentence.split()
            if not words:
                continue
            if len(words) > max_words:                  # one huge sentence: cut it by words
                pieces_out = [" ".join(words[i:i + max_words]) for i in range(0, len(words), max_words)]
            else:
                pieces_out = [sentence]
            for piece in pieces_out:
                size = len(piece.split())
                if pieces and count + size > max_words:
                    chunks.append((heading, " ".join(pieces)))
                    pieces, count = [], 0
                pieces.append(piece)
                count += size
        if pieces:
            chunks.append((heading, " ".join(pieces)))
    return [f"{heading}: {body}" if heading else body for heading, body in chunks]


def build_chunks(documents: dict[str, str]) -> list[dict]:
    """documents maps a file name to its text. Every chunk remembers the file it came from."""
    return [{"source": name, "text": chunk} for name, text in documents.items() for chunk in chunk_text(text)]


# --------------------------------------------------------------------------- embedding

@lru_cache(maxsize=2)
def load_embedder(name: str):
    from transformers import AutoModel, AutoTokenizer

    hub_id = EMBEDDING_MODELS[name]["id"]
    tokenizer = AutoTokenizer.from_pretrained(hub_id)
    model = AutoModel.from_pretrained(hub_id).to(device=pick_device(), dtype=torch.float32)
    model.eval()
    return tokenizer, model


@torch.no_grad()
def embed(texts: list[str], name: str, kind: str) -> torch.Tensor:
    """One unit-length vector per text. kind is "query" for a question and "passage" for a chunk."""
    config = EMBEDDING_MODELS[name]
    prefix = config["query_prefix"] if kind == "query" else config["passage_prefix"]
    tokenizer, model = load_embedder(name)
    vectors = []
    for start in range(0, len(texts), BATCH_SIZE):
        batch = tokenizer(
            [prefix + text for text in texts[start:start + BATCH_SIZE]],
            padding=True, truncation=True, max_length=MAX_TOKENS, return_tensors="pt",
        ).to(model.device)
        hidden = model(**batch).last_hidden_state                       # (texts, tokens, dimensions)
        mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)    # 1 for a real token, 0 for padding
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)   # the average over the real tokens only
        vectors.append(F.normalize(pooled, dim=1).cpu())                # length 1: a dot product is then a cosine
    return torch.cat(vectors)


# ------------------------------------------------------------------------------ index

@dataclass
class Index:
    embedding_model: str
    chunks: list[dict]           # {"source": file name, "text": the chunk}
    vectors: torch.Tensor        # (chunks, dimensions), one unit vector per chunk


def build_index(documents: dict[str, str], embedding_model: str) -> Index:
    chunks = build_chunks(documents)
    if not chunks:
        raise ValueError("the documents contain no text")
    if len(chunks) > MAX_CHUNKS:
        raise ValueError(f"the documents make {len(chunks):,} chunks; a knowledge base takes up to {MAX_CHUNKS:,}")
    vectors = embed([chunk["text"] for chunk in chunks], embedding_model, "passage")
    return Index(embedding_model, chunks, vectors)


def search(index: Index, question: str, top_k: int = 3) -> list[dict]:
    """The top_k chunks most similar to the question, best first, each with its cosine similarity."""
    query = embed([question], index.embedding_model, "query")[0]
    scores = index.vectors @ query                  # unit vectors: the dot product IS the cosine similarity
    best = torch.topk(scores, min(top_k, len(index.chunks)))
    return [{**index.chunks[i], "score": round(score, 4)} for score, i in zip(best.values.tolist(), best.indices.tolist())]


def save_index(folder: Path, index: Index) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    payload = {"embedding_model": index.embedding_model, "chunks": index.chunks}
    (folder / "chunks.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    torch.save(index.vectors, folder / "vectors.pt")


def load_index(folder: Path) -> Index:
    payload = json.loads((folder / "chunks.json").read_text(encoding="utf-8"))
    vectors = torch.load(folder / "vectors.pt", weights_only=True)
    return Index(payload["embedding_model"], payload["chunks"], vectors)
