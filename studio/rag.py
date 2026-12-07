"""Retrieval-augmented generation: answer a question from the chunks of the documents most relevant to it.

The model is not asked to remember anything. It is handed the relevant chunks inside the prompt and
asked to answer from them, so a new document, or a changed fact, needs no training at all.
"""
from collections import Counter
from collections.abc import Callable

from studio import evaluation, retrieval

FOUND_AT = 0.8      # a chunk "has" the right answer when it contains at least this share of the answer's words


def build_prompt(question: str, chunks: list[dict]) -> str:
    """The retrieved chunks, then the question in the same "Q: ... A:" shape the models were tuned on."""
    context = "\n".join(f"- {chunk['text']}" for chunk in chunks)
    return f"Use the context to answer the question in one sentence.\n\nContext:\n{context}\n\nQ: {question}\nA:"


def answer(index: retrieval.Index, question: str, top_k: int, generate: Callable[[str], str]) -> tuple[str, list[dict]]:
    """Retrieve, then let generate(prompt) write the answer. Returns the answer and the chunks it was based on."""
    sources = retrieval.search(index, question, top_k)
    return generate(build_prompt(question, sources)), sources


def coverage(text: str, reference: str) -> float:
    """The share of the reference answer's words that appear in text (0 to 1)."""
    wanted = Counter(evaluation.normalize(reference).split())
    if not wanted:
        return 0.0
    present = Counter(evaluation.normalize(text).split())
    return sum((wanted & present).values()) / sum(wanted.values())


def found(chunks: list[dict], reference: str) -> bool:
    """Does one of these chunks contain the right answer? Retrieval can only help if it does."""
    return any(coverage(chunk["text"], reference) >= FOUND_AT for chunk in chunks)


def evaluate(rows: list[dict], index: retrieval.Index, top_k: int, generators: dict[str, Callable[[str], str]]) -> dict:
    """Two separate questions: did retrieval find the right chunk (recall), and did the model write
    the right answer from it (the scores)? A wrong answer with a good chunk is the model's fault; a
    wrong answer without one is retrieval's."""
    references = [row["response"] for row in rows]
    retrieved = [retrieval.search(index, row["prompt"], top_k) for row in rows]
    answers = {
        name: [generate(build_prompt(row["prompt"], chunks)) for row, chunks in zip(rows, retrieved)]
        for name, generate in generators.items()
    }
    count = len(rows)
    return {
        "recall_at_1": round(sum(found(chunks[:1], ref) for chunks, ref in zip(retrieved, references)) / count, 4),
        "recall_at_k": round(sum(found(chunks, ref) for chunks, ref in zip(retrieved, references)) / count, 4),
        "scores": {name: evaluation.score(given, references) for name, given in answers.items()},
        "examples": [
            {
                "prompt": row["prompt"],
                "reference": reference,
                "found": found(chunks, reference),
                "top_source": chunks[0]["text"],
                **{name: given[i] for name, given in answers.items()},
                **{f"{name}_f1": round(evaluation.f1(given[i], reference), 4) for name, given in answers.items()},
            }
            for i, (row, reference, chunks) in enumerate(zip(rows, references, retrieved))
        ],
    }
