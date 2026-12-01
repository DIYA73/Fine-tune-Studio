"""Scoring answers: how close is what the model said to what it should have said?

An evaluation asks questions the model never trained on and compares its answers with the right
ones. Run the same questions through the base model (adapter off) and the tuned model (adapter on):
the difference between the two scores is what the fine-tuning bought.
"""
from collections import Counter
from collections.abc import Callable

MAX_ROWS = 50           # one evaluation answers every question twice: keep it to a minute or two on a CPU
MAX_CHARS = 120         # the longest answer an evaluation will read


def normalize(text: str) -> str:
    """Lowercase, keep the letters and digits of any script, turn punctuation into spaces, collapse spaces."""
    kept = "".join(ch if ch.isalnum() else " " for ch in text.lower())
    return " ".join(kept.split())


def exact_match(prediction: str, reference: str) -> float:
    """1.0 when the whole answer is right, ignoring case and punctuation."""
    return float(normalize(prediction) == normalize(reference))


def contains(prediction: str, reference: str) -> float:
    """1.0 when the right answer appears, as whole words, somewhere inside what the model said."""
    wanted = normalize(reference)
    return float(bool(wanted) and f" {wanted} " in f" {normalize(prediction)} ")


def f1(prediction: str, reference: str) -> float:
    """How many of the right words the model used (recall), without padding the answer with
    extra words (precision), combined into one number between 0 and 1."""
    predicted, expected = normalize(prediction).split(), normalize(reference).split()
    if not predicted or not expected:
        return float(predicted == expected)          # both empty: nothing to get wrong
    shared = sum((Counter(predicted) & Counter(expected)).values())
    if shared == 0:
        return 0.0
    precision, recall = shared / len(predicted), shared / len(expected)
    return 2 * precision * recall / (precision + recall)


def score(predictions: list[str], references: list[str]) -> dict[str, float]:
    """The average of every metric over all the questions."""
    count = len(references)
    return {
        name: round(sum(metric(p, r) for p, r in zip(predictions, references)) / count, 4)
        for name, metric in (("exact_match", exact_match), ("contains", contains), ("f1", f1))
    }


def compare(rows: list[dict], answer: Callable[[str, bool], str]) -> dict:
    """Ask every question to the tuned model and to the base model. answer(prompt, use_adapter)
    returns one answer. Gives both scores and the answers side by side."""
    references = [row["response"] for row in rows]
    tuned = [answer(row["prompt"], True) for row in rows]
    base = [answer(row["prompt"], False) for row in rows]
    return {
        "base": score(base, references),
        "tuned": score(tuned, references),
        "examples": [
            {
                "prompt": row["prompt"],
                "reference": reference,
                "base": from_base,
                "tuned": from_tuned,
                "base_f1": round(f1(from_base, reference), 4),
                "tuned_f1": round(f1(from_tuned, reference), 4),
            }
            for row, reference, from_base, from_tuned in zip(rows, references, base, tuned)
        ],
    }
