"""Dataset tools: parse, validate, clean and write JSON Lines training data.

Built in Lessons 3 and 4 of the Python course.
"""
import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass


class DatasetError(Exception):
    """Raised when a dataset file cannot be read."""


@dataclass
class DatasetReport:
    total: int = 0
    kept: int = 0
    invalid: int = 0
    duplicates: int = 0

    @property
    def keep_ratio(self) -> float:
        if self.total == 0:
            return 0.0
        return round(self.kept / self.total, 4)


SFT_KEYS = ("prompt", "response")                     # a question and the answer to learn
PREFERENCE_KEYS = ("prompt", "chosen", "rejected")      # a question, the answer you want and one you don't (DPO)


def row_kind(row) -> str:
    """"preference" for a row with a chosen and a rejected answer, "sft" for any other row."""
    return "preference" if isinstance(row, dict) and "chosen" in row and "rejected" in row else "sft"


def dataset_kind(rows: list) -> str:
    """A dataset is of the kind of its first row; rows of the other kind count as invalid."""
    first = next((row for row in rows if isinstance(row, dict)), None)
    return row_kind(first) if first is not None else "sft"


def validate_row(row, kind: str = "sft") -> list[str]:
    """Return the problems found in one row. An empty list means the row is valid."""
    if not isinstance(row, dict):
        return ["not a dict"]
    problems = []
    for key in PREFERENCE_KEYS if kind == "preference" else SFT_KEYS:
        value = row.get(key)
        if not isinstance(value, str):
            problems.append(f"missing {key}")
        elif not value.strip():
            problems.append(f"empty {key}")
    if kind == "preference" and not problems and row["chosen"].strip() == row["rejected"].strip():
        problems.append("chosen and rejected are the same")      # nothing to prefer
    return problems


def parse_jsonl(lines: Iterable[str]) -> list[dict]:
    """Parse JSON Lines text. Blank lines are skipped; a bad line raises DatasetError."""
    rows = []
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except (ValueError, RecursionError):        # broken JSON, a number with thousands of digits, or endless nesting
            raise DatasetError(f"line {number}: invalid JSON") from None
        try:
            json.dumps(row, ensure_ascii=False, allow_nan=False).encode("utf-8")
        except (ValueError, RecursionError):        # NaN, Infinity, or half of a surrogate pair such as "\\ud800"
            raise DatasetError(f"line {number}: a value that cannot be saved as JSON") from None
        rows.append(row)
    return rows


def read_jsonl(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return parse_jsonl(f)


def stream_jsonl(path) -> Iterator[dict]:
    """Yield one row at a time, so a huge file never has to fit in memory."""
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def clean_dataset(rows: list, kind: str | None = None) -> tuple[list[dict], DatasetReport]:
    """Drop invalid rows and duplicates and strip the text. Returns (kept_rows, report).
    kind is "sft" or "preference"; by default the first row decides (see dataset_kind)."""
    kind = kind or dataset_kind(rows)
    keys = PREFERENCE_KEYS if kind == "preference" else SFT_KEYS
    seen = set()
    kept = []
    invalid = 0
    duplicates = 0
    for row in rows:
        if validate_row(row, kind):
            invalid += 1
            continue
        cleaned = {**row, **{key: row[key].strip() for key in keys}}
        key = tuple(cleaned[k] for k in keys)
        if key in seen:
            duplicates += 1
            continue
        seen.add(key)
        kept.append(cleaned)
    report = DatasetReport(total=len(rows), kept=len(kept), invalid=invalid, duplicates=duplicates)
    return kept, report


def write_jsonl(rows: Iterable[dict], path) -> int:
    count = 0
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count
