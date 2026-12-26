import pytest

from studio.dataset_tools import (
    DatasetError,
    DatasetReport,
    clean_dataset,
    dataset_kind,
    parse_jsonl,
    stream_jsonl,
    validate_row,
    write_jsonl,
)


@pytest.mark.parametrize(
    "row, expected",
    [
        ({"prompt": "a", "response": "b"}, []),
        ({"prompt": "a"}, ["missing response"]),
        ({"prompt": "  ", "response": "b"}, ["empty prompt"]),
        ("just text", ["not a dict"]),
    ],
)
def test_validate_row(row, expected):
    assert validate_row(row) == expected


@pytest.mark.parametrize(
    "row, expected",
    [
        ({"prompt": "a", "chosen": "b", "rejected": "c"}, []),
        ({"prompt": "a", "chosen": "b"}, ["missing rejected"]),
        ({"prompt": "a", "chosen": " ", "rejected": "c"}, ["empty chosen"]),
        ({"prompt": "a", "chosen": "b ", "rejected": " b"}, ["chosen and rejected are the same"]),
        ("just text", ["not a dict"]),
    ],
)
def test_validate_preference_row(row, expected):
    assert validate_row(row, "preference") == expected


def test_the_first_row_decides_the_kind_of_dataset():
    assert dataset_kind([{"prompt": "a", "response": "b"}]) == "sft"
    assert dataset_kind(["junk", {"prompt": "a", "chosen": "b", "rejected": "c"}]) == "preference"
    assert dataset_kind([]) == "sft"


def test_clean_a_preference_dataset():
    rows = [
        {"prompt": " a ", "chosen": "b", "rejected": "c"},
        {"prompt": "a", "chosen": " b", "rejected": "c "},
        {"prompt": "a", "response": "b"},
        {"prompt": "d", "chosen": "e", "rejected": "f"},
    ]
    kept, report = clean_dataset(rows)
    assert kept == [{"prompt": "a", "chosen": "b", "rejected": "c"}, {"prompt": "d", "chosen": "e", "rejected": "f"}]
    assert (report.total, report.kept, report.invalid, report.duplicates) == (4, 2, 1, 1)


def test_parse_jsonl_reports_the_line_number():
    with pytest.raises(DatasetError, match="line 3: invalid JSON"):
        parse_jsonl(['{"a": 1}', "", "{oops}"])


def test_clean_dataset_strips_and_removes_duplicates_and_invalid_rows():
    rows = [
        {"prompt": " a ", "response": "b", "id": 1},
        {"prompt": "a", "response": " b", "id": 2},
        {"prompt": "", "response": "x"},
    ]
    kept, report = clean_dataset(rows)
    assert kept == [{"prompt": "a", "response": "b", "id": 1}]
    assert (report.total, report.kept, report.invalid, report.duplicates) == (3, 1, 1, 1)


def test_keep_ratio():
    assert DatasetReport(total=3, kept=1).keep_ratio == 0.3333
    assert DatasetReport().keep_ratio == 0.0


def test_stream_jsonl_reads_one_row_at_a_time(tmp_path):
    path = tmp_path / "data.jsonl"
    rows = [{"prompt": "a", "response": "b"}, {"prompt": "c", "response": "d"}]
    assert write_jsonl(rows, path) == 2
    stream = stream_jsonl(path)
    assert next(stream) == rows[0]
    assert list(stream) == rows[1:]


@pytest.mark.parametrize(
    "bad, message",
    [
        ("[" * 200_000, "line 2: invalid JSON"),                                                  # endless nesting
        ('{"n": ' + "9" * 5000 + "}", "line 2: invalid JSON"),                                    # a 5,000-digit number
        ('{"prompt": "a", "response": "b", "n": NaN}', "line 2: a value that cannot be saved"),
        ('{"prompt": "a", "response": "b", "n": 1e999}', "line 2: a value that cannot be saved"),  # becomes Infinity
        ('{"prompt": "\\ud800", "response": "b"}', "line 2: a value that cannot be saved"),       # half a surrogate pair
    ],
    ids=["nesting", "digits", "nan", "infinity", "surrogate"],
)
def test_parse_jsonl_rejects_values_that_cannot_be_stored(bad, message):
    with pytest.raises(DatasetError, match=message):
        parse_jsonl(['{"prompt": "a", "response": "b"}', bad])


def test_parse_jsonl_keeps_emoji_written_as_a_surrogate_pair():
    assert parse_jsonl(['{"prompt": "\\ud83e\\udd8a", "response": "fox"}'])[0]["prompt"] == "\U0001f98a"
