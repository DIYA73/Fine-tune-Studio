import pytest

from studio.dataset_tools import (
    DatasetError,
    DatasetReport,
    clean_dataset,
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
