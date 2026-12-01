import pytest

from studio import evaluation


def test_normalize_ignores_case_punctuation_and_extra_spaces():
    assert evaluation.normalize("  The Team plan costs 49 dollars, per month! ") == "the team plan costs 49 dollars per month"


def test_normalize_keeps_the_letters_of_any_script():
    assert evaluation.normalize("\u0633\u06b5\u0627\u0648!") == "\u0633\u06b5\u0627\u0648"


def test_exact_match_needs_the_whole_answer():
    assert evaluation.exact_match("45 days.", "45 DAYS") == 1.0
    assert evaluation.exact_match("about 45 days", "45 days") == 0.0
    assert evaluation.exact_match("\u0633\u06b5\u0627\u0648!", "\u0633\u06b5\u0627\u0648") == 1.0


def test_contains_looks_for_whole_words_inside_the_answer():
    assert evaluation.contains("You have 45 days to ask.", "45 days") == 1.0
    assert evaluation.contains("You have 145 days to ask.", "45 days") == 0.0      # "145" is not "45"
    assert evaluation.contains("anything at all", "") == 0.0


def test_f1_is_the_overlap_of_words():
    assert evaluation.f1("45 days", "45 days") == 1.0
    assert evaluation.f1("45 days", "refunds within 45 days") == pytest.approx(2 / 3)
    assert evaluation.f1("nothing here", "45 days") == 0.0
    assert evaluation.f1("a a a", "a") == pytest.approx(0.5)                    # repeating a word does not help
    assert evaluation.f1("go go", "go go") == 1.0                               # but each word in the reference counts


def test_f1_of_empty_answers():
    assert evaluation.f1("", "") == 1.0
    assert evaluation.f1("", "45 days") == 0.0
    assert evaluation.f1("45 days", "") == 0.0


def test_score_averages_every_metric():
    assert evaluation.score(["45 days", "wrong"], ["45 days", "30 days"]) == {"exact_match": 0.5, "contains": 0.5, "f1": 0.5}


def test_compare_asks_every_question_to_both_models():
    rows = [{"prompt": "q1", "response": "a1"}, {"prompt": "q2", "response": "a2"}]
    asked = []

    def answer(prompt, use_adapter):
        asked.append((prompt, use_adapter))
        return "a" + prompt[1:] if use_adapter else "nope"

    out = evaluation.compare(rows, answer)
    assert out["tuned"] == {"exact_match": 1.0, "contains": 1.0, "f1": 1.0}
    assert out["base"] == {"exact_match": 0.0, "contains": 0.0, "f1": 0.0}
    assert out["examples"][0] == {"prompt": "q1", "reference": "a1", "base": "nope", "tuned": "a1", "base_f1": 0.0, "tuned_f1": 1.0}
    assert sorted(asked) == [("q1", False), ("q1", True), ("q2", False), ("q2", True)]
