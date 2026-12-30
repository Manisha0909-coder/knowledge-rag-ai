
import pytest

from app.evaluation.answer_evaluator import (
    normalize_text,
    evaluate_answer,
    CORRECT_ANSWER,
    CORRECT_ABSTENTION,
    INCORRECT_ANSWER,
)


def test_normalize_text():
    result = normalize_text("Annual Leave: 20 DAYS!")

    assert result == "annual leave 20 days"


def test_correct_answer_when_all_facts_match():
    result = evaluate_answer(
        answer="Employees receive 20 days of annual leave.",
        expected_facts=["20 days", "annual leave"],
        abstained=False,
    )

    assert result["status"] == CORRECT_ANSWER
    assert result["passed"] is True
    assert result["fact_coverage"] == 1.0


def test_incorrect_answer_when_some_facts_are_missing():
    result = evaluate_answer(
        answer="Employees receive 20 days of annual leave.",
        expected_facts=["20 days", "annual leave", "10 sick days"],
        abstained=False,
    )

    assert result["status"] == INCORRECT_ANSWER
    assert result["passed"] is False
    assert result["fact_coverage"] == pytest.approx(2 / 3)
    assert result["missing_facts"] == ["10 sick days"]


def test_correct_abstention_for_unanswerable_question():
    result = evaluate_answer(
        answer="I don't have enough information to answer.",
        expected_facts=[],
        abstained=True,
    )

    assert result["status"] == CORRECT_ABSTENTION
    assert result["passed"] is True


def test_incorrect_answer_for_unanswerable_question():
    result = evaluate_answer(
        answer="The company provides 90 days of maternity leave.",
        expected_facts=[],
        abstained=False,
    )

    assert result["status"] == INCORRECT_ANSWER
    assert result["passed"] is False


def test_incorrect_abstention_when_facts_are_available():
    result = evaluate_answer(
        answer="I don't have enough information.",
        expected_facts=["20 days"],
        abstained=True,
    )

    assert result["status"] == INCORRECT_ANSWER
    assert result["passed"] is False
    assert result["missing_facts"] == ["20 days"]


def test_empty_answer():
    result = evaluate_answer(
        answer="",
        expected_facts=["20 days"],
        abstained=False,
    )

    assert result["status"] == INCORRECT_ANSWER
    assert result["passed"] is False
    assert result["reason"] == "Empty answer."


def test_whitespace_only_answer():
    result = evaluate_answer(
        answer="   ",
        expected_facts=["20 days"],
        abstained=False,
    )

    assert result["passed"] is False
    assert result["reason"] == "Empty answer."


def test_punctuation_and_case_do_not_affect_fact_matching():
    result = evaluate_answer(
        answer="EMPLOYEES RECEIVE 20 DAYS!",
        expected_facts=["20 days"],
        abstained=False,
    )

    assert result["passed"] is True
    assert result["fact_coverage"] == 1.0


def test_all_facts_missing():
    result = evaluate_answer(
        answer="Employees can request leave through HR.",
        expected_facts=["20 days", "10 sick days"],
        abstained=False,
    )

    assert result["fact_coverage"] == 0.0
    assert result["matched_facts"] == []
    assert result["missing_facts"] == ["20 days", "10 sick days"]
