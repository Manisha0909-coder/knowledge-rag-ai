
from app.evaluation.answer_evaluator import evaluate_answer


def test_correct_answer():
    result = evaluate_answer(
        answer="Employees receive 20 days of annual leave.",
        expected_facts=["20 days"],

    )

    assert result["passed"] is True
    assert result["fact_coverage"] == 1.0


def test_missing_fact():
    result = evaluate_answer(
        answer="Employees receive annual leave.",
        expected_facts=["20 days"],
    )

    assert result["passed"] is False
    assert result["fact_coverage"] == 0.0


def test_empty_answer():
    result = evaluate_answer(
        answer="",
        expected_facts=["20 days"],
    )

    assert result["passed"] is False
    assert result["reason"] == "Empty answer."


def test_partial_fact_coverage():
    result = evaluate_answer(
        answer="Employees receive 20 days of annual leave.",
        expected_facts=["20 days", "10 days"],
    )

    assert result["passed"] is False
    assert result["fact_coverage"] == 0.5


def test_no_expected_facts():
    result = evaluate_answer(
        answer="Some answer.",
        expected_facts=[],
    )

    assert result["passed"] is False
    assert result["fact_coverage"] == 0.0

def test_correct_abstention():
    result = evaluate_answer(
        answer="I don't have enough information.",
        expected_facts=[],
        abstained=True,
    )

    assert result["status"] == "CORRECT_ABSTENTION"
    assert result["passed"] is True


def test_incorrect_answer_for_unanswerable_question():
    result = evaluate_answer(
        answer="Employees receive 30 days of maternity leave.",
        expected_facts=[],
        abstained=False,
    )

    assert result["status"] == "INCORRECT_ANSWER"
    assert result["passed"] is False

if __name__ == "__main__":
    test_correct_answer()
    test_missing_fact()
    test_empty_answer()
    test_partial_fact_coverage()
    test_no_expected_facts()
    test_correct_abstention()
    test_incorrect_answer_for_unanswerable_question()

    print("All answer evaluator tests passed!")
