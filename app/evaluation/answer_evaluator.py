
import re


CORRECT_ANSWER = "CORRECT_ANSWER"
CORRECT_ABSTENTION = "CORRECT_ABSTENTION"
INCORRECT_ANSWER = "INCORRECT_ANSWER"


def normalize_text(text: str) -> str:
    """Normalize text for deterministic comparisons."""

    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    return " ".join(text.split())


def evaluate_answer(
    answer: str,
    expected_facts: list[str],
    abstained: bool,
) -> dict:
    """
    Evaluate answer correctness and abstention behavior.

    An empty expected_facts list means the question
    is intentionally unanswerable from the documents.
    """

    if not answer or not answer.strip():
        return {
            "status": INCORRECT_ANSWER,
            "passed": False,
            "fact_coverage": 0.0,
            "matched_facts": [],
            "missing_facts": expected_facts,
            "reason": "Empty answer.",
        }

    # Case 1: Question is unanswerable
    if not expected_facts:
        if abstained:
            return {
                "status": CORRECT_ABSTENTION,
                "passed": True,
                "fact_coverage": 0.0,
                "matched_facts": [],
                "missing_facts": [],
                "reason": "Correctly abstained from answering.",
            }

        return {
            "status": INCORRECT_ANSWER,
            "passed": False,
            "fact_coverage": 0.0,
            "matched_facts": [],
            "missing_facts": [],
            "reason": "Answered an unanswerable question.",
        }

    # Case 2: Question is answerable
    if abstained:
        return {
            "status": INCORRECT_ANSWER,
            "passed": False,
            "fact_coverage": 0.0,
            "matched_facts": [],
            "missing_facts": expected_facts,
            "reason": "Abstained despite expected information being available.",
        }

    normalized_answer = normalize_text(answer)

    matched_facts = []
    missing_facts = []

    for fact in expected_facts:
        normalized_fact = normalize_text(fact)

        if normalized_fact in normalized_answer:
            matched_facts.append(fact)
        else:
            missing_facts.append(fact)

    fact_coverage = len(matched_facts) / len(expected_facts)

    passed = not missing_facts

    return {
        "status": CORRECT_ANSWER if passed else INCORRECT_ANSWER,
        "passed": passed,
        "fact_coverage": fact_coverage,
        "matched_facts": matched_facts,
        "missing_facts": missing_facts,
        "reason": (
            "All expected facts matched."
            if passed
            else "Some expected facts are missing."
        ),
    }
