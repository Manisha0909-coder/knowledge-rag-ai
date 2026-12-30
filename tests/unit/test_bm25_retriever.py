
import pytest

from app.retrieval.bm25_retriever import (
    tokenize,
    retrieve_bm25,
)


def test_tokenize_converts_text_to_lowercase():
    result = tokenize("Annual Leave POLICY")

    assert result == ["annual", "leave", "policy"]


def test_tokenize_removes_punctuation():
    result = tokenize("Employee's leave-policy: 20 days!")

    assert result == ["employee", "s", "leave", "policy", "20", "days"]


def test_tokenize_returns_empty_list_for_empty_text():
    assert tokenize("") == []


def test_retrieve_bm25_returns_empty_for_no_chunks():
    result = retrieve_bm25("annual leave", [])

    assert result == []


def test_retrieve_bm25_returns_empty_for_query_without_tokens():
    result = retrieve_bm25("!!! ???", ["Annual leave is 20 days."])

    assert result == []


def test_retrieve_bm25_rejects_empty_query():
    with pytest.raises(ValueError, match="Query cannot be empty."):
        retrieve_bm25("   ", ["Annual leave is 20 days."])


@pytest.mark.parametrize("top_k", [0, -1, -5])
def test_retrieve_bm25_rejects_invalid_top_k(top_k):
    with pytest.raises(ValueError, match="top_k must be positive."):
        retrieve_bm25("annual leave", ["Annual leave is 20 days."], top_k)


def test_retrieve_bm25_returns_relevant_chunks():
    chunks = [
        "Employees receive 20 days of annual leave.",
        "Employees receive 10 days of sick leave.",
        "The office observes public holidays.",
    ]

    result = retrieve_bm25("annual leave days", chunks, top_k=2)

    assert len(result) == 2
    assert result[0]["chunk"] == chunks[0]


def test_retrieve_bm25_returns_expected_result_structure():
    chunks = [
        "Employees receive 20 days of annual leave.",
        "Employees receive 10 days of sick leave.",
    ]

    result = retrieve_bm25("annual leave", chunks, top_k=2)

    assert all("chunk" in item for item in result)
    assert all("score" in item for item in result)
    assert all(isinstance(item["score"], float) for item in result)


def test_retrieve_bm25_limits_results_to_top_k():
    chunks = [
        "Annual leave is 20 days.",
        "Sick leave is 10 days.",
        "Public holidays are observed.",
    ]

    result = retrieve_bm25("leave", chunks, top_k=1)

    assert len(result) == 1


def test_retrieve_bm25_returns_results_in_descending_score_order():
    chunks = [
        "Public holidays are observed.",
        "Annual leave is 20 days.",
        "Annual leave policy allows paid leave.",
    ]

    result = retrieve_bm25("annual leave policy", chunks, top_k=3)

    scores = [item["score"] for item in result]

    assert scores == sorted(scores, reverse=True)
