
from unittest.mock import MagicMock, patch

import pytest

from app.retrieval.hybrid_retriever import (
    reciprocal_rank_fusion,
    hybrid_retrieve,
)


# Reciprocal Rank Fusion tests

def test_rrf_combines_two_ranked_lists():
    ranked_lists = [
        [{"chunk": "A"}, {"chunk": "B"}],
        [{"chunk": "B"}, {"chunk": "C"}],
    ]

    result = reciprocal_rank_fusion(ranked_lists)

    assert len(result) == 3
    assert result[0]["chunk"] == "B"


def test_rrf_rewards_chunks_appearing_in_multiple_lists():
    ranked_lists = [
        [{"chunk": "A"}, {"chunk": "B"}],
        [{"chunk": "B"}, {"chunk": "A"}],
    ]

    result = reciprocal_rank_fusion(ranked_lists)

    scores = {item["chunk"]: item["rrf_score"] for item in result}

    assert scores["A"] == pytest.approx(1 / 61 + 1 / 62)
    assert scores["B"] == pytest.approx(1 / 62 + 1 / 61)


def test_rrf_combines_metadata():
    ranked_lists = [
        [{"chunk": "A", "metadata": {"source": "policy.txt"}}],
        [{"chunk": "A", "metadata": {"department": "HR"}}],
    ]

    result = reciprocal_rank_fusion(ranked_lists)

    assert result[0]["metadata"] == {
        "source": "policy.txt",
        "department": "HR",
    }


def test_rrf_handles_missing_metadata():
    ranked_lists = [
        [{"chunk": "A"}],
    ]

    result = reciprocal_rank_fusion(ranked_lists)

    assert result[0]["metadata"] == {}


def test_rrf_returns_empty_for_empty_rankings():
    assert reciprocal_rank_fusion([]) == []


def test_rrf_rejects_invalid_k():
    with pytest.raises(ValueError, match="k must be positive."):
        reciprocal_rank_fusion([], k=0)


def test_rrf_preserves_single_list_order():
    ranked_lists = [
        [
            {"chunk": "A"},
            {"chunk": "B"},
            {"chunk": "C"},
        ]
    ]

    result = reciprocal_rank_fusion(ranked_lists)

    assert [item["chunk"] for item in result] == ["A", "B", "C"]


# Hybrid retrieval tests

def test_hybrid_retrieve_rejects_empty_query():
    with pytest.raises(ValueError, match="Query cannot be empty."):
        hybrid_retrieve(
            "   ",
            MagicMock(),
            [],
            MagicMock(),
        )


@pytest.mark.parametrize(
    ("top_k", "candidate_k"),
    [
        (0, 10),
        (-1, 10),
        (3, 0),
        (3, -1),
    ],
)
def test_hybrid_retrieve_rejects_invalid_limits(top_k, candidate_k):
    with pytest.raises(
        ValueError,
        match="top_k and candidate_k must be positive.",
    ):
        hybrid_retrieve(
            "annual leave",
            MagicMock(),
            [],
            MagicMock(),
            top_k=top_k,
            candidate_k=candidate_k,
        )


@patch("app.retrieval.hybrid_retriever.retrieve_bm25")
@patch("app.retrieval.hybrid_retriever.retrieve_relevant_chunks")
def test_hybrid_retrieve_calls_both_retrievers(
    mock_semantic,
    mock_bm25,
):
    mock_semantic.return_value = [{"chunk": "A"}]
    mock_bm25.return_value = [{"chunk": "B"}]

    collection = MagicMock()
    model = MagicMock()
    chunks = ["A", "B"]

    hybrid_retrieve(
        "annual leave",
        collection,
        chunks,
        model,
        top_k=2,
        candidate_k=5,
    )

    mock_semantic.assert_called_once_with(
        query="annual leave",
        collection=collection,
        model=model,
        top_k=5,
    )

    mock_bm25.assert_called_once_with(
        query="annual leave",
        chunks=chunks,
        top_k=5,
    )


@patch("app.retrieval.hybrid_retriever.retrieve_bm25")
@patch("app.retrieval.hybrid_retriever.retrieve_relevant_chunks")
def test_hybrid_retrieve_returns_top_k_fused_results(
    mock_semantic,
    mock_bm25,
):
    mock_semantic.return_value = [
        {"chunk": "A"},
        {"chunk": "B"},
        {"chunk": "C"},
    ]

    mock_bm25.return_value = [
        {"chunk": "B"},
        {"chunk": "C"},
        {"chunk": "D"},
    ]

    result = hybrid_retrieve(
        "annual leave",
        MagicMock(),
        ["A", "B", "C", "D"],
        MagicMock(),
        top_k=2,
        candidate_k=4,
    )

    assert len(result) == 2
    assert result[0]["chunk"] == "B"


@patch("app.retrieval.hybrid_retriever.retrieve_bm25")
@patch("app.retrieval.hybrid_retriever.retrieve_relevant_chunks")
def test_hybrid_retrieve_returns_empty_when_both_retrievers_return_empty(
    mock_semantic,
    mock_bm25,
):
    mock_semantic.return_value = []
    mock_bm25.return_value = []

    result = hybrid_retrieve(
        "annual leave",
        MagicMock(),
        [],
        MagicMock(),
    )

    assert result == []
