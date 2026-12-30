
from unittest.mock import MagicMock, patch

import pytest

from app.retrieval.retriever import retrieve_relevant_chunks


def test_retrieve_relevant_chunks_returns_empty_for_empty_collection():
    collection = MagicMock()
    collection.count.return_value = 0
    model = MagicMock()

    result = retrieve_relevant_chunks(
        "annual leave",
        collection,
        model,
    )

    assert result == []
    collection.query.assert_not_called()


def test_retrieve_relevant_chunks_rejects_empty_query():
    collection = MagicMock()
    model = MagicMock()

    with pytest.raises(ValueError, match="Query cannot be empty."):
        retrieve_relevant_chunks("   ", collection, model)

    collection.count.assert_not_called()


@pytest.mark.parametrize("top_k", [0, -1, -5])
def test_retrieve_relevant_chunks_rejects_invalid_top_k(top_k):
    collection = MagicMock()
    model = MagicMock()

    with pytest.raises(ValueError, match="top_k must be positive."):
        retrieve_relevant_chunks(
            "annual leave",
            collection,
            model,
            top_k=top_k,
        )


@patch("app.retrieval.retriever.generate_embeddings")
def test_retrieve_relevant_chunks_queries_chromadb(mock_embeddings):
    collection = MagicMock()
    collection.count.return_value = 5

    mock_embeddings.return_value = [[0.1, 0.2, 0.3]]

    collection.query.return_value = {
        "documents": [["Annual leave is 20 days."]],
        "metadatas": [[{"source": "employee_policy.txt"}]],
        "distances": [[0.2]],
    }

    result = retrieve_relevant_chunks(
        "annual leave",
        collection,
        MagicMock(),
        top_k=4,
    )

    mock_embeddings.assert_called_once_with(
        ["annual leave"],
        collection.query.call_args.kwargs.get("model")
        if False else mock_embeddings.call_args.args[1],
    )

    collection.query.assert_called_once_with(
        query_embeddings=[[0.1, 0.2, 0.3]],
        n_results=4,
        include=["documents", "metadatas", "distances"],
    )

    assert result[0]["chunk"] == "Annual leave is 20 days."


@patch("app.retrieval.retriever.generate_embeddings")
def test_retrieve_relevant_chunks_converts_distance_to_similarity(
    mock_embeddings,
):
    collection = MagicMock()
    collection.count.return_value = 2

    mock_embeddings.return_value = [[0.1, 0.2]]

    collection.query.return_value = {
        "documents": [["Annual leave is 20 days."]],
        "metadatas": [[{"source": "employee_policy.txt"}]],
        "distances": [[0.25]],
    }

    result = retrieve_relevant_chunks(
        "annual leave",
        collection,
        MagicMock(),
    )

    assert result[0]["similarity"] == pytest.approx(0.75)


@patch("app.retrieval.retriever.generate_embeddings")
def test_retrieve_relevant_chunks_applies_metadata_filter(
    mock_embeddings,
):
    collection = MagicMock()
    collection.count.return_value = 3
    mock_embeddings.return_value = [[0.1, 0.2]]

    collection.query.return_value = {
        "documents": [["Annual leave is 20 days."]],
        "metadatas": [[{"source": "employee_policy.txt"}]],
        "distances": [[0.1]],
    }

    metadata_filter = {"source": "employee_policy.txt"}

    retrieve_relevant_chunks(
        "annual leave",
        collection,
        MagicMock(),
        where=metadata_filter,
    )

    assert collection.query.call_args.kwargs["where"] == metadata_filter


@patch("app.retrieval.retriever.generate_embeddings")
def test_retrieve_relevant_chunks_limits_top_k_to_document_count(
    mock_embeddings,
):
    collection = MagicMock()
    collection.count.return_value = 2
    mock_embeddings.return_value = [[0.1, 0.2]]

    collection.query.return_value = {
        "documents": [["Annual leave"], ["Sick leave"]],
        "metadatas": [[{"source": "policy.txt"}, {"source": "policy.txt"}]],
        "distances": [[0.1, 0.3]],
    }

    retrieve_relevant_chunks(
        "leave",
        collection,
        MagicMock(),
        top_k=5,
    )

    assert collection.query.call_args.kwargs["n_results"] == 2


@patch("app.retrieval.retriever.generate_embeddings")
def test_retrieve_relevant_chunks_returns_metadata_and_similarity(
    mock_embeddings,
):
    collection = MagicMock()
    collection.count.return_value = 1
    mock_embeddings.return_value = [[0.1, 0.2]]

    collection.query.return_value = {
        "documents": [["Annual leave is 20 days."]],
        "metadatas": [[{"source": "policy.txt"}]],
        "distances": [[0.1]],
    }

    result = retrieve_relevant_chunks(
        "annual leave",
        collection,
        MagicMock(),
    )

    assert result == [
        {
            "chunk": "Annual leave is 20 days.",
            "metadata": {"source": "policy.txt"},
            "similarity": pytest.approx(0.9),
        }
    ]
