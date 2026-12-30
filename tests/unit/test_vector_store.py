
from unittest.mock import MagicMock, patch

import pytest

from app.retrieval.vector_store import (
    add_documents,
    get_vector_collection,
)


def test_add_documents_stores_correct_data():
    collection = MagicMock()

    chunks = ["Annual leave is 20 days.", "Sick leave is 10 days."]
    embeddings = [[0.1, 0.2], [0.3, 0.4]]

    add_documents(
        collection,
        chunks,
        embeddings,
        "employee_policy.txt",
    )

    collection.upsert.assert_called_once_with(
        ids=[
            "employee_policy.txt_0",
            "employee_policy.txt_1",
        ],
        documents=chunks,
        embeddings=embeddings,
        metadatas=[
            {"source": "employee_policy.txt"},
            {"source": "employee_policy.txt"},
        ],
    )


def test_add_documents_returns_without_upsert_for_empty_input():
    collection = MagicMock()

    add_documents(collection, [], [], "employee_policy.txt")

    collection.upsert.assert_not_called()


def test_add_documents_raises_error_when_lengths_do_not_match():
    collection = MagicMock()

    with pytest.raises(
        ValueError,
        match="Number of chunks and embeddings must match.",
    ):
        add_documents(
            collection,
            ["Annual leave is 20 days."],
            [],
            "employee_policy.txt",
        )

    collection.upsert.assert_not_called()


def test_add_documents_generates_sequential_ids():
    collection = MagicMock()

    add_documents(
        collection,
        ["Chunk A", "Chunk B", "Chunk C"],
        [[0.1], [0.2], [0.3]],
        "policy.txt",
    )

    actual_ids = collection.upsert.call_args.kwargs["ids"]

    assert actual_ids == [
        "policy.txt_0",
        "policy.txt_1",
        "policy.txt_2",
    ]


def test_get_vector_collection_creates_persistent_client():
    with patch(
        "app.retrieval.vector_store.chromadb.PersistentClient"
    ) as mock_client_class:

        mock_client = mock_client_class.return_value

        expected_collection = MagicMock()
        mock_client.get_or_create_collection.return_value = (
            expected_collection
        )

        result = get_vector_collection()

        mock_client_class.assert_called_once_with(
            path="data/chroma_db"
        )

        mock_client.get_or_create_collection.assert_called_once_with(
            name="employee_policies",
            metadata={"hnsw:space": "cosine"},
        )

        assert result is expected_collection


def test_get_vector_collection_accepts_custom_collection_name():
    with patch(
        "app.retrieval.vector_store.chromadb.PersistentClient"
    ) as mock_client_class:

        mock_client = mock_client_class.return_value

        get_vector_collection("custom_collection")

        mock_client.get_or_create_collection.assert_called_once_with(
            name="custom_collection",
            metadata={"hnsw:space": "cosine"},
        )
