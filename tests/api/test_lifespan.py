
import asyncio
from unittest.mock import MagicMock
import pytest
from app.api.dependencies import lifespan


def test_lifespan_reuses_existing_embeddings(monkeypatch):
    """Unchanged indexed documents should not regenerate embeddings."""

    chunks = ["Annual leave is 20 days."]

    collection = MagicMock()
    collection.get.return_value = {
        "ids": ["employee_policy.txt_0"],
        "documents": chunks,
    }

    monkeypatch.setattr(
        "app.api.dependencies.load_text_file",
        lambda path: {
            "content": "Annual leave is 20 days.",
            "metadata": {"source": "employee_policy.txt"},
        },
    )

    monkeypatch.setattr(
        "app.api.dependencies.chunk_text",
        lambda text: chunks,
    )

    monkeypatch.setattr(
        "app.api.dependencies.load_embedding_model",
        lambda: MagicMock(),
    )

    monkeypatch.setattr(
        "app.api.dependencies.get_vector_collection",
        lambda: collection,
    )

    generate_mock = MagicMock()

    monkeypatch.setattr(
        "app.api.dependencies.generate_embeddings",
        generate_mock,
    )

    monkeypatch.setattr(
        "app.api.dependencies.create_llm_client",
        MagicMock(return_value=MagicMock()),
    )

    monkeypatch.setenv("OPENROUTER_MODEL", "test-model")

    app = MagicMock()

    async def run_lifespan():
        async with lifespan(app):
            assert app.state.chunks == chunks

    asyncio.run(run_lifespan())

    generate_mock.assert_not_called()
    collection.delete.assert_not_called()
    collection.upsert.assert_not_called()


def test_lifespan_reindexes_changed_document(monkeypatch):
    """Changed document content should regenerate and update embeddings."""

    chunks = ["Annual leave is 20 days."]
    old_chunks = ["Annual leave is 18 days."]

    collection = MagicMock()
    collection.get.return_value = {
        "ids": ["employee_policy.txt_0"],
        "documents": old_chunks,
    }

    monkeypatch.setattr(
        "app.api.dependencies.load_text_file",
        lambda path: {
            "content": "Annual leave is 20 days.",
            "metadata": {"source": "employee_policy.txt"},
        },
    )

    monkeypatch.setattr(
        "app.api.dependencies.chunk_text",
        lambda text: chunks,
    )

    monkeypatch.setattr(
        "app.api.dependencies.load_embedding_model",
        lambda: MagicMock(),
    )

    monkeypatch.setattr(
        "app.api.dependencies.get_vector_collection",
        lambda: collection,
    )

    generate_mock = MagicMock(return_value=[[0.1, 0.2]])

    monkeypatch.setattr(
        "app.api.dependencies.generate_embeddings",
        generate_mock,
    )

    monkeypatch.setattr(
        "app.api.dependencies.create_llm_client",
        MagicMock(return_value=MagicMock()),
    )

    monkeypatch.setenv("OPENROUTER_MODEL", "test-model")

    app = MagicMock()

    async def run_lifespan():
        async with lifespan(app):
            assert app.state.chunks == chunks

    asyncio.run(run_lifespan())

    generate_mock.assert_called_once_with(
        chunks,
        app.state.embedding_model,
    )

    collection.delete.assert_not_called()

    collection.upsert.assert_called_once()

    upsert_arguments = collection.upsert.call_args.kwargs

    assert upsert_arguments["documents"] == chunks
    assert upsert_arguments["embeddings"] == [[0.1, 0.2]]
    assert upsert_arguments["ids"] == ["employee_policy.txt_0"]

def test_lifespan_closes_llm_client_on_shutdown(monkeypatch):
    """Verify the LLM client is closed when the application shuts down."""

    chunks = ["Annual leave is 20 days."]

    collection = MagicMock()
    collection.get.return_value = {
        "ids": ["employee_policy.txt_0"],
        "documents": chunks,
    }

    llm_client = MagicMock()

    monkeypatch.setattr(
        "app.api.dependencies.load_text_file",
        lambda path: {
            "content": "Annual leave is 20 days.",
            "metadata": {"source": "employee_policy.txt"},
        },
    )

    monkeypatch.setattr(
        "app.api.dependencies.chunk_text",
        lambda text: chunks,
    )

    monkeypatch.setattr(
        "app.api.dependencies.load_embedding_model",
        lambda: MagicMock(),
    )

    monkeypatch.setattr(
        "app.api.dependencies.get_vector_collection",
        lambda: collection,
    )

    monkeypatch.setattr(
        "app.api.dependencies.create_llm_client",
        lambda: llm_client,
    )

    monkeypatch.setenv("OPENROUTER_MODEL", "test-model")

    app = MagicMock()

    async def run_lifespan():
        async with lifespan(app):
            assert not llm_client.close.called

        llm_client.close.assert_called_once()

    asyncio.run(run_lifespan())

def test_lifespan_fails_when_llm_model_is_missing(monkeypatch):
    """Verify startup fails when OPENROUTER_MODEL is missing."""

    chunks = ["Annual leave is 20 days."]

    collection = MagicMock()
    collection.get.return_value = {
        "ids": ["employee_policy.txt_0"],
        "documents": chunks,
    }

    monkeypatch.setattr(
        "app.api.dependencies.load_text_file",
        lambda path: {
            "content": "Annual leave is 20 days.",
            "metadata": {"source": "employee_policy.txt"},
        },
    )

    monkeypatch.setattr(
        "app.api.dependencies.chunk_text",
        lambda text: chunks,
    )

    monkeypatch.setattr(
        "app.api.dependencies.load_embedding_model",
        lambda: MagicMock(),
    )

    monkeypatch.setattr(
        "app.api.dependencies.get_vector_collection",
        lambda: collection,
    )

    llm_client = MagicMock()

    monkeypatch.setattr(
        "app.api.dependencies.create_llm_client",
        lambda: llm_client,
    )

    monkeypatch.delenv("OPENROUTER_MODEL", raising=False)

    app = MagicMock()

    async def run_lifespan():
        async with lifespan(app):
            pass

    with pytest.raises(
        ValueError,
        match="OPENROUTER_MODEL is not configured.",
    ):
        asyncio.run(run_lifespan())

    llm_client.close.assert_called_once()

def test_lifespan_fails_when_embedding_model_loading_fails(monkeypatch):
    """Verify startup stops when the embedding model cannot load."""

    monkeypatch.setattr(
        "app.api.dependencies.load_text_file",
        lambda path: {
            "content": "Annual leave is 20 days.",
            "metadata": {"source": "employee_policy.txt"},
        },
    )

    monkeypatch.setattr(
        "app.api.dependencies.chunk_text",
        lambda text: ["Annual leave is 20 days."],
    )

    def raise_embedding_error():
        raise RuntimeError("Embedding model loading failed.")

    monkeypatch.setattr(
        "app.api.dependencies.load_embedding_model",
        raise_embedding_error,
    )

    llm_client_factory = MagicMock()

    monkeypatch.setattr(
        "app.api.dependencies.create_llm_client",
        llm_client_factory,
    )

    app = MagicMock()

    async def run_lifespan():
        async with lifespan(app):
            pass

    with pytest.raises(
        RuntimeError,
        match="Embedding model loading failed.",
    ):
        asyncio.run(run_lifespan())

    llm_client_factory.assert_not_called()

def test_lifespan_preserves_existing_index_when_embedding_generation_fails(
    monkeypatch,
):
    """Existing index must survive embedding generation failure."""

    collection = MagicMock()
    collection.get.return_value = {
        "ids": ["employee_policy.txt_0"],
        "documents": ["Old employee policy"],
    }

    monkeypatch.setattr(
        "app.api.dependencies.load_text_file",
        lambda path: {
            "content": "Updated employee policy",
            "metadata": {"source": "employee_policy.txt"},
        },
    )

    monkeypatch.setattr(
        "app.api.dependencies.chunk_text",
        lambda text: ["Updated employee policy"],
    )

    monkeypatch.setattr(
        "app.api.dependencies.load_embedding_model",
        lambda: MagicMock(),
    )

    monkeypatch.setattr(
        "app.api.dependencies.get_vector_collection",
        lambda: collection,
    )

    def raise_embedding_error(*args):
        raise RuntimeError("Embedding generation failed.")

    monkeypatch.setattr(
        "app.api.dependencies.generate_embeddings",
        raise_embedding_error,
    )

    monkeypatch.setenv("OPENROUTER_MODEL", "test-model")

    app = MagicMock()

    async def run_lifespan():
        async with lifespan(app):
            pass

    with pytest.raises(
        RuntimeError,
        match="Embedding generation failed.",
    ):
        asyncio.run(run_lifespan())

    collection.delete.assert_not_called()
    collection.upsert.assert_not_called()

def test_lifespan_removes_stale_chunks_after_document_update(monkeypatch):
    """Remove obsolete chunks when the updated document is shorter."""

    chunks = [
        "Annual leave is 20 days.",
        "Sick leave is 10 days.",
    ]

    collection = MagicMock()

    collection.get.side_effect = [
        {
            "ids": [
                "employee_policy.txt_0",
                "employee_policy.txt_1",
                "employee_policy.txt_2",
            ],
            "documents": [
                "Old chunk 0",
                "Old chunk 1",
                "Old chunk 2",
            ],
        },
        {
            "ids": [
                "employee_policy.txt_0",
                "employee_policy.txt_1",
                "employee_policy.txt_2",
                "employee_policy.txt_3",
            ],
        },
    ]

    monkeypatch.setattr(
        "app.api.dependencies.load_text_file",
        lambda path: {
            "content": "Updated employee policy",
            "metadata": {"source": "employee_policy.txt"},
        },
    )

    monkeypatch.setattr(
        "app.api.dependencies.chunk_text",
        lambda text: chunks,
    )

    monkeypatch.setattr(
        "app.api.dependencies.load_embedding_model",
        lambda: MagicMock(),
    )

    monkeypatch.setattr(
        "app.api.dependencies.get_vector_collection",
        lambda: collection,
    )

    monkeypatch.setattr(
        "app.api.dependencies.generate_embeddings",
        lambda *args: [[0.1, 0.2], [0.3, 0.4]],
    )

    monkeypatch.setattr(
        "app.api.dependencies.create_llm_client",
        lambda: MagicMock(),
    )

    monkeypatch.setenv("OPENROUTER_MODEL", "test-model")

    app = MagicMock()

    async def run_lifespan():
        async with lifespan(app):
            pass

    asyncio.run(run_lifespan())

    collection.delete.assert_called_once_with(
        ids=["employee_policy.txt_2", "employee_policy.txt_3"]
    )

def test_lifespan_preserves_existing_index_when_upsert_fails(monkeypatch):
    """Existing chunks must not be deleted when upsert fails."""

    collection = MagicMock()
    collection.get.return_value = {
        "ids": ["employee_policy.txt_0"],
        "documents": ["Old employee policy"],
    }

    collection.upsert.side_effect = RuntimeError(
        "ChromaDB upsert failed."
    )

    monkeypatch.setattr(
        "app.api.dependencies.load_text_file",
        lambda path: {
            "content": "Updated employee policy",
            "metadata": {"source": "employee_policy.txt"},
        },
    )

    monkeypatch.setattr(
        "app.api.dependencies.chunk_text",
        lambda text: ["Updated employee policy"],
    )

    monkeypatch.setattr(
        "app.api.dependencies.load_embedding_model",
        lambda: MagicMock(),
    )

    monkeypatch.setattr(
        "app.api.dependencies.get_vector_collection",
        lambda: collection,
    )

    monkeypatch.setattr(
        "app.api.dependencies.generate_embeddings",
        lambda *args: [[0.1, 0.2]],
    )

    monkeypatch.setenv("OPENROUTER_MODEL", "test-model")

    app = MagicMock()

    async def run_lifespan():
        async with lifespan(app):
            pass

    with pytest.raises(RuntimeError, match="ChromaDB upsert failed"):
        asyncio.run(run_lifespan())

    collection.upsert.assert_called_once()
    collection.delete.assert_not_called()

def test_lifespan_fails_when_stale_chunk_cleanup_fails(monkeypatch):
    """Startup should fail if obsolete chunks cannot be removed."""

    collection = MagicMock()

    collection.get.side_effect = [
        {
            "ids": ["employee_policy.txt_0", "employee_policy.txt_1"],
            "documents": ["Old chunk 0", "Old chunk 1"],
        },
        {
            "ids": [
                "employee_policy.txt_0",
                "employee_policy.txt_1",
                "employee_policy.txt_2",
            ],
        },
    ]

    collection.delete.side_effect = RuntimeError(
        "Stale chunk cleanup failed."
    )

    monkeypatch.setattr(
        "app.api.dependencies.load_text_file",
        lambda path: {
            "content": "Updated employee policy",
            "metadata": {"source": "employee_policy.txt"},
        },
    )

    monkeypatch.setattr(
        "app.api.dependencies.chunk_text",
        lambda text: ["Updated employee policy"],
    )

    monkeypatch.setattr(
        "app.api.dependencies.load_embedding_model",
        lambda: MagicMock(),
    )

    monkeypatch.setattr(
        "app.api.dependencies.get_vector_collection",
        lambda: collection,
    )

    monkeypatch.setattr(
        "app.api.dependencies.generate_embeddings",
        lambda *args: [[0.1, 0.2]],
    )

    llm_client_factory = MagicMock()

    monkeypatch.setattr(
        "app.api.dependencies.create_llm_client",
        llm_client_factory,
    )

    app = MagicMock()

    async def run_lifespan():
        async with lifespan(app):
            pass

    with pytest.raises(
        RuntimeError,
        match="Stale chunk cleanup failed.",
    ):
        asyncio.run(run_lifespan())

    collection.upsert.assert_called_once()
    collection.delete.assert_called_once_with(
        ids=["employee_policy.txt_1", "employee_policy.txt_2"]
    )

    llm_client_factory.assert_not_called()