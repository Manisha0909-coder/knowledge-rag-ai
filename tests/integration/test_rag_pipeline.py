
from unittest.mock import MagicMock

from app.ingestion.loader import load_text_file
from app.chunking.text_chunker import chunk_text
from app.embeddings.embedding_model import (
    load_embedding_model,
    generate_embeddings,
)
from app.retrieval.vector_store import add_documents
from app.retrieval.hybrid_retriever import hybrid_retrieve
from app.generation.generator import generate_answer
from app.evaluation.answer_evaluator import evaluate_answer


def test_rag_pipeline_generates_grounded_answer():
    # 1. Load document
    document = load_text_file("data/raw/employee_policy.txt")

    # 2. Chunk document
    chunks = chunk_text(document["content"])

    assert chunks

    # 3. Generate embeddings
    model = load_embedding_model()
    embeddings = generate_embeddings(chunks, model)

    assert len(embeddings) == len(chunks)

    # 4. Create an isolated in-memory ChromaDB collection
    import chromadb

    client = chromadb.EphemeralClient()
    collection = client.create_collection(
        name="integration_test",
        metadata={"hnsw:space": "cosine"},
    )

    add_documents(
        collection=collection,
        chunks=chunks,
        embeddings=embeddings,
        source="employee_policy.txt",
    )

    # 5. Retrieve relevant chunks
    query = "How many vacation days do employees receive?"

    retrieved_chunks = hybrid_retrieve(
        query=query,
        collection=collection,
        chunks=chunks,
        model=model,
        top_k=3,
        candidate_k=10,
    )

    assert retrieved_chunks

    # 6. Mock LLM response
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value.choices = [
        MagicMock(
            message=MagicMock(
                content="Employees receive 20 days of paid annual leave every calendar year."
            )
        )
    ]

    result = generate_answer(
        query=query,
        retrieved_chunks=retrieved_chunks,
        client=mock_client,
        model="test-model",
    )

    # 7. Evaluate answer
    evaluation = evaluate_answer(
        answer=result["answer"],
        expected_facts=["20 days"],
        abstained=result["abstained"],
    )

    assert result["abstained"] is False
    assert "20 days" in result["answer"]
    assert evaluation["passed"] is True
    assert evaluation["fact_coverage"] == 1.0


def test_rag_pipeline_abstains_for_unsupported_question():
    # 1. Load and chunk document
    document = load_text_file("data/raw/employee_policy.txt")
    chunks = chunk_text(document["content"])

    # 2. Generate embeddings
    model = load_embedding_model()
    embeddings = generate_embeddings(chunks, model)

    # 3. Create isolated ChromaDB collection
    import chromadb

    client = chromadb.EphemeralClient()
    collection = client.create_collection(
        name="abstention_test",
        metadata={"hnsw:space": "cosine"},
    )

    add_documents(
        collection=collection,
        chunks=chunks,
        embeddings=embeddings,
        source="employee_policy.txt",
    )

    # 4. Ask unsupported question
    query = "What is the company's maternity leave policy?"

    retrieved_chunks = hybrid_retrieve(
        query=query,
        collection=collection,
        chunks=chunks,
        model=model,
        top_k=3,
        candidate_k=10,
    )

    # 5. Mock LLM (it should not be called if retrieval is empty)
    mock_client = MagicMock()

    result = generate_answer(
        query=query,
        retrieved_chunks=[],
        client=mock_client,
        model="test-model",
    )

    # 6. Evaluate abstention
    evaluation = evaluate_answer(
        answer=result["answer"],
        expected_facts=[],
        abstained=result["abstained"],
    )

    assert result["abstained"] is True
    assert evaluation["passed"] is True
    mock_client.chat.completions.create.assert_not_called()


def test_rag_pipeline_abstains_when_context_lacks_answer():
    from app.generation.generator import ABSTENTION_MESSAGE

    # 1. Load and chunk the policy
    document = load_text_file("data/raw/employee_policy.txt")
    chunks = chunk_text(document["content"])

    # 2. Generate embeddings
    model = load_embedding_model()
    embeddings = generate_embeddings(chunks, model)

    # 3. Create isolated ChromaDB collection
    import chromadb

    db_client = chromadb.EphemeralClient()
    collection = db_client.create_collection(
        name="insufficient_context_test",
        metadata={"hnsw:space": "cosine"},
    )

    add_documents(
        collection=collection,
        chunks=chunks,
        embeddings=embeddings,
        source="employee_policy.txt",
    )

    # 4. Retrieve context for unsupported question
    query = "What is the company's maternity leave policy?"

    retrieved_chunks = hybrid_retrieve(
        query=query,
        collection=collection,
        chunks=chunks,
        model=model,
        top_k=3,
        candidate_k=10,
    )

    assert retrieved_chunks

    # 5. Mock LLM to simulate correct abstention
    mock_client = MagicMock()

    mock_client.chat.completions.create.return_value.choices = [
        MagicMock(
            message=MagicMock(content=ABSTENTION_MESSAGE)
        )
    ]

    # 6. Generate answer
    result = generate_answer(
        query=query,
        retrieved_chunks=retrieved_chunks,
        client=mock_client,
        model="test-model",
    )

    # 7. Evaluate abstention
    evaluation = evaluate_answer(
        answer=result["answer"],
        expected_facts=[],
        abstained=result["abstained"],
    )

    assert result["abstained"] is True
    assert result["answer"] == ABSTENTION_MESSAGE
    assert evaluation["passed"] is True

    # Verify the LLM was called because retrieved chunks existed
    mock_client.chat.completions.create.assert_called_once()
