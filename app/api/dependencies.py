
import os
from contextlib import asynccontextmanager
from xmlrpc import client

from fastapi import FastAPI

from app.ingestion.loader import load_text_file
from app.chunking.text_chunker import chunk_text
from app.embeddings.embedding_model import (
    load_embedding_model,
    generate_embeddings,
)
from app.retrieval.vector_store import (
    get_vector_collection,
    add_documents,
)
from app.generation.llm_client import create_llm_client


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize shared RAG components when the API starts."""

    # 1. Load and chunk the source document
    document = load_text_file("data/raw/employee_policy.txt")

    chunks = chunk_text(document["content"])
    source = document["metadata"]["source"]

    # 2. Load the embedding model and vector collection
    embedding_model = load_embedding_model()
    collection = get_vector_collection()

    # 3. Check whether the document is already indexed
    existing = collection.get(
        where={"source": source},
        include=["documents"],
    )

    expected_ids = [
        f"{source}_{index}"
        for index in range(len(chunks))
    ]

    existing_documents = dict(
        zip(existing["ids"], existing["documents"])
    )

    index_is_current = (
        existing_documents
        == dict(zip(expected_ids, chunks))
    )

    if not index_is_current:
        embeddings = generate_embeddings(
            chunks,
            embedding_model,
        )

        # Update existing records and insert new records
        add_documents(
            collection=collection,
            chunks=chunks,
            embeddings=embeddings,
            source=source,
        )

        expected_ids = [
            f"{source}_{index}"
            for index in range(len(chunks))
        ]

        existing_ids = collection.get(
            where={"source": source},
            include=[],
        )["ids"]

        # Identify obsolete chunks
        stale_ids = [
            chunk_id
            for chunk_id in existing_ids
            if chunk_id not in expected_ids
        ]

        # Delete only obsolete chunks
        if stale_ids:
            collection.delete(ids=stale_ids)

    # 5. Initialize the LLM client
    client = create_llm_client()

    try:
        llm_model = os.getenv("OPENROUTER_MODEL")

        if not llm_model:
            raise ValueError("OPENROUTER_MODEL is not configured.")

        # 6. Store shared components
        app.state.chunks = chunks
        app.state.embedding_model = embedding_model
        app.state.collection = collection
        app.state.llm_client = client
        app.state.llm_model = llm_model

        yield

    finally:
        client.close()