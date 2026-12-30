import chromadb

def add_documents(
    collection,
    chunks: list[str],
    embeddings: list[list[float]],
    source: str,
):
    """
    Store document chunks and their embeddings in ChromaDB.
    """

    if len(chunks) != len(embeddings):
        raise ValueError(
            "Number of chunks and embeddings must match."
        )

    if not chunks:
        return

    ids = [
        f"{source}_{index}"
        for index in range(len(chunks))
    ]

    metadatas = [
        {"source": source}
        for _ in chunks
    ]

    collection.upsert(
        ids=ids,
        documents=chunks,
        embeddings=embeddings,
        metadatas=metadatas,
    )

def get_vector_collection(
    collection_name: str = "employee_policies",
):
    """
    Initialize a persistent ChromaDB client
    and return the requested collection.
    """

    client = chromadb.PersistentClient(
        path="data/chroma_db"
    )

    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )

    return collection
