"""Build-time only: pre-builds the ChromaDB index for the shipped
document using the exact same chunking the app's lifespan uses, so on
container start the index-freshness check in app.api.dependencies.lifespan
finds it already current and skips re-embedding."""

from app.ingestion.loader import load_text_file
from app.chunking.text_chunker import chunk_text
from app.embeddings.embedding_model import load_embedding_model, generate_embeddings
from app.retrieval.vector_store import get_vector_collection, add_documents

SOURCE_PATH = "data/raw/employee_policy.txt"


def main():
    document = load_text_file(SOURCE_PATH)
    chunks = chunk_text(document["content"])
    source = document["metadata"]["source"]

    model = load_embedding_model()
    embeddings = generate_embeddings(chunks, model)

    collection = get_vector_collection()
    add_documents(
        collection=collection,
        chunks=chunks,
        embeddings=embeddings,
        source=source,
    )

    print(f"Baked {len(chunks)} chunks from {source} into the vector index.")


if __name__ == "__main__":
    main()
