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

# 1. Load document
document = load_text_file("data/raw/employee_policy.txt")

# 2. Split document into chunks
chunks = chunk_text(document["content"])

# 3. Generate embeddings
model = load_embedding_model()
embeddings = generate_embeddings(chunks, model)

# 4. Get ChromaDB collection
collection = get_vector_collection()

# 5. Store chunks and embeddings
add_documents(
    collection=collection,
    chunks=chunks,
    embeddings=embeddings,
    source=document["metadata"]["source"],
)

print("Collection name:", collection.name)
print("Stored documents:", collection.count())
print("Chunks generated:", len(chunks))

print("\nDocument ingestion successful!")
# 6. Retrieve stored records
stored_data = collection.get(
    include=["documents", "metadatas"]
)

print("\nStored record verification:")

for chunk_id, document, metadata in zip(
    stored_data["ids"],
    stored_data["documents"],
    stored_data["metadatas"],
):
    print(f"\nChunk ID: {chunk_id}")
    print(f"Text: {document[:150]}...")
    print(f"Metadata: {metadata}")

for index, document_text in enumerate(
    stored_data["documents"]
):
    print(f"\nChunk {index + 1}:")
    print("Text:", document_text[:100])
    print("Metadata:", stored_data["metadatas"][index])
