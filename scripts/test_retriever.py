from app.embeddings.embedding_model import load_embedding_model
from app.retrieval.vector_store import get_vector_collection
from app.retrieval.retriever import retrieve_relevant_chunks

# 1. Load the existing embedding model
model = load_embedding_model()

# 2. Connect to the existing ChromaDB collection
collection = get_vector_collection()

# 3. User query
query = "How many vacation days do employees receive?"

# 4. Retrieve relevant chunks from ChromaDB
results = retrieve_relevant_chunks(
    query=query,
    collection=collection,
    model=model,
    top_k=3,
    where={"source": "it_security_policy.txt"},
)

print("\nUser query:", query)
print("\nRetrieved results:")

for index, result in enumerate(results, start=1):
    print(f"\nRank: {index}")
    print(f"Similarity: {result['similarity']:.4f}")
    print(f"Source: {result['metadata']['source']}")
    print(f"Chunk: {result['chunk']}")

assert len(results) <= 3

if results:
    assert all(
        results[i]["similarity"] >= results[i + 1]["similarity"]
        for i in range(len(results) - 1)
    )

assert results == [], "Expected no results for unmatched source."
print("Metadata filtering validation successful!")