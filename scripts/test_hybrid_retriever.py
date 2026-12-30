from app.ingestion.loader import load_text_file
from app.chunking.text_chunker import chunk_text
from app.embeddings.embedding_model import load_embedding_model
from app.retrieval.vector_store import get_vector_collection
from app.retrieval.hybrid_retriever import hybrid_retrieve


# 1. Load the employee policy
document = load_text_file("data/raw/employee_policy.txt")

# 2. Generate chunks for BM25
chunks = chunk_text(document["content"])

# 3. Load the embedding model
model = load_embedding_model()

# 4. Connect to the existing ChromaDB collection
collection = get_vector_collection()

# 5. Define the query
query = "How many vacation days do employees receive?"

# 6. Perform hybrid retrieval
results = hybrid_retrieve(
    query=query,
    collection=collection,
    chunks=chunks,
    model=model,
    top_k=3,
    candidate_k=10,
)

print("\nUser query:", query)
print("\nHybrid Retrieval Results:")

for index, result in enumerate(results, start=1):
    print(f"\nRank: {index}")
    print(f"RRF Score: {result['rrf_score']:.6f}")
    print(f"Source: {result['metadata'].get('source')}")
    print(f"Chunk: {result['chunk']}")

assert len(results) <= 3

if results:
    assert all(
        results[i]["rrf_score"] >= results[i + 1]["rrf_score"]
        for i in range(len(results) - 1)
    )

print("\nHybrid retrieval validation successful!")
