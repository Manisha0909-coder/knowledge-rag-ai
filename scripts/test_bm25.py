from app.ingestion.loader import load_text_file
from app.chunking.text_chunker import chunk_text
from app.retrieval.bm25_retriever import retrieve_bm25


# 1. Load employee policy
document = load_text_file("data/raw/employee_policy.txt")

# 2. Split document into chunks
chunks = chunk_text(document["content"])

# 3. Search query
query = "annual leave days"

# 4. Retrieve using BM25
results = retrieve_bm25(
    query=query,
    chunks=chunks,
    top_k=3,
)

print("\nUser query:", query)
print("\nBM25 Retrieved Results:")

for index, result in enumerate(results, start=1):
    print(f"\nRank: {index}")
    print(f"BM25 Score: {result['score']:.4f}")
    print(f"Chunk: {result['chunk']}")

assert len(results) <= 3

if results:
    assert all(
        results[i]["score"] >= results[i + 1]["score"]
        for i in range(len(results) - 1)
    )

print("\nBM25 retrieval validation successful!")
