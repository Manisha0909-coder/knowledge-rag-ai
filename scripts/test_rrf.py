from app.retrieval.hybrid_retriever import reciprocal_rank_fusion


semantic_results = [
    {"chunk": "Annual leave policy", "similarity": 0.90},
    {"chunk": "Sick leave policy", "similarity": 0.75},
    {"chunk": "Holiday policy", "similarity": 0.60},
]

bm25_results = [
    {"chunk": "Sick leave policy", "score": 0.95},
    {"chunk": "Annual leave policy", "score": 0.80},
    {"chunk": "Holiday policy", "score": 0.50},
]

results = reciprocal_rank_fusion(
    ranked_lists=[semantic_results, bm25_results],
)

print("\nRRF Combined Results:")

for index, result in enumerate(results, start=1):
    print(f"\nRank: {index}")
    print(f"RRF Score: {result['rrf_score']:.6f}")
    print(f"Chunk: {result['chunk']}")

assert len(results) == 3
assert results[0]["chunk"] == "Annual leave policy"
assert results[1]["chunk"] == "Sick leave policy"

print("\nRRF validation successful!")
