from app.evaluation.metrics import (
    precision_at_k,
    recall_at_k,
    mean_reciprocal_rank,
)


retrieved_chunks = [
    "Annual leave policy",
    "Sick leave policy",
    "Public holidays",
]

relevant_chunks = {
    "Annual leave policy",
    "Public holidays",
}

precision = precision_at_k(
    retrieved_chunks,
    relevant_chunks,
    k=3,
)

recall = recall_at_k(
    retrieved_chunks,
    relevant_chunks,
    k=3,
)

mrr = mean_reciprocal_rank(
    retrieved_chunks,
    relevant_chunks,
)

print("Precision@3:", precision)
print("Recall@3:", recall)
print("MRR:", mrr)

assert precision == 2 / 3
assert recall == 1.0
assert mrr == 1.0

print("\nEvaluation metrics validation successful!")
