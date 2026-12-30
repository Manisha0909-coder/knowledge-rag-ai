def precision_at_k(
    retrieved_chunks: list[str],
    relevant_chunks: set[str],
    k: int,
) -> float:
    """Calculate Precision@K."""

    if k <= 0:
        raise ValueError("k must be positive.")

    top_k_chunks = retrieved_chunks[:k]

    if not top_k_chunks:
        return 0.0

    relevant_count = sum(
        chunk in relevant_chunks
        for chunk in top_k_chunks
    )

    return relevant_count / k


def recall_at_k(
    retrieved_chunks: list[str],
    relevant_chunks: set[str],
    k: int,
) -> float:
    """Calculate Recall@K."""

    if k <= 0:
        raise ValueError("k must be positive.")

    if not relevant_chunks:
        return 0.0

    top_k_chunks = retrieved_chunks[:k]

    relevant_count = sum(
        chunk in relevant_chunks
        for chunk in top_k_chunks
    )

    return relevant_count / len(relevant_chunks)


def mean_reciprocal_rank(
    retrieved_chunks: list[str],
    relevant_chunks: set[str],
) -> float:
    """Calculate Reciprocal Rank for a single query."""

    for rank, chunk in enumerate(retrieved_chunks, start=1):
        if chunk in relevant_chunks:
            return 1 / rank

    return 0.0
