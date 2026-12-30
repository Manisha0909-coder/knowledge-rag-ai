from app.retrieval.retriever import retrieve_relevant_chunks
from app.retrieval.bm25_retriever import retrieve_bm25


def reciprocal_rank_fusion(
    ranked_lists: list[list[dict]],
    k: int = 60,
) -> list[dict]:
    """Combine ranked result lists using RRF."""

    if k <= 0:
        raise ValueError("k must be positive.")

    fused_scores = {}
    chunk_metadata = {}

    for ranked_list in ranked_lists:
        for rank, result in enumerate(ranked_list, start=1):
            chunk = result["chunk"]

            fused_scores[chunk] = (
                fused_scores.get(chunk, 0) + 1 / (k + rank)
            )

            metadata = result.get("metadata")
            if metadata:
                chunk_metadata.setdefault(chunk, {}).update(metadata)

    ranked_results = sorted(
        fused_scores.items(),
        key=lambda item: item[1],
        reverse=True,
    )

    return [
        {
            "chunk": chunk,
            "rrf_score": score,
            "metadata": chunk_metadata.get(chunk, {}),
        }
        for chunk, score in ranked_results
    ]


def hybrid_retrieve(
    query: str,
    collection,
    chunks: list[str],
    model,
    top_k: int = 3,
    candidate_k: int = 10,
) -> list[dict]:
    """
    Retrieve and combine semantic and keyword search results.
    """

    if not query.strip():
        raise ValueError("Query cannot be empty.")

    if top_k <= 0 or candidate_k <= 0:
        raise ValueError("top_k and candidate_k must be positive.")

    # 1. Semantic retrieval
    semantic_results = retrieve_relevant_chunks(
        query=query,
        collection=collection,
        model=model,
        top_k=candidate_k,
    )

    # 2. Keyword retrieval
    keyword_results = retrieve_bm25(
        query=query,
        chunks=chunks,
        top_k=candidate_k,
    )

    # 3. Combine rankings using RRF
    fused_results = reciprocal_rank_fusion(
        ranked_lists=[
            semantic_results,
            keyword_results,
        ]
    )

    # 4. Return final Top-K results
    return fused_results[:top_k]