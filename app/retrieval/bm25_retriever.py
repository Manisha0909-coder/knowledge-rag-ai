import re
from rank_bm25 import BM25Okapi


def tokenize(text: str) -> list[str]:
    """
    Convert text into lowercase tokens.
    """
    return re.findall(r"\b\w+\b", text.lower())


def retrieve_bm25(
    query: str,
    chunks: list[str],
    top_k: int = 3,
) -> list[dict]:
    """
    Retrieve relevant chunks using BM25 keyword search.
    """

    if not query.strip():
        raise ValueError("Query cannot be empty.")

    if top_k <= 0:
        raise ValueError("top_k must be positive.")

    if not chunks:
        return []

    tokenized_chunks = [
        tokenize(chunk)
        for chunk in chunks
    ]

    tokenized_query = tokenize(query)

    if not tokenized_query:
        return []

    bm25 = BM25Okapi(tokenized_chunks)

    scores = bm25.get_scores(tokenized_query)

    ranked_results = sorted(
        zip(chunks, scores),
        key=lambda item: item[1],
        reverse=True,
    )

    return [
        {
            "chunk": chunk,
            "score": float(score),
        }
        for chunk, score in ranked_results[:top_k]
    ]
