import numpy as np


def cosine_similarity(
    embedding_a: list[float],
    embedding_b: list[float],
) -> float:
    """
    Calculate cosine similarity between two embeddings.
    """

    vector_a = np.array(embedding_a)
    vector_b = np.array(embedding_b)

    if vector_a.shape != vector_b.shape:
        raise ValueError("Embeddings must have the same dimensions.")

    norm_a = np.linalg.norm(vector_a)
    norm_b = np.linalg.norm(vector_b)

    if norm_a == 0 or norm_b == 0:
        raise ValueError("Cannot compare zero vectors.")

    similarity = np.dot(vector_a, vector_b) / (norm_a * norm_b)

    return float(similarity)