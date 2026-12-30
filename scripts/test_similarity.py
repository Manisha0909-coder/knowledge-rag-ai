from app.embeddings.embedding_model import (
    load_embedding_model,
    generate_embeddings,
)
from app.retrieval.similarity import cosine_similarity


model = load_embedding_model()

texts = [
    "Employees receive 20 days of annual leave.",
    "Workers get 20 vacation days every year.",
    "The company provides health insurance.",
]

embeddings = generate_embeddings(texts, model)

similarity_1 = cosine_similarity(
    embeddings[0],
    embeddings[1],
)

similarity_2 = cosine_similarity(
    embeddings[0],
    embeddings[2],
)

print("Annual leave vs vacation days:", similarity_1)
print("Annual leave vs health insurance:", similarity_2)

assert similarity_1 > similarity_2

print("\nCosine similarity validation successful!")