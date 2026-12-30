from app.chunking.text_chunker import chunk_text
from app.embeddings.embedding_model import (
    load_embedding_model,
    generate_embeddings,
)

# Sample document
text = """
Employees receive 20 days of paid annual leave every calendar year.

Employees receive 10 days of sick leave annually.
"""

# Create chunks
chunks = chunk_text(text)

# Load embedding model
model = load_embedding_model()

# Generate embeddings
embeddings = generate_embeddings(chunks, model)

print("Total chunks:", len(chunks))
print("Total embeddings:", len(embeddings))

for index, embedding in enumerate(embeddings, start=1):
    print(f"Chunk {index} embedding dimensions:", len(embedding))

assert len(chunks) == len(embeddings)
assert all(len(embedding) == 384 for embedding in embeddings)

print("\nEmbedding validation successful!")