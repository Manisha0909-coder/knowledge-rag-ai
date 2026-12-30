from app.ingestion.loader import load_text_file
from app.chunking.text_chunker import chunk_text

document = load_text_file("data/raw/employee_policy.txt")

chunks = chunk_text(
    document["content"],
    chunk_size=200,
    chunk_overlap=40,
)

for index, chunk in enumerate(chunks, start=1):
    print(f"\n--- Chunk {index} ---")
    print(chunk)

print(f"\nTotal chunks: {len(chunks)}")

# Edge-case checks
assert chunk_text("") == []
assert chunk_text("   ") == []

try:
    chunk_text("hello", chunk_size=0)
except ValueError:
    print("Invalid chunk size handled correctly.")

try:
    chunk_text("hello", chunk_size=10, chunk_overlap=10)
except ValueError:
    print("Invalid overlap handled correctly.")
print("\nChunk size validation:")

for index, chunk in enumerate(chunks, start=1):
    print(f"Chunk {index}: {len(chunk)} characters")

    assert len(chunk) <= 200, (
        f"Chunk {index} exceeds the configured chunk size"
    )

print("All chunks satisfy the size limit.")