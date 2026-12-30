
from app.ingestion.loader import load_text_file
from app.chunking.recursive_chunker import recursive_split


def main():
    # 1. Load the employee policy document
    document_data = load_text_file("data/raw/employee_policy.txt")
    document = document_data["content"]
    print("Document loaded successfully.", len(document), "characters.", "Source:", document_data["metadata"]["source"], "\n", document)  # Display the first 100 characters of the document

    # 2. Configure recursive chunking
    separators = ["\n\n", "\n", ". ", " ", ""]
    chunk_size = 200

    # 3. Generate chunks
    chunks = recursive_split(
        text=document,
        separators=separators,
        chunk_size=chunk_size,
    )

    # 4. Display results
    print(f"Total chunks++++++++++: {len(chunks)}")

    for index, chunk in enumerate(chunks):
        print(f"\nChunk {index + 1}")
        print(f"Length: {len(chunk)}")
        print(chunk)


if __name__ == "__main__":
    main()
