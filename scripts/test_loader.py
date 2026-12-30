from app.ingestion.loader import load_text_file


document = load_text_file("data/raw/employee_policy.txt")

print("Document source:", document["metadata"]["source"])
print("File type:", document["metadata"]["file_type"])
print("\nExtracted content:\n")
print(document["content"])