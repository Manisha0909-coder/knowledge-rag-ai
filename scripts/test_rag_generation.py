
import os

from app.ingestion.loader import load_text_file
from app.chunking.text_chunker import chunk_text
from app.embeddings.embedding_model import load_embedding_model
from app.retrieval.vector_store import get_vector_collection
from app.retrieval.hybrid_retriever import hybrid_retrieve
from app.generation.llm_client import create_llm_client
from app.generation.generator import generate_answer
from app.evaluation.answer_evaluator import evaluate_answer


# 1. Load the employee policy
document = load_text_file("data/raw/employee_policy.txt")

# 2. Generate chunks for BM25
chunks = chunk_text(document["content"])

# 3. Load embedding model
embedding_model = load_embedding_model()

# 4. Connect to ChromaDB
collection = get_vector_collection()

# 5. Configure LLM
client = create_llm_client()
llm_model = os.getenv("OPENROUTER_MODEL")

if not llm_model:
    raise ValueError("OPENROUTER_MODEL is not configured.")

# 6. Define query
# query = "How many vacation days do employees receive?"
query = "What is the company's maternity leave policy?"

# 7. Retrieve relevant chunks
retrieved_chunks = hybrid_retrieve(
    query=query,
    collection=collection,
    chunks=chunks,
    model=embedding_model,
    top_k=3,
    candidate_k=10,
)

print("\nUser Query:", query)
print("\nRetrieved Chunks:", len(retrieved_chunks))

# 8. Generate answer
result = generate_answer(
    query=query,
    retrieved_chunks=retrieved_chunks,
    client=client,
    model=llm_model,
)

print("\nGenerated Answer:")
print(result["answer"])

print("\nSources:")
for source in result["sources"]:
    print("-", source)

print("\nAbstained:", result["abstained"])

# 9. Evaluate generated answer
if query == "How many vacation days do employees receive?":
    expected_facts = ["20 days"]
else:
    expected_facts = []

evaluation = evaluate_answer(
    answer=result["answer"],
    expected_facts=expected_facts,
    abstained=result["abstained"]
)

print("\nAnswer Evaluation:")
print("Passed:", evaluation["passed"])
print("Fact Coverage:", evaluation["fact_coverage"])
print("Matched Facts:", evaluation["matched_facts"])
print("Missing Facts:", evaluation["missing_facts"])