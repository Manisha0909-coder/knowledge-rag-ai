
import json

from app.chunking.text_chunker import chunk_text
from app.embeddings.embedding_model import (
    load_embedding_model,
    generate_embeddings,
)
from app.retrieval.vector_store import (
    get_vector_collection,
    add_documents,
)
from app.retrieval.retriever import retrieve_relevant_chunks
from app.retrieval.bm25_retriever import retrieve_bm25
from app.retrieval.hybrid_retriever import hybrid_retrieve
from app.evaluation.metrics import (
    precision_at_k,
    recall_at_k,
    mean_reciprocal_rank,
)


CHUNK_SIZE = 200
TOP_K = 2
SOURCE = "employee_policy.txt"

OVERLAP_CONFIGURATIONS = [0, 20, 40]


def main():

    # 1. Load evaluation dataset
    with open(
        "data/evaluation/retrieval_ground_truth.json",
        encoding="utf-8",
    ) as file:
        evaluation_data = json.load(file)

    # 2. Load employee policy
    with open(
        "data/raw/employee_policy.txt",
        encoding="utf-8",
    ) as file:
        document = file.read()

    # 3. Load embedding model once
    model = load_embedding_model()

    experiment_results = {}

    # 4. Run experiments for each overlap value
    for overlap in OVERLAP_CONFIGURATIONS:

        print("\n" + "=" * 60)
        print(f"CHUNK OVERLAP EXPERIMENT: {overlap}")
        print("=" * 60)

        # Generate chunks for this overlap
        chunks = chunk_text(
            document,
            chunk_size=CHUNK_SIZE,
            chunk_overlap=overlap,
        )

        print(f"Chunk size: {CHUNK_SIZE}")
        print(f"Overlap: {overlap}")
        print(f"Total chunks: {len(chunks)}")

        # Map ground-truth chunk IDs to current chunks.
        # The numeric suffix represents the original chunk index.
        relevant_chunks_by_query = {}

        for item in evaluation_data:
            relevant_chunks = set()

            for chunk_id in item["relevant_chunk_ids"]:
                chunk_index = int(chunk_id.rsplit("_", 1)[1])

                if chunk_index >= len(chunks):
                    raise ValueError(
                        f"Ground-truth chunk index {chunk_index} "
                        f"does not exist for overlap {overlap}."
                    )

                relevant_chunks.add(chunks[chunk_index])

            relevant_chunks_by_query[item["query"]] = relevant_chunks

        # 5. Create a separate ChromaDB collection
        collection_name = f"employee_policy_overlap_{overlap}"

        collection = get_vector_collection(collection_name)

        # Remove previous documents from this experiment
        existing = collection.get(
            where={"source": SOURCE}
        )

        if existing["ids"]:
            collection.delete(ids=existing["ids"])

        # Generate and store embeddings
        embeddings = generate_embeddings(chunks, model)

        add_documents(
            collection=collection,
            chunks=chunks,
            embeddings=embeddings,
            source=SOURCE,
        )

        # 6. Define retrieval methods
        retrieval_methods = {
            "Semantic": lambda query: retrieve_relevant_chunks(
                query=query,
                collection=collection,
                model=model,
                top_k=TOP_K,
            ),
            "BM25": lambda query: retrieve_bm25(
                query=query,
                chunks=chunks,
                top_k=TOP_K,
            ),
            "Hybrid": lambda query: hybrid_retrieve(
                query=query,
                collection=collection,
                chunks=chunks,
                model=model,
                top_k=TOP_K,
                candidate_k=10,
            ),
        }

        # 7. Evaluate each retrieval method
        for method_name, retrieve in retrieval_methods.items():

            precision_scores = []
            recall_scores = []
            reciprocal_ranks = []

            for item in evaluation_data:

                query = item["query"]
                relevant_chunks = relevant_chunks_by_query[query]

                results = retrieve(query)

                retrieved_chunks = [
                    result["chunk"] for result in results
                ]

                precision = precision_at_k(
                    retrieved_chunks,
                    relevant_chunks,
                    k=TOP_K,
                )

                recall = recall_at_k(
                    retrieved_chunks,
                    relevant_chunks,
                    k=TOP_K,
                )

                mrr = mean_reciprocal_rank(
                    retrieved_chunks,
                    relevant_chunks,
                )

                precision_scores.append(precision)
                recall_scores.append(recall)
                reciprocal_ranks.append(mrr)

            total_queries = len(evaluation_data)

            experiment_results[(overlap, method_name)] = {
                "precision": sum(precision_scores) / total_queries,
                "recall": sum(recall_scores) / total_queries,
                "mrr": sum(reciprocal_ranks) / total_queries,
            }

    # 8. Print comparison table
    print("\n" + "=" * 85)
    print("FINAL CHUNK OVERLAP COMPARISON")
    print("=" * 85)

    print(
        f"{'Overlap':<12}"
        f"{'Method':<12}"
        f"{'Precision@{TOP_K}':<18}"
        f"{'Recall@{TOP_K}':<15}"
        f"{'MRR':<10}"
    )

    print("-" * 85)

    for overlap in OVERLAP_CONFIGURATIONS:
        for method_name in ["Semantic", "BM25", "Hybrid"]:

            metrics = experiment_results[(overlap, method_name)]

            print(
                f"{overlap:<12}"
                f"{method_name:<12}"
                f"{metrics['precision']:<18.4f}"
                f"{metrics['recall']:<15.4f}"
                f"{metrics['mrr']:<10.4f}"
            )

    print("=" * 85)


if __name__ == "__main__":
    main()
