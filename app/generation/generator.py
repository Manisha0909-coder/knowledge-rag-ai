
from openai import OpenAI


ABSTENTION_MESSAGE = (
    "I don't have enough information in the provided documents "
    "to answer this question."
)


def build_context(retrieved_chunks: list[dict]) -> str:
    """Build context from retrieved chunks."""

    if not retrieved_chunks:
        return ""

    return "\n\n".join(
        f"[Source: {result.get('metadata', {}).get('source', 'Unknown')}]\n"
        f"{result['chunk']}"
        for result in retrieved_chunks
    )


def generate_answer(
    query: str,
    retrieved_chunks: list[dict],
    client: OpenAI,
    model: str,
) -> dict:
    """
    Generate a grounded answer using retrieved document chunks.
    """

    if not query.strip():
        raise ValueError("Query cannot be empty.")

    if not model.strip():
        raise ValueError("Model name cannot be empty.")

    if not retrieved_chunks:
        return {
            "answer": ABSTENTION_MESSAGE,
            "sources": [],
            "abstained": True,
        }

    context = build_context(retrieved_chunks)

    system_prompt = """
    You are a document question-answering assistant.

    Answer the user's question using ONLY the provided context.

    Rules:
    1. Do not use external knowledge.
    2. Do not invent facts or missing information.
    3. If the context does not contain enough information,
       respond exactly with:
       I don't have enough information in the provided documents
       to answer this question.
    4. Keep answers clear and concise.
    """

    user_prompt = f"""
    Context:
    {context}

    Question:
    {query}

    Answer:
    """

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0,
    )

    answer = response.choices[0].message.content or ""

    abstained = ABSTENTION_MESSAGE in answer

    sources = list({
        result.get("metadata", {}).get("source", "Unknown")
        for result in retrieved_chunks
    })

    return {
        "answer": answer,
        "sources": sources,
        "abstained": abstained,
    }
