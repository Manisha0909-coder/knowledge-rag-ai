import logging

from fastapi import APIRouter, Request, HTTPException
from openai import APIError, APIConnectionError, APITimeoutError, RateLimitError

from app.api.schemas import QueryRequest, QueryResponse
from app.retrieval.hybrid_retriever import hybrid_retrieve
from app.generation.generator import generate_answer

router = APIRouter()
logger = logging.getLogger(__name__)

@router.post("/query", response_model=QueryResponse)
def query_rag(request: Request, payload: QueryRequest):
    """Accept a question and return a RAG-generated answer."""

    # Retrieve shared components
    chunks = request.app.state.chunks
    embedding_model = request.app.state.embedding_model
    collection = request.app.state.collection
    client = request.app.state.llm_client
    llm_model = request.app.state.llm_model

    # 1. Retrieve relevant chunks
    try:
        retrieved_chunks = hybrid_retrieve(
            query=payload.query,
            collection=collection,
            chunks=chunks,
            model=embedding_model,
            top_k=3,
            candidate_k=10,
        )
    except Exception:
        logger.exception("Document retrieval failed.")
        raise HTTPException(
            status_code=500,
            detail="Document retrieval failed.",
        )

    # 2. Generate answer
    try:
        result = generate_answer(
            query=payload.query,
            retrieved_chunks=retrieved_chunks,
            client=client,
            model=llm_model,
        )

    except RateLimitError:
        logger.exception("LLM rate limit exceeded.")
        raise HTTPException(
            status_code=429,
            detail="LLM service rate limit exceeded. Try again later.",
        )

    except (APIConnectionError, APITimeoutError):
        logger.exception("LLM service is temporarily unavailable.")
        raise HTTPException(
            status_code=503,
            detail="LLM service is temporarily unavailable.",
        )

    except APIError:
        logger.exception("LLM service returned an error.")
        raise HTTPException(
            status_code=502,
            detail="LLM service returned an error.",
        )

    except Exception:
        logger.exception("Unexpected answer generation failure.")
        raise HTTPException(
            status_code=500,
            detail="Answer generation failed.",
        )
    # 3. Return structured response
    return QueryResponse(
        answer=result["answer"],
        sources=result["sources"],
        abstained=result["abstained"],
    )
