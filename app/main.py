
from fastapi import FastAPI, Request, HTTPException

from app.api.routes import router
from app.api.dependencies import lifespan


app = FastAPI(
    title="Knowledge RAG API",
    description="A Retrieval-Augmented Generation API with hybrid retrieval.",
    version="1.0.0",
    lifespan=lifespan,
)

app.include_router(
    router,
    prefix="/api/v1",
    tags=["RAG"],
)


@app.get("/")
def root():
    return {
        "message": "Knowledge RAG API is running."
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy"
    }

@app.get("/ready")
def readiness_check(request: Request):
    required_components = [
        "chunks",
        "embedding_model",
        "collection",
        "llm_client",
        "llm_model",
    ]

    missing_components = [
        component
        for component in required_components
        if not getattr(request.app.state, component, None)
    ]

    if missing_components:
        raise HTTPException(
            status_code=503,
            detail={
                "status": "not_ready",
                "missing_components": missing_components,
            },
        )

    return {
        "status": "ready"
    }