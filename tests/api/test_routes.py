
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from openai import RateLimitError, APIConnectionError, APIStatusError
import httpx
from app.api.routes import router


@pytest.fixture
def client():
    """Create a lightweight API test application."""

    test_app = FastAPI()
    test_app.include_router(router, prefix="/api/v1")

    # Inject dummy shared dependencies.
    test_app.state.chunks = ["Annual leave is 20 days."]
    test_app.state.embedding_model = object()
    test_app.state.collection = object()
    test_app.state.llm_client = object()
    test_app.state.llm_model = "test-model"

    return TestClient(test_app)

@pytest.fixture
def readiness_client():
    """Create a lightweight app containing the readiness endpoint."""

    from app.main import app as main_app

    test_app = FastAPI()
    test_app.include_router(main_app.router)

    return TestClient(test_app)

def test_query_returns_successful_response(client, monkeypatch):
    """Verify that a valid query returns a generated answer."""

    from app.api import routes

    monkeypatch.setattr(
        routes,
        "hybrid_retrieve",
        lambda **kwargs: [
            {
                "chunk": "Annual leave is 20 days.",
                "metadata": {"source": "employee_policy.txt"},
            }
        ],
    )

    monkeypatch.setattr(
        routes,
        "generate_answer",
        lambda **kwargs: {
            "answer": "Employees receive 20 days of annual leave.",
            "sources": ["employee_policy.txt"],
            "abstained": False,
        },
    )

    response = client.post(
        "/api/v1/query",
        json={"query": "How many annual leave days do employees receive?"},
    )

    assert response.status_code == 200
    assert response.json()["answer"] == (
        "Employees receive 20 days of annual leave."
    )
    assert response.json()["abstained"] is False
    assert response.json()["sources"] == ["employee_policy.txt"]


def test_query_rejects_whitespace_input(client):
    """Verify that whitespace-only queries are rejected."""

    response = client.post(
        "/api/v1/query",
        json={"query": "   "},
    )

    assert response.status_code == 422


def test_query_returns_500_when_retrieval_fails(client, monkeypatch, caplog):
    """Verify that retrieval failures return a controlled API error."""

    from app.api import routes

    def raise_retrieval_error(**kwargs):
        raise RuntimeError("Database connection failed.")

    monkeypatch.setattr(
        routes,
        "hybrid_retrieve",
        raise_retrieval_error,
    )

    response = client.post(
        "/api/v1/query",
        json={"query": "How many annual leave days do employees receive?"},
    )

    assert response.status_code == 500
    assert response.json()["detail"] == "Document retrieval failed."

    assert "Document retrieval failed." in caplog.text
    assert "Database connection failed." in caplog.text


def test_query_returns_429_when_llm_rate_limit_exceeded(client, monkeypatch, caplog):
    """Verify that LLM rate limits return HTTP 429."""

    from app.api import routes

    monkeypatch.setattr(
        routes,
        "hybrid_retrieve",
        lambda **kwargs: [
            {
                "chunk": "Annual leave is 20 days.",
                "metadata": {"source": "employee_policy.txt"},
            }
        ],
    )

    def raise_rate_limit(**kwargs):
        raise RateLimitError(
            message="Rate limit exceeded",
            response=httpx.Response(
                429,
                request=httpx.Request("POST", "https://example.com"),
            ),
            body={"error": "Rate limit exceeded"},
        )

    monkeypatch.setattr(
        routes,
        "generate_answer",
        raise_rate_limit,
    )

    response = client.post(
        "/api/v1/query",
        json={"query": "How many annual leave days do employees receive?"},
    )

    assert response.status_code == 429
    assert response.json()["detail"] == (
        "LLM service rate limit exceeded. Try again later."
    )
    assert "LLM rate limit exceeded." in caplog.text


def test_query_returns_503_when_llm_connection_fails(client, monkeypatch, caplog):
    """Verify that LLM connection failures return HTTP 503."""

    from app.api import routes

    monkeypatch.setattr(
        routes,
        "hybrid_retrieve",
        lambda **kwargs: [
            {
                "chunk": "Annual leave is 20 days.",
                "metadata": {"source": "employee_policy.txt"},
            }
        ],
    )

    def raise_connection_error(**kwargs):
        raise APIConnectionError(
            request=httpx.Request("POST", "https://example.com"),
        )

    monkeypatch.setattr(
        routes,
        "generate_answer",
        raise_connection_error,
    )

    response = client.post(
        "/api/v1/query",
        json={"query": "How many annual leave days do employees receive?"},
    )

    assert response.status_code == 503
    assert response.json()["detail"] == (
        "LLM service is temporarily unavailable."
    )
    assert "LLM service is temporarily unavailable." in caplog.text


def test_query_returns_502_when_llm_api_fails(client, monkeypatch, caplog):
    """Verify that LLM API errors return HTTP 502."""

    from app.api import routes

    monkeypatch.setattr(
        routes,
        "hybrid_retrieve",
        lambda **kwargs: [
            {
                "chunk": "Annual leave is 20 days.",
                "metadata": {"source": "employee_policy.txt"},
            }
        ],
    )

    def raise_api_error(**kwargs):
        raise APIStatusError(
            message="Internal server error",
            response=httpx.Response(
                500,
                request=httpx.Request("POST", "https://example.com"),
            ),
            body={"error": "Internal server error"},
        )

    monkeypatch.setattr(
        routes,
        "generate_answer",
        raise_api_error,
    )

    response = client.post(
        "/api/v1/query",
        json={"query": "How many annual leave days do employees receive?"},
    )

    assert response.status_code == 502
    assert response.json()["detail"] == (
        "LLM service returned an error."
    )
    assert "LLM service returned an error." in caplog.text

def test_query_returns_500_when_generation_fails_unexpectedly(
    client, monkeypatch, caplog
):
    """Verify unexpected generation failures return HTTP 500 and are logged."""

    from app.api import routes

    monkeypatch.setattr(
        routes,
        "hybrid_retrieve",
        lambda **kwargs: [
            {
                "chunk": "Annual leave is 20 days.",
                "metadata": {"source": "employee_policy.txt"},
            }
        ],
    )

    def raise_generation_error(**kwargs):
        raise RuntimeError("Unexpected generation failure.")

    monkeypatch.setattr(
        routes,
        "generate_answer",
        raise_generation_error,
    )

    response = client.post(
        "/api/v1/query",
        json={"query": "How many annual leave days do employees receive?"},
    )

    assert response.status_code == 500
    assert response.json()["detail"] == "Answer generation failed."
    assert "Unexpected answer generation failure." in caplog.text
    assert "Unexpected generation failure." in caplog.text

def test_readiness_returns_200_when_all_components_are_initialized(
    readiness_client,
):
    """Verify readiness when all RAG components are available."""

    app = readiness_client.app

    app.state.chunks = ["Annual leave is 20 days."]
    app.state.embedding_model = object()
    app.state.collection = object()
    app.state.llm_client = object()
    app.state.llm_model = "test-model"

    response = readiness_client.get("/ready")

    assert response.status_code == 200
    assert response.json() == {"status": "ready"}

def test_readiness_returns_503_when_components_are_missing(
    readiness_client,
):
    """Verify readiness fails when RAG components are unavailable."""

    app = readiness_client.app

    # Simulate incomplete application initialization.
    app.state.chunks = ["Annual leave is 20 days."]
    app.state.embedding_model = object()
    app.state.collection = None
    app.state.llm_client = object()
    app.state.llm_model = "test-model"

    response = readiness_client.get("/ready")

    assert response.status_code == 503
    assert response.json()["detail"]["status"] == "not_ready"
    assert "collection" in response.json()["detail"]["missing_components"]

def test_readiness_reports_all_missing_components(readiness_client):
    """Verify all unavailable RAG components are reported."""

    app = readiness_client.app

    app.state.chunks = None
    app.state.embedding_model = None
    app.state.collection = None
    app.state.llm_client = None
    app.state.llm_model = None

    response = readiness_client.get("/ready")

    assert response.status_code == 503

    missing = response.json()["detail"]["missing_components"]

    assert set(missing) == {
        "chunks",
        "embedding_model",
        "collection",
        "llm_client",
        "llm_model",
    }