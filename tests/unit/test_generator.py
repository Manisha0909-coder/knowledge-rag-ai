
from unittest.mock import MagicMock

import pytest

from app.generation.generator import (
    ABSTENTION_MESSAGE,
    build_context,
    generate_answer,
)


@pytest.fixture
def retrieved_chunks():
    return [
        {
            "chunk": "Employees receive 20 days of annual leave.",
            "metadata": {"source": "employee_policy.txt"},
        },
        {
            "chunk": "Employees receive 10 days of sick leave.",
            "metadata": {"source": "employee_policy.txt"},
        },
    ]


@pytest.fixture
def mock_client():
    client = MagicMock()

    response = MagicMock()
    response.choices[0].message.content = (
        "Employees receive 20 days of annual leave."
    )

    client.chat.completions.create.return_value = response

    return client


def test_build_context(retrieved_chunks):
    context = build_context(retrieved_chunks)

    assert "20 days of annual leave" in context
    assert "10 days of sick leave" in context
    assert "employee_policy.txt" in context


def test_build_context_returns_empty_string_for_no_chunks():
    assert build_context([]) == ""


def test_generate_answer_rejects_empty_query(mock_client):
    with pytest.raises(ValueError, match="Query cannot be empty"):
        generate_answer("", [], mock_client, "test-model")


def test_generate_answer_rejects_empty_model(mock_client):
    with pytest.raises(ValueError, match="Model name cannot be empty"):
        generate_answer("What is annual leave?", [], mock_client, "")


def test_generate_answer_abstains_when_no_chunks_available(mock_client):
    result = generate_answer(
        query="What is maternity leave?",
        retrieved_chunks=[],
        client=mock_client,
        model="test-model",
    )

    assert result["answer"] == ABSTENTION_MESSAGE
    assert result["sources"] == []
    assert result["abstained"] is True

    mock_client.chat.completions.create.assert_not_called()


def test_generate_answer_calls_llm_with_context(
    retrieved_chunks,
    mock_client,
):
    result = generate_answer(
        query="How many annual leave days?",
        retrieved_chunks=retrieved_chunks,
        client=mock_client,
        model="test-model",
    )

    assert result["answer"] == (
        "Employees receive 20 days of annual leave."
    )

    mock_client.chat.completions.create.assert_called_once()

    call_args = mock_client.chat.completions.create.call_args

    assert call_args.kwargs["model"] == "test-model"
    assert call_args.kwargs["temperature"] == 0

    messages = call_args.kwargs["messages"]

    assert "20 days of annual leave" in messages[1]["content"]
    assert "How many annual leave days?" in messages[1]["content"]


def test_generate_answer_returns_unique_sources(mock_client):
    chunks = [
        {
            "chunk": "Annual leave is 20 days.",
            "metadata": {"source": "employee_policy.txt"},
        },
        {
            "chunk": "Sick leave is 10 days.",
            "metadata": {"source": "employee_policy.txt"},
        },
        {
            "chunk": "Public holidays are company holidays.",
            "metadata": {"source": "holiday_policy.txt"},
        },
    ]

    result = generate_answer(
        "What is annual leave?",
        chunks,
        mock_client,
        "test-model",
    )

    assert set(result["sources"]) == {
        "employee_policy.txt",
        "holiday_policy.txt",
    }
    assert len(result["sources"]) == 2


def test_generate_answer_detects_abstention(
    retrieved_chunks,
    mock_client,
):
    response = MagicMock()
    response.choices[0].message.content = ABSTENTION_MESSAGE

    mock_client.chat.completions.create.return_value = response

    result = generate_answer(
        "What is the maternity leave policy?",
        retrieved_chunks,
        mock_client,
        "test-model",
    )

    assert result["abstained"] is True
    assert result["answer"] == ABSTENTION_MESSAGE


def test_generate_answer_handles_empty_llm_response(
    retrieved_chunks,
    mock_client,
):
    response = MagicMock()
    response.choices[0].message.content = None

    mock_client.chat.completions.create.return_value = response

    result = generate_answer(
        "What is annual leave?",
        retrieved_chunks,
        mock_client,
        "test-model",
    )

    assert result["answer"] == ""
    assert result["abstained"] is False


def test_generate_answer_propagates_llm_api_error():
    from unittest.mock import MagicMock
    import pytest

    query = "How many annual leave days?"
    retrieved_chunks = [
        {
            "chunk": "Employees receive 20 days of annual leave.",
            "metadata": {"source": "employee_policy.txt"},
        }
    ]

    mock_client = MagicMock()
    mock_client.chat.completions.create.side_effect = RuntimeError(
        "OpenRouter API unavailable"
    )

    with pytest.raises(RuntimeError, match="OpenRouter API unavailable"):
        generate_answer(
            query=query,
            retrieved_chunks=retrieved_chunks,
            client=mock_client,
            model="test-model",
        )
