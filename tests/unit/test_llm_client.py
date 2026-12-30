
import pytest
from unittest.mock import patch

from app.generation.llm_client import create_llm_client


def test_create_llm_client_uses_api_key():
    with patch("app.generation.llm_client.os.getenv") as mock_getenv:
        mock_getenv.side_effect = lambda key, default=None: {
            "OPENROUTER_API_KEY": "test-api-key",
            "OPENROUTER_BASE_URL": default,
        }.get(key, default)

        with patch("app.generation.llm_client.OpenAI") as mock_openai:
            create_llm_client()

            mock_openai.assert_called_once_with(
                base_url="https://openrouter.ai/api/v1",
                api_key="test-api-key",
                timeout=30.0,
            )


def test_create_llm_client_uses_custom_base_url():
    with patch("app.generation.llm_client.os.getenv") as mock_getenv:
        mock_getenv.side_effect = lambda key, default=None: {
            "OPENROUTER_API_KEY": "test-api-key",
            "OPENROUTER_BASE_URL": "https://custom.example.com/v1",
        }.get(key, default)

        with patch("app.generation.llm_client.OpenAI") as mock_openai:
            create_llm_client()

            mock_openai.assert_called_once_with(
                base_url="https://custom.example.com/v1",
                api_key="test-api-key",
                timeout=30.0,
            )


def test_create_llm_client_raises_without_api_key():
    with patch("app.generation.llm_client.os.getenv", return_value=None):
        with pytest.raises(
            ValueError,
            match="OPENROUTER_API_KEY is not configured",
        ):
            create_llm_client()


def test_create_llm_client_returns_openai_client():
    with patch(
        "app.generation.llm_client.os.getenv",
        side_effect=lambda key, default=None: (
            "test-api-key" if key == "OPENROUTER_API_KEY" else default
        ),
    ):
        with patch("app.generation.llm_client.OpenAI") as mock_openai:
            mock_openai.return_value = "mock-client"

            result = create_llm_client()

            assert result == "mock-client"
