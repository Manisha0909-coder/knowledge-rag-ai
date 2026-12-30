import os

from dotenv import load_dotenv
from openai import OpenAI


load_dotenv()


def create_llm_client() -> OpenAI:
    """
    Create an OpenRouter client using environment configuration.
    """

    api_key = os.getenv("OPENROUTER_API_KEY")
    base_url = os.getenv(
        "OPENROUTER_BASE_URL",
        "https://openrouter.ai/api/v1",
    )

    if not api_key:
        raise ValueError(
            "OPENROUTER_API_KEY is not configured."
        )

    return OpenAI(
        base_url=base_url,
        api_key=api_key,
        timeout=30.0,
    )