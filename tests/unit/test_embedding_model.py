
from unittest.mock import MagicMock, patch

from app.embeddings.embedding_model import (
    MODEL_NAME,
    generate_embeddings,
    load_embedding_model,
)


def test_load_embedding_model():
    with patch(
        "app.embeddings.embedding_model.SentenceTransformer"
    ) as mock_model:
        load_embedding_model()

        mock_model.assert_called_once_with(MODEL_NAME)


def test_generate_embeddings_returns_empty_list_for_empty_input():
    model = MagicMock()

    result = generate_embeddings([], model)

    assert result == []
    model.encode.assert_not_called()


def test_generate_embeddings_calls_encode_with_correct_arguments():
    model = MagicMock()
    model.encode.return_value.tolist.return_value = [
        [0.1, 0.2, 0.3]
    ]

    generate_embeddings(["Annual leave is 20 days."], model)

    model.encode.assert_called_once_with(
        ["Annual leave is 20 days."],
        convert_to_numpy=True,
        normalize_embeddings=True,
    )


def test_generate_embeddings_converts_output_to_list():
    model = MagicMock()
    expected_embeddings = [
        [0.1, 0.2, 0.3],
        [0.4, 0.5, 0.6],
    ]
    model.encode.return_value.tolist.return_value = expected_embeddings

    result = generate_embeddings(
        ["Annual leave", "Sick leave"],
        model,
    )

    assert result == expected_embeddings
    assert isinstance(result, list)


def test_generate_embeddings_preserves_embedding_dimensions():
    model = MagicMock()
    model.encode.return_value.tolist.return_value = [
        [0.1, 0.2, 0.3],
        [0.4, 0.5, 0.6],
    ]

    result = generate_embeddings(["Text 1", "Text 2"], model)

    assert len(result) == 2
    assert len(result[0]) == 3
    assert len(result[1]) == 3
