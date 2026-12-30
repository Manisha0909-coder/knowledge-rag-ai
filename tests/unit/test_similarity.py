
import pytest

from app.retrieval.similarity import cosine_similarity


def test_identical_vectors_return_one():
    result = cosine_similarity([1, 2, 3], [1, 2, 3])

    assert result == pytest.approx(1.0)


def test_opposite_vectors_return_negative_one():
    result = cosine_similarity([1, 2], [-1, -2])

    assert result == pytest.approx(-1.0)


def test_perpendicular_vectors_return_zero():
    result = cosine_similarity([1, 0], [0, 1])

    assert result == pytest.approx(0.0)


def test_similarity_is_independent_of_vector_magnitude():
    result = cosine_similarity([1, 2], [2, 4])

    assert result == pytest.approx(1.0)


def test_different_dimensions_raise_value_error():
    with pytest.raises(
        ValueError,
        match="Embeddings must have the same dimensions.",
    ):
        cosine_similarity([1, 2], [1, 2, 3])


def test_zero_first_vector_raises_value_error():
    with pytest.raises(
        ValueError,
        match="Cannot compare zero vectors.",
    ):
        cosine_similarity([0, 0], [1, 2])


def test_zero_second_vector_raises_value_error():
    with pytest.raises(
        ValueError,
        match="Cannot compare zero vectors.",
    ):
        cosine_similarity([1, 2], [0, 0])
