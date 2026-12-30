
import pytest

from app.chunking.recursive_chunker import recursive_split


def test_recursive_split_returns_empty_for_empty_text():
    assert recursive_split("") == []


def test_recursive_split_returns_empty_for_whitespace():
    assert recursive_split("   \n  ") == []


def test_recursive_split_returns_short_text_unchanged():
    text = "Annual leave is 20 days."

    assert recursive_split(text, chunk_size=200) == [text]


def test_recursive_split_rejects_zero_chunk_size():
    with pytest.raises(ValueError, match="chunk_size must be positive"):
        recursive_split("Annual leave", chunk_size=0)


def test_recursive_split_rejects_negative_chunk_size():
    with pytest.raises(ValueError, match="chunk_size must be positive"):
        recursive_split("Annual leave", chunk_size=-1)


@pytest.mark.parametrize("overlap", [-1, 20])
def test_recursive_split_rejects_invalid_overlap(overlap):
    with pytest.raises(ValueError, match="chunk_overlap"):
        recursive_split("Annual leave is 20 days.", chunk_size=20,
                        chunk_overlap=overlap)


def test_recursive_split_splits_by_paragraph():
    text = (
        "Annual leave is 20 days.\n\n"
        "Sick leave is 10 days."
    )

    result = recursive_split(text, chunk_size=30, chunk_overlap=0)

    assert len(result) == 2
    assert "Annual leave" in result[0]
    assert "Sick leave" in result[1]


def test_recursive_split_uses_smaller_separators():
    text = "Annual leave is 20 days. Sick leave is 10 days."

    result = recursive_split(
        text,
        chunk_size=25,
        chunk_overlap=0,
        separators=[". ", " "],
    )

    assert len(result) >= 2
    assert all(len(chunk) <= 25 for chunk in result)


def test_recursive_split_uses_word_boundary_fallback():
    text = "Annual leave is twenty days"

    result = recursive_split(
        text,
        chunk_size=12,
        chunk_overlap=0,
        separators=[],
    )

    assert result == ["Annual leave", "is twenty", "days"]


def test_recursive_split_with_no_overlap():
    text = "Annual leave is 20 days. Sick leave is 10 days."

    result = recursive_split(text, chunk_size=25, chunk_overlap=0)

    assert all(len(chunk) <= 25 for chunk in result)


def test_recursive_split_preserves_context_with_overlap():
    text = "Annual leave is 20 days. Sick leave is 10 days."

    result = recursive_split(text, chunk_size=25, chunk_overlap=10)

    assert len(result) >= 2
    assert result[1].split()[0] in result[0].split()


def test_recursive_split_supports_custom_separators():
    text = "Annual leave|Sick leave|Public holidays"

    result = recursive_split(
        text,
        chunk_size=20,
        chunk_overlap=0,
        separators=["|", " "],
    )

    assert len(result) >= 2
    assert all(len(chunk) <= 20 for chunk in result)


def test_recursive_split_strips_outer_whitespace():
    result = recursive_split(
        "   Annual leave is 20 days.   ",
        chunk_size=200,
    )

    assert result == ["Annual leave is 20 days."]
