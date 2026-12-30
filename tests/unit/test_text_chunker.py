
import pytest

from app.chunking.text_chunker import split_text, chunk_text


# split_text tests

def test_split_text_returns_empty_for_empty_input():
    assert split_text("", ["\n", " "], 20) == []


def test_split_text_returns_empty_for_whitespace_input():
    assert split_text("   \n  ", ["\n", " "], 20) == []


def test_split_text_returns_original_text_when_within_chunk_size():
    result = split_text("Annual leave is 20 days.", ["\n", " "], 50)

    assert result == ["Annual leave is 20 days."]


def test_split_text_splits_using_separator():
    text = "Annual leave\nSick leave\nPublic holidays"

    result = split_text(text, ["\n"], 20)

    assert result == [
        "Annual leave",
        "Sick leave",
        "Public holidays",
    ]


def test_split_text_uses_word_boundary_fallback():
    result = split_text(
        "Annual leave is twenty days",
        [],
        12,
    )

    assert result == [
        "Annual leave",
        "is twenty",
        "days",
    ]


def test_split_text_recursively_uses_smaller_separators():
    text = "Annual leave is 20 days. Sick leave is 10 days."

    result = split_text(
        text,
        [". " , " "],
        25,
    )

    assert all(len(chunk) <= 25 for chunk in result)
    assert len(result) > 1


# chunk_text tests

def test_chunk_text_returns_empty_for_empty_input():
    assert chunk_text("") == []


def test_chunk_text_returns_empty_for_whitespace_input():
    assert chunk_text("   \n  ") == []


@pytest.mark.parametrize("chunk_size", [0, -1, -100])
def test_chunk_text_rejects_invalid_chunk_size(chunk_size):
    with pytest.raises(
        ValueError,
        match="chunk_size must be positive",
    ):
        chunk_text("Annual leave is 20 days.", chunk_size=chunk_size)


@pytest.mark.parametrize(
    ("chunk_size", "chunk_overlap"),
    [
        (100, -1),
        (100, 100),
        (100, 120),
    ],
)
def test_chunk_text_rejects_invalid_overlap(chunk_size, chunk_overlap):
    with pytest.raises(
        ValueError,
        match="chunk_overlap must be non-negative",
    ):
        chunk_text(
            "Annual leave is 20 days.",
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )


def test_chunk_text_returns_single_chunk_for_short_text():
    text = "Employees receive 20 days of annual leave."

    result = chunk_text(text, chunk_size=200, chunk_overlap=40)

    assert result == [text]


def test_chunk_text_without_overlap():
    text = (
        "Annual leave is 20 days. "
        "Sick leave is 10 days. "
        "Public holidays are observed."
    )

    result = chunk_text(
        text,
        chunk_size=30,
        chunk_overlap=0,
    )

    assert len(result) > 1
    assert all(len(chunk) <= 30 for chunk in result)


def test_chunk_text_with_overlap_preserves_context():
    text = (
        "Annual leave is 20 days. "
        "Sick leave is 10 days. "
        "Public holidays are observed."
    )

    result = chunk_text(
        text,
        chunk_size=30,
        chunk_overlap=10,
    )

    assert len(result) > 1
    assert all(chunk.strip() for chunk in result)

    # The second chunk should include text from the previous chunk.
    assert result[1].split()[0] in result[0].split()


def test_chunk_text_strips_outer_whitespace():
    result = chunk_text(
        "   Annual leave is 20 days.   ",
        chunk_size=200,
        chunk_overlap=0,
    )

    assert result == ["Annual leave is 20 days."]
