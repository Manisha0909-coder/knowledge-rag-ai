
import pytest

from app.ingestion.loader import load_text_file


def test_load_text_file_returns_content_and_metadata(tmp_path):
    file_path = tmp_path / "employee_policy.txt"
    file_path.write_text(
        "Employees receive 20 days of annual leave.",
        encoding="utf-8",
    )

    result = load_text_file(str(file_path))

    assert result["content"] == (
        "Employees receive 20 days of annual leave."
    )
    assert result["metadata"] == {
        "source": "employee_policy.txt",
        "file_type": ".txt",
    }


def test_load_text_file_raises_error_for_missing_file(tmp_path):
    file_path = tmp_path / "missing.txt"

    with pytest.raises(
        FileNotFoundError,
        match="File not found:",
    ):
        load_text_file(str(file_path))


def test_load_text_file_rejects_unsupported_file_type(tmp_path):
    file_path = tmp_path / "policy.pdf"
    file_path.write_text("Sample content", encoding="utf-8")

    with pytest.raises(
        ValueError,
        match="Only .txt files are supported currently.",
    ):
        load_text_file(str(file_path))


def test_load_text_file_accepts_uppercase_txt_extension(tmp_path):
    file_path = tmp_path / "policy.TXT"
    file_path.write_text("Annual leave policy.", encoding="utf-8")

    result = load_text_file(str(file_path))

    assert result["content"] == "Annual leave policy."
    assert result["metadata"]["file_type"] == ".txt"


def test_load_text_file_preserves_utf8_characters(tmp_path):
    file_path = tmp_path / "policy.txt"
    file_path.write_text(
        "Employees can apply for leave – including café staff.",
        encoding="utf-8",
    )

    result = load_text_file(str(file_path))

    assert "–" in result["content"]
    assert "café" in result["content"]


def test_load_text_file_handles_empty_file(tmp_path):
    file_path = tmp_path / "empty.txt"
    file_path.write_text("", encoding="utf-8")

    result = load_text_file(str(file_path))

    assert result["content"] == ""
    assert result["metadata"]["source"] == "empty.txt"


def test_load_text_file_returns_only_expected_keys(tmp_path):
    file_path = tmp_path / "policy.txt"
    file_path.write_text("Policy content", encoding="utf-8")

    result = load_text_file(str(file_path))

    assert set(result.keys()) == {"content", "metadata"}
    assert set(result["metadata"].keys()) == {
        "source",
        "file_type",
    }
