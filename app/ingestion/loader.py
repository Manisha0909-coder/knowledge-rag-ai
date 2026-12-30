
from pathlib import Path


def load_text_file(file_path: str) -> dict:
    """
    Load a text file and return its content with metadata.
    """

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    if path.suffix.lower() != ".txt":
        raise ValueError("Only .txt files are supported currently.")

    content = path.read_text(encoding="utf-8")

    return {
        "content": content,
        "metadata": {
            "source": path.name,
            "file_type": path.suffix.lower(),
        },
    }
