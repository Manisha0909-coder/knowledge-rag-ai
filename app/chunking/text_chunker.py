
def split_text(
    text: str,
    separators: list[str],
    chunk_size: int,
) -> list[str]:
    """Recursively split text using progressively smaller separators."""

    if not text.strip():
        return []

    if len(text) <= chunk_size:
        return [text.strip()]

    if not separators:
        # Final fallback: split at word boundaries.
        words = text.split()
        chunks = []
        current = ""

        for word in words:
            candidate = f"{current} {word}".strip()

            if len(candidate) <= chunk_size:
                current = candidate
            else:
                if current:
                    chunks.append(current)

                current = word

        if current:
            chunks.append(current)

        return chunks

    separator = separators[0]
    remaining = separators[1:]

    parts = text.split(separator)

    chunks = []
    current = ""

    for part in parts:
        candidate = f"{current}{separator}{part}" if current else part

        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current.strip():
                chunks.append(current.strip())

            if len(part) > chunk_size:
                chunks.extend(
                    split_text(part, remaining, chunk_size)
                )
                current = ""
            else:
                current = part

    if current.strip():
        chunks.append(current.strip())

    return chunks


def chunk_text(
    text: str,
    chunk_size: int = 200,
    chunk_overlap: int = 40,
) -> list[str]:
    """Create recursive chunks with overlapping context."""

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError(
            "chunk_overlap must be non-negative "
            "and smaller than chunk_size"
        )

    text = text.strip()

    if not text:
        return []

    separators = ["\n\n", "\n", ". ", "? ", "! ", " "]

    base_chunks = split_text(text, separators, chunk_size)

    if chunk_overlap == 0:
        return base_chunks

    chunks = []

    for index, chunk in enumerate(base_chunks):
        if index == 0:
            chunks.append(chunk)
            continue

        previous_chunk = base_chunks[index - 1]

        overlap_start = max(
            0,
            len(previous_chunk) - chunk_overlap,
        )

        while (
            overlap_start < len(previous_chunk)
            and previous_chunk[overlap_start] != " "
        ):
            overlap_start += 1

        overlap_text = previous_chunk[overlap_start:].strip()

        combined = f"{overlap_text} {chunk}".strip()

        chunks.append(combined)

    return chunks
