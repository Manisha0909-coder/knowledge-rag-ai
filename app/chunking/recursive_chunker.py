def recursive_split(
    text: str,
    chunk_size: int = 200,
    chunk_overlap: int = 40,
    separators: list[str] | None = None,
) -> list[str]:
    """
    Recursively split text using progressively smaller separators.
    Add word-boundary overlap between resulting chunks.
    """

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError(
            "chunk_overlap must be non-negative "
            "and smaller than chunk_size"
        )

    if separators is None:
        separators = ["\n\n", "\n", ". ", " "]

    text = text.strip()

    if not text:
        return []

    def split_recursively(value: str, available_separators: list[str]) -> list[str]:
        if len(value) <= chunk_size:
            return [value]

        if not available_separators:
            words = value.split()
            result = []
            current = ""

            for word in words:
                candidate = f"{current} {word}".strip()

                if len(candidate) <= chunk_size:
                    current = candidate
                else:
                    if current:
                        result.append(current)
                    current = word

            if current:
                result.append(current)

            return result

        separator = available_separators[0]
        remaining = available_separators[1:]

        if separator not in value:
            return split_recursively(value, remaining)

        parts = value.split(separator)
        result = []
        current = ""

        for part in parts:
            candidate = f"{current}{separator}{part}" if current else part

            if len(candidate) <= chunk_size:
                current = candidate
            else:
                if current:
                    result.extend(split_recursively(current, remaining))

                current = part

        if current:
            result.extend(split_recursively(current, remaining))

        return result

    base_chunks = split_recursively(text, separators)

    if chunk_overlap == 0 or len(base_chunks) <= 1:
        return base_chunks

    chunks = [base_chunks[0]]

    for index in range(1, len(base_chunks)):
        previous = base_chunks[index - 1]
        current = base_chunks[index]

        overlap_start = max(0, len(previous) - chunk_overlap)

        while overlap_start < len(previous) and previous[overlap_start] != " ":
            overlap_start += 1

        overlap = previous[overlap_start:].strip()
        combined = f"{overlap} {current}".strip()

        chunks.append(combined)

    return chunks