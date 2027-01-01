"""Build-time only: downloads and caches the embedding model so the
runtime image never needs network access to load it."""

from app.embeddings.embedding_model import load_embedding_model


def main():
    load_embedding_model()
    print("Embedding model cached.")


if __name__ == "__main__":
    main()
