class VectorStore:
    """In-memory vector store used for lightweight unit tests."""

    def __init__(self) -> None:
        self._items: list[dict] = []

    def add(
        self,
        text: str,
        embedding: list[float],
        *,
        filename: str = "test.pdf",
        page_number: int = 1,
        chunk_id: str = "test-chunk",
    ) -> None:
        self._items.append(
            {
                "id": chunk_id,
                "filename": filename,
                "page_number": page_number,
                "content": text,
                "embedding": embedding,
            }
        )

    def search(
        self,
        embedding: list[float],
        top_k: int = 3,
    ) -> list[dict]:
        del embedding

        return [
            {
                "id": item["id"],
                "filename": item["filename"],
                "page_number": item["page_number"],
                "content": item["content"],
                "similarity": 1.0,
            }
            for item in self._items[:top_k]
        ]
