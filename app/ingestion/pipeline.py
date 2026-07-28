from pathlib import Path
from uuid import uuid4

from app.config import settings
from app.ingestion.chunker import chunk_text
from app.ingestion.parser import parse_pdf
from app.retrieval.embeddings import create_embeddings


def prepare_document(file_path: Path) -> dict:
    pages = parse_pdf(file_path)

    prepared_chunks: list[dict] = []
    global_chunk_index = 0

    for page in pages:
        chunks = chunk_text(
            text=page.text,
            page_number=page.page_number,
            chunk_size=settings.chunk_size,
            overlap=settings.chunk_overlap,
        )

        for chunk in chunks:
            prepared_chunks.append(
                {
                    "id": str(uuid4()),
                    "page_number": chunk.page_number,
                    "chunk_index": global_chunk_index,
                    "content": chunk.content,
                }
            )
            global_chunk_index += 1

    if not prepared_chunks:
        raise ValueError("No searchable text content could be extracted into chunks.")

    embeddings = create_embeddings(
        [chunk["content"] for chunk in prepared_chunks]
    )

    for chunk, embedding in zip(
        prepared_chunks,
        embeddings,
        strict=True,
    ):
        chunk["embedding"] = embedding

    return {
        "document_id": str(uuid4()),
        "filename": file_path.name,
        "page_count": len(pages),
        "chunks": prepared_chunks,
    }