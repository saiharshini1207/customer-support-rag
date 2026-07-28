import json
import math
from uuid import UUID

from sqlalchemy import JSON, select
from sqlalchemy.orm import Session

from app.db_utils import uses_sqlite
from app.models import Document, DocumentChunk, QueryLog


def _cosine_similarity(
    left: list[float],
    right: list[float],
) -> float:
    dot_product = sum(a * b for a, b in zip(left, right, strict=True))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))

    if left_norm == 0 or right_norm == 0:
        return 0.0

    return dot_product / (left_norm * right_norm)


def _serialize_embedding(embedding: list[float]) -> list[float] | str:
    if uses_sqlite():
        return json.dumps(embedding)
    return embedding


def _deserialize_embedding(embedding: list[float] | str | None) -> list[float] | None:
    if embedding is None:
        return None
    if isinstance(embedding, str):
        return json.loads(embedding)
    return embedding


class KnowledgeRepository:
    def __init__(self, db: Session) -> None:
        self.db = db

    def save_document(self, prepared_document: dict) -> dict:
        filename = prepared_document["filename"]

        existing_docs = self.db.scalars(
            select(Document).where(Document.filename == filename)
        ).all()
        for old_doc in existing_docs:
            self.db.delete(old_doc)

        document = Document(
            id=UUID(prepared_document["document_id"]),
            filename=filename,
        )
        self.db.add(document)

        for chunk in prepared_document["chunks"]:
            self.db.add(
                DocumentChunk(
                    id=UUID(chunk["id"]),
                    document_id=document.id,
                    filename=filename,
                    page_number=chunk["page_number"],
                    chunk_index=chunk["chunk_index"],
                    content=chunk["content"],
                    embedding=_serialize_embedding(chunk["embedding"]),
                )
            )

        self.db.commit()

        return {
            "document_id": str(document.id),
            "filename": document.filename,
            "page_count": prepared_document.get("page_count", 1),
            "chunk_count": len(prepared_document["chunks"]),
        }


    def list_documents(self) -> list[dict]:
        documents = self.db.scalars(
            select(Document).order_by(Document.uploaded_at.desc())
        ).all()

        return [
            {
                "document_id": str(document.id),
                "filename": document.filename,
                "page_count": getattr(document, "page_count", 1) or 1,
                "chunk_count": getattr(document, "chunk_count", 0) or len(document.chunks),
                "uploaded_at": document.uploaded_at.isoformat() if document.uploaded_at else "",
            }
            for document in documents
        ]


    def search_similar_chunks(
        self,
        query_embedding: list[float],
        top_k: int,
    ) -> list[dict]:
        if uses_sqlite():
            return self._search_sqlite(query_embedding, top_k)

        distance = DocumentChunk.embedding.cosine_distance(query_embedding)

        rows = self.db.execute(
            select(
                DocumentChunk.id,
                DocumentChunk.document_id,
                DocumentChunk.filename,
                DocumentChunk.page_number,
                DocumentChunk.chunk_index,
                DocumentChunk.content,
                (1 - distance).label("similarity"),
            )
            .where(DocumentChunk.embedding.is_not(None))
            .order_by(distance)
            .limit(top_k)
        ).all()

        return [
            {
                "id": str(row.id),
                "document_id": str(row.document_id),
                "filename": row.filename,
                "page_number": row.page_number,
                "chunk_index": getattr(row, "chunk_index", 0),
                "content": row.content,
                "similarity": float(row.similarity),
            }
            for row in rows
        ]

    def _search_sqlite(
        self,
        query_embedding: list[float],
        top_k: int,
    ) -> list[dict]:
        chunks = self.db.scalars(
            select(DocumentChunk).where(DocumentChunk.embedding.is_not(None))
        ).all()

        scored_chunks: list[dict] = []

        for chunk in chunks:
            embedding = _deserialize_embedding(chunk.embedding)
            if not embedding:
                continue

            scored_chunks.append(
                {
                    "id": str(chunk.id),
                    "document_id": str(chunk.document_id),
                    "filename": chunk.filename,
                    "page_number": chunk.page_number,
                    "chunk_index": chunk.chunk_index,
                    "content": chunk.content,
                    "similarity": _cosine_similarity(query_embedding, embedding),
                }
            )

        scored_chunks.sort(key=lambda item: item["similarity"], reverse=True)
        return scored_chunks[:top_k]


    def delete_document(self, document_id: str) -> bool:
        doc_uuid = UUID(document_id)
        document = self.db.get(Document, doc_uuid)
        if not document:
            return False

        self.db.delete(document)
        self.db.commit()
        return True

    def log_query(
        self,
        question: str,
        answer: str,
        retrieved_chunk_ids: list[str],
        latency_ms: int,
    ) -> None:
        self.db.add(
            QueryLog(
                question=question,
                answer=answer,
                retrieved_chunk_ids=retrieved_chunk_ids,
                latency_ms=latency_ms,
            )
        )
        self.db.commit()

    def get_query_logs(self, limit: int = 50) -> list[dict]:
        logs = self.db.scalars(
            select(QueryLog).order_by(QueryLog.created_at.desc()).limit(limit)
        ).all()

        return [
            {
                "id": str(log.id),
                "question": log.question,
                "answer": log.answer,
                "retrieved_chunk_ids": log.retrieved_chunk_ids,
                "latency_ms": log.latency_ms,
                "created_at": log.created_at.isoformat() if log.created_at else "",
            }
            for log in logs
        ]
