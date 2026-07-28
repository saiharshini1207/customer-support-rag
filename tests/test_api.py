from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from app.database import get_db
from app.main import app
from app.schemas import QuestionResponse, SourceResult


def override_get_db():
    db = MagicMock()
    db.execute.return_value = None
    yield db


app.dependency_overrides[get_db] = override_get_db
client = TestClient(app)


def test_root_endpoint() -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["message"] == "Customer Support RAG is running"


def test_health_endpoint() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "healthy"
    assert payload["database"] == "connected"


@patch("app.main.ingest_document")
def test_upload_document(mock_ingest_document: MagicMock) -> None:
    mock_ingest_document.return_value = {
        "document_id": "doc-123",
        "filename": "manual.pdf",
        "page_count": 2,
        "chunk_count": 4,
    }

    response = client.post(
        "/documents",
        files={"file": ("manual.pdf", b"%PDF-1.4 sample content", "application/pdf")},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["filename"] == "manual.pdf"
    assert payload["page_count"] == 2
    assert payload["chunk_count"] == 4
    assert payload["status"] == "uploaded"


def test_upload_rejects_non_pdf() -> None:
    response = client.post(
        "/documents",
        files={"file": ("notes.txt", b"hello", "text/plain")},
    )
    assert response.status_code == 400


def test_upload_rejects_empty_file() -> None:
    response = client.post(
        "/documents",
        files={"file": ("empty.pdf", b"", "application/pdf")},
    )
    assert response.status_code == 400


def test_upload_rejects_invalid_pdf_header() -> None:
    response = client.post(
        "/documents",
        files={"file": ("fake.pdf", b"NOT_A_PDF_HEADER", "application/pdf")},
    )
    assert response.status_code == 400

@patch("app.main.ingest_document")
def test_documents_upload_valid_pdf(mock_ingest_document: MagicMock) -> None:
    mock_ingest_document.return_value = {
        "document_id": "doc-999",
        "filename": "guide.pdf",
        "page_count": 3,
        "chunk_count": 5,
        "status": "ingested",
    }

    response = client.post(
        "/documents/upload",
        files={"file": ("guide.pdf", b"%PDF-1.4 valid content", "application/pdf")},
    )

    assert response.status_code == 201
    payload = response.json()
    assert payload["document_id"] == "doc-999"
    assert payload["filename"] == "guide.pdf"
    assert payload["page_count"] == 3
    assert payload["chunk_count"] == 5
    assert payload["status"] == "ingested"


def test_documents_upload_non_pdf() -> None:
    response = client.post(
        "/documents/upload",
        files={"file": ("readme.txt", b"plain text content", "text/plain")},
    )
    assert response.status_code == 400
    assert "Only PDF files are supported" in response.json()["detail"]


def test_documents_upload_empty_file() -> None:
    response = client.post(
        "/documents/upload",
        files={"file": ("zero.pdf", b"", "application/pdf")},
    )
    assert response.status_code == 400
    assert "empty" in response.json()["detail"].lower()


def test_documents_upload_oversized_file() -> None:
    large_content = b"%PDF-1.4 " + (b"0" * (10 * 1024 * 1024 + 10))
    response = client.post(
        "/documents/upload",
        files={"file": ("large.pdf", large_content, "application/pdf")},
    )
    assert response.status_code == 413
    assert "exceeds the 10 MB limit" in response.json()["detail"]


@patch("app.main.ingest_document")
def test_documents_upload_no_searchable_text(mock_ingest_document: MagicMock) -> None:
    from app.services.ingestion_service import IngestionServiceError
    mock_ingest_document.side_effect = IngestionServiceError("No searchable text was found. The PDF may require OCR.")

    response = client.post(
        "/documents/upload",
        files={"file": ("scanned.pdf", b"%PDF-1.4 scanned image page", "application/pdf")},
    )
    assert response.status_code == 422
    assert "require OCR" in response.json()["detail"]


@patch("app.main.ingest_document")
def test_documents_upload_duplicate(mock_ingest_document: MagicMock) -> None:
    mock_ingest_document.return_value = {
        "document_id": "doc-existing-123",
        "filename": "faq.pdf",
        "page_count": 2,
        "chunk_count": 4,
        "status": "duplicate",
    }

    response = client.post(
        "/documents/upload",
        files={"file": ("faq.pdf", b"%PDF-1.4 duplicate test content", "application/pdf")},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "duplicate"
    assert payload["document_id"] == "doc-existing-123"


@patch("app.main.ingest_document")
def test_documents_upload_internal_failure(mock_ingest_document: MagicMock) -> None:
    from app.services.ingestion_service import IngestionServiceError
    mock_ingest_document.side_effect = IngestionServiceError("Database error during insert")

    response = client.post(
        "/documents/upload",
        files={"file": ("fail.pdf", b"%PDF-1.4 content", "application/pdf")},
    )
    assert response.status_code == 500

@patch("app.main.ask_question")
def test_questions_endpoint(mock_ask_question: MagicMock) -> None:
    mock_ask_question.return_value = QuestionResponse(
        answer="Use the password reset link on the login page.",
        latency_ms=120,
        sources=[
            SourceResult(
                filename="faq.pdf",
                page_number=2,
                similarity=0.91,
            )
        ],
    )

    response = client.post(
        "/questions",
        json={"question": "How do I reset my password?"},
    )

    assert response.status_code == 200
    payload = response.json()
    assert "password reset" in payload["answer"].lower()
    assert payload["latency_ms"] == 120
    assert payload["sources"][0]["filename"] == "faq.pdf"


@patch("app.main.KnowledgeRepository")
def test_list_documents(mock_repository_cls: MagicMock) -> None:
    mock_repository_cls.return_value.list_documents.return_value = [
        {
            "document_id": "doc-2",
            "filename": "new_manual.pdf",
            "page_count": 5,
            "chunk_count": 12,
            "uploaded_at": "2026-07-27T14:00:00+00:00",
        },
        {
            "document_id": "doc-1",
            "filename": "old_manual.pdf",
            "page_count": 2,
            "chunk_count": 4,
            "uploaded_at": "2026-07-27T12:00:00+00:00",
        },
    ]

    response = client.get("/documents")

    assert response.status_code == 200
    payload = response.json()
    assert len(payload) == 2
    assert payload[0]["filename"] == "new_manual.pdf"
    assert payload[0]["page_count"] == 5
    assert payload[0]["chunk_count"] == 12
    assert payload[0]["uploaded_at"] == "2026-07-27T14:00:00+00:00"
    assert payload[1]["filename"] == "old_manual.pdf"



@patch("app.main.KnowledgeRepository")
def test_delete_document(mock_repository_cls: MagicMock) -> None:
    mock_repository_cls.return_value.delete_document.return_value = True

    response = client.delete("/documents/123e4567-e89b-12d3-a456-426614174000")

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "deleted"


@patch("app.main.KnowledgeRepository")
def test_get_logs(mock_repository_cls: MagicMock) -> None:
    mock_repository_cls.return_value.get_query_logs.return_value = [
        {
            "id": "log-1",
            "question": "How do I reset my password?",
            "answer": "Use reset link.",
            "retrieved_chunk_ids": ["c1"],
            "latency_ms": 100,
            "created_at": "2026-07-27T12:00:00+00:00",
        }
    ]

    response = client.get("/logs")

    assert response.status_code == 200
    payload = response.json()
    assert payload["total"] == 1
    assert payload["logs"][0]["question"] == "How do I reset my password?"
