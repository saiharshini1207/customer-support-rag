import logging
from contextlib import asynccontextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

from fastapi import Depends, FastAPI, File, Header, HTTPException, Response, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.config import settings
from app.database import get_db, init_database
from app.logging_config import configure_logging
from app.repositories.knowledge_repository import KnowledgeRepository
from app.schemas import (
    DocumentDeleteResponse,
    DocumentSummary,
    DocumentUploadResponse,
    HealthResponse,
    QuestionRequest,
    QuestionResponse,
    QueryLogItem,
    QueryLogListResponse,
)
from app.services.ingestion_service import IngestionServiceError, ingest_document
from app.services.question_service import ask_question

configure_logging()
logger = logging.getLogger(__name__)


def verify_api_key(
    x_api_key: str | None = Header(default=None),
) -> None:
    if settings.api_key and x_api_key != settings.api_key:
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing API key.",
        )


@asynccontextmanager
async def lifespan(_: FastAPI):
    if not settings.testing:
        init_database()
    logger.info("Application startup complete.")
    yield


app = FastAPI(
    title="Customer Support RAG API",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in settings.cors_origins.split(",")],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def root() -> dict:
    return {"message": "Customer Support RAG is running"}


@app.get("/health", response_model=HealthResponse)
def health_check(db: Session = Depends(get_db)) -> HealthResponse:
    try:
        db.execute(text("SELECT 1"))
        database_status = "connected"
        status = "healthy"
    except SQLAlchemyError as error:
        logger.exception("Database health check failed: %s", error)
        database_status = "disconnected"
        status = "degraded"

    return HealthResponse(status=status, database=database_status)


@app.get("/documents", response_model=list[DocumentSummary])
def list_documents(
    db: Session = Depends(get_db),
    _: None = Depends(verify_api_key),
) -> list[DocumentSummary]:
    repository = KnowledgeRepository(db)
    documents = repository.list_documents()
    return [DocumentSummary(**document) for document in documents]


@app.post("/documents", response_model=DocumentUploadResponse)
async def upload_document(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    _: None = Depends(verify_api_key),
) -> DocumentUploadResponse:
    filename = file.filename or "uploaded.pdf"
    if file.content_type != "application/pdf" and not filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are supported.",
        )

    content = await file.read()

    if len(content) == 0:
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is empty.",
        )

    if len(content) > 10 * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail="The file exceeds the 10 MB limit.",
        )

    if not content.startswith(b"%PDF-"):
        raise HTTPException(
            status_code=400,
            detail="Invalid PDF file header format.",
        )

    with NamedTemporaryFile(
        delete=False,
        suffix=".pdf",
    ) as temporary_file:
        temporary_file.write(content)
        temporary_path = Path(temporary_file.name)

    try:
        result = ingest_document(
            db=db,
            file_path=temporary_path,
            filename=filename,
        )
        return DocumentUploadResponse(
            document_id=result["document_id"],
            filename=result["filename"],
            page_count=result.get("page_count", 1),
            chunk_count=result["chunk_count"],
            status="uploaded",
        )
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except SQLAlchemyError as error:
        db.rollback()
        logger.exception("Failed to store uploaded document: %s", error)
        raise HTTPException(
            status_code=500,
            detail="Failed to store the uploaded document.",
        ) from error
    finally:
        temporary_path.unlink(missing_ok=True)


@app.post(
    "/documents/upload",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_201_CREATED,
)
async def upload_document_endpoint(
    response: Response,
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    _: None = Depends(verify_api_key),
) -> DocumentUploadResponse:
    filename = file.filename or "document.pdf"

    if file.content_type != "application/pdf" and not filename.lower().endswith(".pdf"):
        await file.close()
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only PDF files are supported.",
        )

    try:
        content = await file.read()
    finally:
        await file.close()

    if len(content) == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )

    if len(content) > 10 * 1024 * 1024:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="The file exceeds the 10 MB limit.",
        )

    if not content.startswith(b"%PDF-"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid PDF file header format.",
        )

    try:
        result = ingest_document(
            db=db,
            file_bytes_or_path=content,
            filename=filename,
        )

        if result["status"] == "duplicate":
            response.status_code = status.HTTP_200_OK
        else:
            response.status_code = status.HTTP_201_CREATED

        return DocumentUploadResponse(
            document_id=result["document_id"],
            filename=result["filename"],
            page_count=result["page_count"],
            chunk_count=result["chunk_count"],
            status=result["status"],
        )

    except IngestionServiceError as error:
        err_msg = str(error)
        logger.warning("Ingestion service failed for %s: %s", filename, err_msg)

        if "no searchable text" in err_msg.lower() or "require ocr" in err_msg.lower():
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=err_msg,
            ) from error
        elif "empty" in err_msg.lower() or "invalid" in err_msg.lower():
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=err_msg,
            ) from error
        else:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Document ingestion service failed.",
            ) from error

    except SQLAlchemyError as error:
        db.rollback()
        logger.exception("Database transaction error during ingestion of %s: %s", filename, error)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to store document in database.",
        ) from error

    except Exception as error:
        logger.exception("Unexpected error during ingestion of %s: %s", filename, error)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Ingestion service is currently unavailable.",
        ) from error




@app.post(
    "/questions",
    response_model=QuestionResponse,
)
def ask_support_question(
    request: QuestionRequest,
    db: Session = Depends(get_db),
    _: None = Depends(verify_api_key),
) -> QuestionResponse:
    try:
        return ask_question(db=db, question=request.question)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except SQLAlchemyError as error:
        db.rollback()
        logger.exception("Database error while answering question: %s", error)
        raise HTTPException(
            status_code=500,
            detail="Failed to retrieve knowledge from the database.",
        ) from error
    except Exception as error:
        logger.exception("Unexpected error while answering question: %s", error)
        raise HTTPException(
            status_code=502,
            detail="Failed to generate an answer.",
        ) from error


@app.delete("/documents/{document_id}", response_model=DocumentDeleteResponse)
def delete_document(
    document_id: str,
    db: Session = Depends(get_db),
    _: None = Depends(verify_api_key),
) -> DocumentDeleteResponse:
    repository = KnowledgeRepository(db)
    try:
        deleted = repository.delete_document(document_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Document not found.")
        return DocumentDeleteResponse(
            document_id=document_id,
            status="deleted",
            message="Document and its associated chunks deleted successfully.",
        )
    except ValueError as error:
        raise HTTPException(status_code=400, detail="Invalid document ID format.") from error


@app.get("/logs", response_model=QueryLogListResponse)
def get_query_logs(
    limit: int = 50,
    db: Session = Depends(get_db),
    _: None = Depends(verify_api_key),
) -> QueryLogListResponse:
    repository = KnowledgeRepository(db)
    logs = repository.get_query_logs(limit=limit)
    return QueryLogListResponse(
        logs=[QueryLogItem(**log) for log in logs],
        total=len(logs),
    )
