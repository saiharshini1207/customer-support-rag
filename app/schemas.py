from pydantic import BaseModel, Field


class QuestionRequest(BaseModel):
    question: str = Field(
        min_length=3,
        max_length=1_000,
    )


class SourceResult(BaseModel):
    filename: str
    page_number: int | None
    similarity: float


class QuestionResponse(BaseModel):
    answer: str
    latency_ms: int
    sources: list[SourceResult]


class DocumentUploadResponse(BaseModel):
    document_id: str
    filename: str
    page_count: int
    chunk_count: int
    status: str



class DocumentSummary(BaseModel):
    document_id: str
    filename: str
    page_count: int
    chunk_count: int
    uploaded_at: str



class DocumentDeleteResponse(BaseModel):
    document_id: str
    status: str
    message: str


class QueryLogItem(BaseModel):
    id: str
    question: str
    answer: str
    retrieved_chunk_ids: list[str] | None = None
    latency_ms: int | None = None
    created_at: str


class QueryLogListResponse(BaseModel):
    logs: list[QueryLogItem]
    total: int


class HealthResponse(BaseModel):
    status: str
    database: str
