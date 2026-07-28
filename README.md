# Enterprise Customer Support Knowledge Assistant (RAG)

Production-ready Retrieval-Augmented Generation system for enterprise customer support. Users upload PDF support documents, ask natural language questions, and receive citation-backed answers grounded only in retrieved context.

## Features

- PDF ingestion with text extraction, chunking, and OpenAI embeddings
- PostgreSQL + pgvector semantic search
- Grounded answer generation with document citations
- Unsupported-question handling (no hallucinated answers below similarity threshold)
- Query logging and latency monitoring
- REST API (FastAPI) and Streamlit web UI
- Docker Compose deployment (API, frontend, database)
- Optional API key protection

## Architecture

```mermaid
flowchart LR
    UI[Streamlit UI] --> API[FastAPI]
    API --> Ingest[Ingestion Pipeline]
    API --> RAG[Question Service]
    Ingest --> Embed[Embeddings]
    RAG --> Embed
    RAG --> PG[(PostgreSQL + pgvector)]
    Ingest --> PG
    RAG --> LLM[OpenAI Chat Model]
```

## Quick start (Docker)

1. Copy environment variables:

```bash
cp .env.example .env
```

2. Set your OpenAI API key and models in `.env`:

```env
OPENAI_API_KEY=your_key_here
CHAT_MODEL=gpt-4o-mini
EMBEDDING_MODEL=text-embedding-3-small
```

3. Start the full stack:

```bash
docker compose up --build
```

4. Open the app:

- Frontend: http://localhost:8501
- API docs: http://localhost:8000/docs
- Health: http://localhost:8000/health

## Local development

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Start PostgreSQL (via Docker):

```bash
docker compose up db -d
```

3. Configure `.env` with `DATABASE_URL=postgresql+psycopg://postgres:postgres@localhost:5432/support_rag`

4. Run services:

```bash
uvicorn app.main:app --reload
streamlit run frontend/streamlit_app.py
```

## API endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/health` | Service and database health status |
| GET | `/documents` | List indexed document metadata |
| POST | `/documents/upload` | Upload & ingest PDF (SHA-256 duplicate check) |
| POST | `/documents` | Legacy upload endpoint |
| DELETE | `/documents/{id}` | Delete document and chunks |
| POST | `/questions` | Ask support question grounded in RAG context |
| GET | `/logs` | Retrieve query audit logs and latency analytics |


If `API_KEY` is set in `.env`, send it as the `X-API-Key` header.

## Configuration

| Variable | Description | Default |
|----------|-------------|---------|
| `OPENAI_API_KEY` | OpenAI API key | required |
| `DATABASE_URL` | PostgreSQL connection URL | required |
| `CHAT_MODEL` | Answer generation model | required |
| `EMBEDDING_MODEL` | Embedding model | required |
| `TOP_K` | Retrieved chunks per question | `5` |
| `SIMILARITY_THRESHOLD` | Minimum relevance score | `0.35` |
| `CHUNK_SIZE` | Chunk size in words | `700` |
| `CHUNK_OVERLAP` | Chunk overlap in words | `100` |
| `MAX_CONTEXT_CHARS` | Max retrieved context size | `12000` |
| `API_KEY` | Optional API authentication | unset |
| `LOG_LEVEL` | Logging level | `INFO` |

## Testing

```bash
pytest -q
```

## Evaluation

Run the sample evaluation dataset (requires configured OpenAI + database):

```bash
python -m app.evaluation.runner
```

## AWS deployment notes

- Containerize with the included `Dockerfile`
- Run PostgreSQL with pgvector (RDS + extension or Aurora)
- Store secrets in AWS Secrets Manager / SSM Parameter Store
- Deploy API and frontend on ECS/Fargate or EKS behind an ALB
- Use CloudWatch for logs and latency metrics from query logs

## Project structure

```
app/
  ingestion/      PDF parsing, chunking, pipeline
  retrieval/      Embeddings and vector search
  generation/     Prompts and answer service
  services/       Ingestion and question orchestration
  repositories/   Database access layer
  evaluation/     Metrics and evaluation runner
frontend/         Streamlit UI
scripts/          Database initialization SQL
tests/            Unit and API tests
```
