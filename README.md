# Semantic Document Search API

## Week 6 – Day 5 – First Half – Task 1

A FastAPI-based semantic document search application that retrieves relevant text chunks from 20 indexed PDF documents using Sentence Transformers and Qdrant.

## Features

- Semantic search using `all-MiniLM-L6-v2`
- FastAPI REST API
- Qdrant vector database integration
- Search results ranked by similarity score
- Configurable `top_k` (1–20)
- Optional filters:
  - Document type
  - Source filename
  - Minimum similarity score
- API key authentication
- Health check endpoint
- Indexed document listing
- Pydantic request validation
- Embedding model loaded once at application startup

## Technology Stack

- Python 3.12
- FastAPI
- Uvicorn
- Sentence Transformers
- Qdrant
- Pydantic
- python-dotenv

## Project Structure

```text
Task-1/
├── main.py
├── requirements.txt
├── .env
├── .gitignore
└── README.md
```

## Setup Instructions

### 1. Create virtual environment

```powershell
uv venv --python 3.12 .venv
```

### 2. Install dependencies

```powershell
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
```

### 3. Configure environment variables

Create a `.env` file:

```env
API_KEY=your-secret-api-key
```

### 4. Start Qdrant

Make sure Docker Desktop is running, then start the existing Qdrant container:

```powershell
docker start qdrant-db
```

Qdrant URL:

```text
http://localhost:6333
```

The existing collection must be named `semantic_documents`.

### 5. Start the API

```powershell
.\.venv\Scripts\python.exe -m uvicorn main:app --reload
```

## API Documentation

Swagger UI:

```text
http://127.0.0.1:8000/docs
```

### GET /health

Checks API health, embedding model status and Qdrant connection.

### POST /search

Search indexed documents.

Request example:

```json
{
  "query": "What are the principles of AI risk management?",
  "top_k": 5,
  "doc_type": "PDF",
  "source": "nist_ai_rmf.pdf",
  "min_score": 0.3
}
```

Authentication header:

```text
X-API-Key: your-secret-api-key
```

### GET /documents

Returns indexed document filenames, types and chunk counts.

Authentication is required.

## Dataset

- Indexed documents: 20 PDF files
- Total indexed chunks: 4,073
- Vector dimensions: 384
- Embedding model: all-MiniLM-L6-v2
- Vector database: Qdrant

## Validation and Testing

Verified successfully:

- Health endpoint
- Semantic search endpoint
- Document listing endpoint
- Document type filtering
- Source filtering
- Minimum score filtering
- `top_k` validation (1–20)
- Missing API key rejection
- Incorrect API key rejection
- Correct API key authentication

## Security

The API key is stored in `.env` and excluded from Git using `.gitignore`. Never commit real API keys or secrets.

## Project Status

Completed – Week 6, Day 5, First Half, Task 1.