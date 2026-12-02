
import os
import asyncio
import secrets
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Depends
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field
from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer

load_dotenv()

API_KEY = os.getenv("API_KEY")
QDRANT_URL = "http://localhost:6333"
COLLECTION_NAME = "semantic_documents"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


async def verify_api_key(api_key: str = Depends(api_key_header)):
    if not API_KEY or not api_key or not secrets.compare_digest(api_key, API_KEY):
        raise HTTPException(status_code=401, detail="Invalid or missing API key")
    return api_key


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Loading embedding model...")
    app.state.model = SentenceTransformer(MODEL_NAME)

    print("Connecting to Qdrant...")
    app.state.qdrant = QdrantClient(url=QDRANT_URL)
    app.state.qdrant.get_collection(COLLECTION_NAME)

    print("Model loaded and Qdrant connected!")
    yield

    app.state.qdrant.close()
    print("Application stopped.")


app = FastAPI(
    title="Semantic Document Search API",
    description="Search indexed PDF documents using semantic similarity.",
    version="1.0.0",
    lifespan=lifespan,
)


class SearchRequest(BaseModel):
    query: str = Field(min_length=1)
    top_k: int = Field(default=5, ge=1, le=20)
    doc_type: str | None = None
    source: str | None = None
    min_score: float | None = Field(default=None, ge=0, le=1)


@app.get("/health")
async def health():
    try:
        collection = await asyncio.to_thread(
            app.state.qdrant.get_collection, COLLECTION_NAME
        )
        return {
            "status": "healthy",
            "qdrant": "connected",
            "collection": COLLECTION_NAME,
            "points": collection.points_count,
            "model_loaded": app.state.model is not None,
        }
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc))


@app.post("/search")
async def search_documents(
    request: SearchRequest,
    api_key: str = Depends(verify_api_key),
):
    query_vector = await asyncio.to_thread(
        app.state.model.encode,
        request.query,
        normalize_embeddings=True,
    )

    conditions = []

    if request.doc_type:
        conditions.append(
            models.FieldCondition(
                key="doc_type",
                match=models.MatchValue(value=request.doc_type),
            )
        )

    if request.source:
        conditions.append(
            models.FieldCondition(
                key="source_file",
                match=models.MatchValue(value=request.source),
            )
        )

    query_filter = models.Filter(must=conditions) if conditions else None

    response = await asyncio.to_thread(
        app.state.qdrant.query_points,
        collection_name=COLLECTION_NAME,
        query=query_vector.tolist(),
        query_filter=query_filter,
        limit=request.top_k,
        with_payload=True,
    )

    results = []

    for hit in response.points:
        if request.min_score is not None and hit.score < request.min_score:
            continue

        payload = hit.payload or {}

        results.append({
            "source": payload.get("source_file"),
            "page": payload.get("page_number"),
            "section": payload.get("section_heading"),
            "score": round(float(hit.score), 4),
            "text": payload.get("text", ""),
        })

    return {
        "query": request.query,
        "total_results": len(results),
        "results": results,
    }


@app.get("/documents")
async def list_documents(
    api_key: str = Depends(verify_api_key),
):
    documents = {}

    offset = None

    while True:
        points, next_offset = await asyncio.to_thread(
            app.state.qdrant.scroll,
            collection_name=COLLECTION_NAME,
            limit=256,
            offset=offset,
            with_payload=["source_file", "doc_type"],
            with_vectors=False,
        )

        for point in points:
            payload = point.payload or {}
            source = payload.get("source_file")

            if source:
                if source not in documents:
                    documents[source] = {
                        "source": source,
                        "doc_type": payload.get("doc_type"),
                        "chunks": 0,
                    }

                documents[source]["chunks"] += 1

        if next_offset is None:
            break

        offset = next_offset

    return {
        "total_documents": len(documents),
        "documents": list(documents.values()),
    }
