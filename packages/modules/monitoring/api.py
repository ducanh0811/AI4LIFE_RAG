import asyncio
from typing import Literal

from fastapi import APIRouter, Request

router = APIRouter(prefix="/monitoring", tags=["monitoring"])


@router.get("/metrics")
async def metrics(request: Request, kind: Literal["chat", "retrieval"] | None = None):
    return request.app.state.telemetry.snapshot(kind=kind)


@router.get("/configuration")
async def configuration(request: Request):
    settings = request.app.state.settings
    return {
        "qdrant_collection_name": settings.qdrant_collection_name,
        "llm_model": settings.llm_model or None,
        "embedding_model": settings.embedding_model,
        "rerank_enabled": False,
        "chat_pipeline": "single_pass_rag",
        "agentic_rag": "placeholder",
        "pdf_processing": "placeholder",
        "conversation_memory": False,
    }


@router.get("/health")
async def health(request: Request):
    async def probe(name, callback):
        try:
            await asyncio.wait_for(callback(), timeout=3)
            return {"name": name, "status": "ok"}
        except Exception:
            return {"name": name, "status": "unavailable"}

    app = request.app
    retriever = getattr(app.state, "retriever", None)

    async def not_initialized():
        raise RuntimeError("not initialized")

    probes = [
        ("Redis", app.state.container.operation_store.ping),
        ("Qdrant", getattr(getattr(retriever, "searcher", None), "ping", not_initialized)),
        ("Neo4j", getattr(getattr(app.state, "graph_reader", None), "ping", not_initialized)),
    ]
    services = await asyncio.gather(*(probe(name, callback) for name, callback in probes))
    return {
        "services": [
            {"name": "API", "status": "ok"},
            *services,
            {"name": "Celery worker", "status": "not_checked"},
        ],
        "pdf_processing": "placeholder",
    }
