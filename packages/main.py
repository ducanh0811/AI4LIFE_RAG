"""Composition root for the modular monolith; one public FastAPI application."""

from contextlib import asynccontextmanager
from functools import partial
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from neo4j.exceptions import Neo4jError, ServiceUnavailable, SessionExpired

from packages.config import Settings
from packages.logging import configure_logging
from packages.modules.agentic_rag.api import router as agentic_router
from packages.modules.agentic_rag.expand import expand_by_ordinal
from packages.modules.agentic_rag.service import AgenticChatService
from packages.modules.benchmark.api import router as benchmark_router
from packages.modules.benchmark.config import BenchmarkSettings
from packages.modules.benchmark.service import BenchmarkService
from packages.modules.benchmark.store import BenchmarkStore
from packages.modules.benchmark.tasks import BenchmarkTaskQueue
from packages.modules.chat.model import ChatOutputLimitError, HttpChatModel
from packages.modules.documents.api import router as documents_router
from packages.modules.ingestion.api.router import api_router as ingestion_router
from packages.modules.ingestion.core.config import get_settings as ingestion_settings
from packages.modules.ingestion.core.container import Container
from packages.modules.ingestion.core.errors import register_exception_handlers
from packages.modules.ingestion.integrations.artifacts import IngestionArtifacts
from packages.modules.ingestion.integrations.graph_read import Neo4jSubgraphReader
from packages.modules.ingestion.integrations.qdrant_read import QdrantChunkReader
from packages.modules.monitoring.api import router as monitoring_router
from packages.modules.retrieval.api import router as retrieval_router
from packages.modules.retrieval.integrations.embedder import ProviderEmbedder
from packages.modules.retrieval.integrations.hybrid import QdrantHybridSearcher
from packages.modules.retrieval.services.expansion import ContextExpansion
from packages.modules.retrieval.services.pipeline import RetrievalPipeline
from packages.observability import TelemetryStore


class FrontendAssets(StaticFiles):
    async def get_response(self, path, scope):
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-cache"
        return response


def create_app(settings=None, *, retriever=None, model=None):
    settings = settings or Settings()
    ingestion_config = ingestion_settings()
    container = Container(ingestion_config)
    benchmark_settings = BenchmarkSettings(data_dir=ingestion_config.data_dir,
                                           artifacts_dir=ingestion_config.artifacts_dir)
    benchmark_store = BenchmarkStore.from_settings(benchmark_settings)

    @asynccontextmanager
    async def lifespan(app):
        configure_logging(settings)
        resources = [benchmark_store]
        try:
            app.state.graph_reader = Neo4jSubgraphReader.from_settings(settings)
            resources.append(app.state.graph_reader)
            artifacts = IngestionArtifacts(container.settings.artifacts_dir)
            chunk_reader = QdrantChunkReader.from_settings(container.settings)
            chunk_reader.collection_name = settings.qdrant_collection_name
            resources.append(chunk_reader)
            app.state.expansion = ContextExpansion(
                graph=app.state.graph_reader,
                chunks=chunk_reader,
                artifacts=artifacts,
            )
            if retriever is None:
                embedder = ProviderEmbedder(
                    url=settings.embedding_url,
                    model=settings.embedding_model,
                    timeout_seconds=settings.embedding_timeout_seconds,
                    api_key=settings.embedding_api_key,
                )
                searcher = QdrantHybridSearcher(
                    url=settings.qdrant_url,
                    api_key=settings.qdrant_api_key or None,
                )
                resources.extend([embedder, searcher])
                app.state.retriever = RetrievalPipeline(
                    embedder=embedder,
                    searcher=searcher,
                    collection_name=settings.qdrant_collection_name,
                    artifacts=artifacts,
                )
            else:
                app.state.retriever = retriever
            chat_model = model or HttpChatModel(settings)
            if model is None:
                resources.append(chat_model)

            async def complete_json(messages):
                if isinstance(chat_model, HttpChatModel):
                    return await chat_model.complete(
                        messages=messages, json_mode=True, enable_thinking=False
                    )
                return await chat_model.complete(messages=messages)

            async def complete_thinking(messages):
                if isinstance(chat_model, HttpChatModel):
                    return await chat_model.complete(
                        messages=messages, json_mode=True, enable_thinking=True
                    )
                return await chat_model.complete(messages=messages)

            app.state.chat = AgenticChatService(
                retriever=app.state.retriever,
                expand=partial(expand_by_ordinal, chunk_reader),
                complete=complete_json,
                complete_thinking=complete_thinking,
                context_chars=settings.chat_context_chars,
                max_steps=2,
            )
            yield
        finally:
            import inspect

            for resource in reversed(resources):
                result = resource.close()
                if inspect.isawaitable(result):
                    await result
            await container.close()

    app = FastAPI(title="AI4LIFE RAG", version="0.1.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origin_regex=r"http://(localhost|127\.0\.0\.1|\[::1\]):55\d{2}",
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )
    app.state.container = container
    app.state.settings = settings
    app.state.telemetry = TelemetryStore()
    app.state.benchmarks = BenchmarkService(
        settings=benchmark_settings, app_settings=settings, store=benchmark_store,
        artifacts=IngestionArtifacts(ingestion_config.artifacts_dir), queue=BenchmarkTaskQueue(),
    )
    register_exception_handlers(app)

    async def upstream_error(request, exc):
        return JSONResponse(status_code=502, content={"detail": "upstream provider unavailable"})

    for error in (httpx.HTTPError, RuntimeError, Neo4jError, ServiceUnavailable, SessionExpired):
        app.add_exception_handler(error, upstream_error)

    @app.exception_handler(ChatOutputLimitError)
    async def llm_output_limit(request, exc):
        return JSONResponse(
            status_code=502,
            content={
                "code": "llm_output_limit",
                "detail": "LLM đã hết giới hạn token trước khi hoàn tất câu trả lời. "
                "Hãy tăng LLM_MAX_TOKENS hoặc yêu cầu câu trả lời ngắn hơn.",
            },
        )

    @app.get("/health/live")
    async def live():
        return {"status": "ok"}

    @app.get("/health/ready")
    async def ready():
        try:
            await container.operation_store.ping()
            await app.state.retriever.searcher.ping()
            await app.state.graph_reader.ping()
        except Exception as exc:
            raise HTTPException(503, "Redis, Qdrant or Neo4j unavailable") from exc
        return {"status": "ready", "pdf_processing": "placeholder"}

    for router in (
        documents_router,
        ingestion_router,
        retrieval_router,
        agentic_router,
        monitoring_router,
        benchmark_router,
    ):
        app.include_router(router, prefix="/v1")
    frontend = Path(__file__).resolve().parent.parent / "frontend"
    if not frontend.is_dir():
        frontend = Path(__file__).resolve().parent / "web"
    if frontend.is_dir():
        app.mount("/assets", FrontendAssets(directory=frontend / "assets"), name="frontend-assets")

        @app.get("/favicon.ico", include_in_schema=False)
        async def favicon():
            return FileResponse(frontend / "assets" / "favicon.svg", media_type="image/svg+xml")

        @app.get("/", include_in_schema=False)
        async def workspace():
            return FileResponse(frontend / "index.html", headers={"Cache-Control": "no-cache"})

    return app


app = create_app()
