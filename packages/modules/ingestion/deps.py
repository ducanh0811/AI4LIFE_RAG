"""FastAPI dependency providers.

Thin seam between FastAPI's ``Depends`` mechanism and the :class:`Container`
composition root (built once and stored on ``app.state`` in ``main.py``). Routes
depend on these providers, never on concrete integrations.
"""

from __future__ import annotations

from fastapi import Request

from packages.modules.ingestion.core.container import Container
from packages.modules.ingestion.services.batch_dispatcher import IngestionBatchDispatcher
from packages.modules.ingestion.services.inspection import IngestionInspector


def get_container(request: Request) -> Container:
    return request.app.state.container


def get_ingestion_batch_dispatcher(request: Request) -> IngestionBatchDispatcher:
    return get_container(request).ingestion_batch_dispatcher()


def get_ingestion_inspector(request: Request) -> IngestionInspector:
    return IngestionInspector(get_container(request).settings)
