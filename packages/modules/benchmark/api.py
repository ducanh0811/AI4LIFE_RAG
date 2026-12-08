"""Benchmark API: bounded uploads, durable runs, paginated cases and exports."""

from functools import wraps
from typing import Literal

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from pydantic import ValidationError
from redis.exceptions import RedisError

from packages.modules.benchmark.dataset import MAX_BYTES
from packages.modules.benchmark.domain import BenchmarkRunConfig, StrictModel
from packages.modules.benchmark.export import csv_chunks, json_chunks
from packages.modules.benchmark.service import IndexUnavailable
from packages.modules.benchmark.store import RunConflict

router = APIRouter(prefix="/benchmarks", tags=["benchmarks"])


def errors(function):
    @wraps(function)
    async def wrapped(*args, **kwargs):
        try:
            return await function(*args, **kwargs)
        except RunConflict as error:
            raise HTTPException(409, {"code": "benchmark_active", "run_id": error.run_id,
                                      "message": str(error)}) from error
        except IndexUnavailable as error:
            raise HTTPException(409, str(error)) from error
        except (FileNotFoundError, KeyError) as error:
            raise HTTPException(404, "Benchmark run, case or dataset not found") from error
        except ValidationError as error:
            fields = error.errors(include_input=False, include_context=False)
            detail = "; ".join(f"{'.'.join(map(str, item['loc']))}: {item['msg']}" for item in fields[:8])
            raise HTTPException(422, detail) from error
        except (ValueError, TypeError) as error:
            raise HTTPException(422, str(error)[:1200]) from error
        except RedisError as error:
            raise HTTPException(503, "Benchmark state storage is unavailable") from error
        except RuntimeError as error:
            raise HTTPException(502, str(error)[:800]) from error
    return wrapped


def service(request):
    return request.app.state.benchmarks


class DatasetImport(StrictModel):
    name: str
    cases: list[dict]


@router.get("/config")
@errors
async def config(request: Request):
    return service(request).config()


@router.get("/datasets")
@errors
async def datasets(request: Request):
    return {"datasets": service(request).datasets.list()}


@router.post("/datasets", status_code=201)
@errors
async def import_dataset(request: Request):
    parts, size = [], 0
    async for part in request.stream():
        size += len(part)
        if size > MAX_BYTES:
            raise HTTPException(413, "Benchmark upload exceeds 10 MiB")
        parts.append(part)
    try:
        data = DatasetImport.model_validate_json(b"".join(parts))
    except ValidationError:
        raise
    result = service(request).datasets.import_cases(data.name, data.cases)
    return {"id": result.id, "name": result.name, "sha256": result.sha256, "case_count": len(result.cases)}


@router.get("/datasets/{dataset_id}")
@errors
async def dataset(dataset_id: str, request: Request):
    return service(request).datasets.read(dataset_id).model_dump(mode="json")


@router.post("/runs", status_code=202)
@errors
async def start_run(payload: BenchmarkRunConfig, request: Request):
    return await service(request).start(payload)


@router.get("/runs")
@errors
async def runs(request: Request, limit: int = Query(default=50, ge=1, le=200)):
    return {"runs": await service(request).store.list_runs(limit)}


@router.get("/runs/{run_id}")
@errors
async def run(run_id: str, request: Request):
    return await service(request).store.get(run_id)


@router.get("/runs/{run_id}/cases")
@errors
async def cases(run_id: str, request: Request, offset: int = Query(default=0, ge=0),
                limit: int = Query(default=50, ge=1, le=200)):
    return await service(request).store.cases(run_id, offset=offset, limit=limit)


@router.get("/runs/{run_id}/cases/{case_id:path}")
@errors
async def case(run_id: str, case_id: str, request: Request):
    return await service(request).store.case(run_id, case_id)


@router.post("/runs/{run_id}/cancel")
@errors
async def cancel(run_id: str, request: Request):
    store = service(request).store
    await store.control(run_id)
    await store.request_cancel(run_id)
    return await store.get(run_id)


@router.post("/runs/{run_id}/resume", status_code=202)
@errors
async def resume(run_id: str, request: Request):
    return await service(request).resume(run_id)


@router.get("/runs/{run_id}/export")
@errors
async def export(run_id: str, request: Request, format: Literal["json", "csv"] = "json"):
    header, cases = await service(request).store.export_snapshot(run_id)
    iterator = json_chunks(header, cases) if format == "json" else csv_chunks(cases)
    return StreamingResponse(iterator, media_type="application/json" if format == "json" else "text/csv",
        headers={"Content-Disposition": f'attachment; filename="benchmark-{run_id}.{format}"'})
