"""Read-only API over the ingested data in frontend/public/data.

Serves exactly the files the static build ships (same JSON, same contract) so the frontend can
switch between API and static mode without any change in shape. Run:

    uvicorn api.main:app --reload
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from pydantic import TypeAdapter, ValidationError

from api.schemas import (
    CONTRACT_VERSION,
    ROW_MODELS,
    DatasetEntry,
    DatasetEnvelope,
    Manifest,
    ReconciliationReport,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = REPO_ROOT / "frontend" / "public" / "data"
DEFAULT_ORIGINS = "http://localhost:5173,http://127.0.0.1:5173,http://localhost:4173,http://127.0.0.1:4173"


class DataStore:
    """Loads and validates files from the data directory, re-reading a file only when it changes."""

    def __init__(self, data_dir: Path):
        self.data_dir = data_dir.resolve()
        self._cache: dict[str, tuple[tuple[int, int], Any]] = {}

    def _load(self, name: str, validate) -> Any:
        path = (self.data_dir / name).resolve()
        if path.parent != self.data_dir:
            raise HTTPException(500, f"{name} resolves outside the data directory")
        try:
            stat = path.stat()
        except FileNotFoundError:
            raise HTTPException(503, f"{name} not found in {self.data_dir}; run `python api/ingest.py`") from None
        stamp = (stat.st_mtime_ns, stat.st_size)
        hit = self._cache.get(name)
        if hit and hit[0] == stamp:
            return hit[1]
        try:
            value = validate(json.loads(path.read_text(encoding="utf-8")))
        except (ValueError, ValidationError) as exc:
            raise HTTPException(500, f"{name} violates the data contract: {exc}") from None
        self._cache[name] = (stamp, value)
        return value

    def manifest(self) -> Manifest:
        manifest = self._load("manifest.json", Manifest.model_validate)
        if manifest.contract_version != CONTRACT_VERSION:
            raise HTTPException(500, f"manifest contract_version {manifest.contract_version} != {CONTRACT_VERSION}")
        return manifest

    def reconciliation(self) -> ReconciliationReport:
        return self._load("reconciliation.json", ReconciliationReport.model_validate)

    def dataset(self, dataset_id: str) -> DatasetEnvelope:
        entry = next((d for d in self.manifest().datasets if d.id == dataset_id), None)
        if entry is None:
            raise HTTPException(404, f"unknown dataset {dataset_id!r}")

        def validate(payload: Any) -> DatasetEnvelope:
            envelope = DatasetEnvelope.model_validate(payload)
            if envelope.id != entry.id or envelope.row_schema != entry.row_schema:
                raise ValueError(f"envelope is {envelope.id}/{envelope.row_schema}, manifest says {entry.id}/{entry.row_schema}")
            TypeAdapter(list[ROW_MODELS[entry.row_schema]]).validate_python(envelope.rows)
            if len(envelope.rows) != entry.row_count:
                raise ValueError(f"{len(envelope.rows)} rows, manifest records {entry.row_count}")
            return envelope

        return self._load(Path(entry.path).name, validate)


def create_app(data_dir: Path | None = None) -> FastAPI:
    store = DataStore(data_dir or Path(os.environ.get("DATA_DIR", DEFAULT_DATA_DIR)))
    app = FastAPI(title="Market simulator data API", version=CONTRACT_VERSION)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[o.strip() for o in os.environ.get("CORS_ORIGINS", DEFAULT_ORIGINS).split(",") if o.strip()],
        allow_methods=["GET"],
        allow_headers=["*"],
    )
    app.state.store = store

    @app.get("/datasets", response_model=list[DatasetEntry])
    def list_datasets() -> list[DatasetEntry]:
        return store.manifest().datasets

    @app.get("/datasets/{dataset_id}", response_model=DatasetEnvelope)
    def get_dataset(dataset_id: str) -> DatasetEnvelope:
        return store.dataset(dataset_id)

    @app.get("/manifest", response_model=Manifest)
    def get_manifest() -> Manifest:
        return store.manifest()

    @app.get("/reconciliation", response_model=ReconciliationReport)
    def get_reconciliation() -> ReconciliationReport:
        return store.reconciliation()

    @app.websocket("/ws/live")
    async def live(ws: WebSocket) -> None:
        # Phase 3 will stream TickTelemetry rows from a running simulation here.
        await ws.accept()
        await ws.send_json(
            {
                "type": "status",
                "status": "not_implemented",
                "phase": 3,
                "contract_version": CONTRACT_VERSION,
                "row_schema": "TickTelemetry",
                "message": "Live streaming is planned for Phase 3; use /datasets/telemetry_* for recorded runs.",
            }
        )
        await ws.close(code=1000)

    return app


app = create_app()
