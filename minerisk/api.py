"""Typed, read-only local FastAPI service for ShiftLab.

Run locally on loopback:
    .venv\\Scripts\\python.exe -m uvicorn minerisk.api:app --host 127.0.0.1 --port 8000
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, StrictInt

from .replay import (
    DEFAULT_OUT_DIR,
    REQUIRED_FILES,
    ShiftNotFoundError,
    ShiftObservation,
    ShiftOutcome,
    SnapshotError,
    SnapshotHealth,
    SnapshotStore,
    load_snapshot,
)
from .review import (
    ReviewBudgetError,
    ReviewComparison,
    ReviewRequest,
    ReviewResult,
    ReviewSplit,
    compare_methods,
    evaluate_review,
)


class CompareRequest(BaseModel):
    """Strict request contract for ``POST /review/compare``."""

    model_config = ConfigDict(extra="forbid")

    split: ReviewSplit
    budget: StrictInt = Field(ge=0)


class _SnapshotCache:
    """Stat-aware snapshot loader so missing/restored files are detected cleanly."""

    def __init__(self, out_dir: Path) -> None:
        self.out_dir = Path(out_dir)
        self._fingerprint: tuple[tuple[str, int, int], ...] | None = None
        self._store: SnapshotStore | None = None

    def _current_fingerprint(self) -> tuple[tuple[str, int, int], ...]:
        items: list[tuple[str, int, int]] = []
        for name in REQUIRED_FILES:
            path = self.out_dir / name
            if not path.is_file():
                raise SnapshotError(
                    f"Missing required snapshot artefact in {self.out_dir}: {name}."
                )
            stat = path.stat()
            items.append((name, stat.st_mtime_ns, stat.st_size))
        return tuple(items)

    def get(self) -> SnapshotStore:
        fingerprint = self._current_fingerprint()
        if self._store is None or fingerprint != self._fingerprint:
            self._store = load_snapshot(self.out_dir)
            self._fingerprint = fingerprint
        return self._store


def create_app(out_dir: Path = DEFAULT_OUT_DIR) -> FastAPI:
    """Build the ShiftLab FastAPI application bound to ``out_dir``."""
    cache = _SnapshotCache(out_dir)

    api = FastAPI(
        title="ShiftLab Mining Intelligence API",
        version="0.1.0",
        description=(
            "Read-only local research API for replaying historical mine shift forecasts "
            "without outcome leakage and comparing the Random Forest with a single "
            "geophone pulse-count baseline under an equal review budget. "
            "Retrospective research prototype only — not for operational or safety use."
        ),
    )

    def _require_store() -> SnapshotStore:
        try:
            return cache.get()
        except SnapshotError as exc:
            raise HTTPException(
                status_code=503,
                detail=f"Snapshot unavailable: {exc}",
            ) from exc

    @api.get(
        "/health",
        response_model=SnapshotHealth,
        responses={
            503: {
                "description": "Required snapshot artefacts are missing or inconsistent.",
                "content": {
                    "application/json": {
                        "example": {
                            "status": "unavailable",
                            "detail": "Missing required snapshot artefact in outputs: shifts.csv.",
                        }
                    }
                },
            }
        },
        summary="Check snapshot readiness and row counts",
    )
    def get_health() -> Any:
        try:
            store = cache.get()
        except SnapshotError as exc:
            return JSONResponse(
                status_code=503,
                content={"status": "unavailable", "detail": str(exc)},
            )
        return store.health()

    @api.get(
        "/shifts/{shift_no}",
        response_model=ShiftObservation,
        responses={
            404: {"description": "Requested zero-based shift_no was not found."},
            503: {"description": "Snapshot unavailable."},
        },
        summary="Fetch a historical shift observation with future outcomes withheld",
    )
    def get_shift(
        shift_no: int,
        history_window: int = Query(
            default=21,
            ge=1,
            le=200,
            description="Number of shifts up to and including shift_no to include in prior_history.",
        ),
    ) -> ShiftObservation:
        store = _require_store()
        try:
            return store.get_observation(shift_no, history_window=history_window)
        except ShiftNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @api.get(
        "/shifts/{shift_no}/outcome",
        response_model=ShiftOutcome,
        responses={
            404: {"description": "Requested zero-based shift_no was not found."},
            503: {"description": "Snapshot unavailable."},
        },
        summary="Explicitly reveal the historical next-shift outcome for a shift",
    )
    def get_shift_outcome(shift_no: int) -> ShiftOutcome:
        store = _require_store()
        try:
            return store.get_outcome(shift_no)
        except ShiftNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @api.post(
        "/review",
        response_model=ReviewResult,
        responses={
            422: {
                "description": "Malformed request or budget exceeds eligible shift count.",
                "content": {
                    "application/json": {
                        "example": {
                            "detail": "Budget 900 exceeds the eligible shift count (776).",
                            "eligible_count": 776,
                        }
                    }
                },
            },
            503: {"description": "Snapshot unavailable."},
        },
        openapi_extra={
            "requestBody": {
                "content": {
                    "application/json": {
                        "examples": {
                            "development_model_50": {
                                "summary": "Development top-50 (Random Forest)",
                                "value": {"split": "development", "budget": 50, "method": "model"},
                            },
                            "holdout_pulses_50": {
                                "summary": "Holdout top-50 (Geophone pulse count)",
                                "value": {"split": "holdout", "budget": 50, "method": "pulses"},
                            },
                        }
                    }
                }
            }
        },
        summary="Run a retrospective equal-budget review ranking",
    )
    def post_review(request: ReviewRequest) -> Any:
        store = _require_store()
        try:
            return evaluate_review(store.records, request.split, request.budget, request.method)
        except ReviewBudgetError as exc:
            return JSONResponse(
                status_code=422,
                content={"detail": str(exc), "eligible_count": exc.eligible_count},
            )

    @api.post(
        "/review/compare",
        response_model=ReviewComparison,
        responses={
            422: {"description": "Malformed request or budget exceeds eligible shift count."},
            503: {"description": "Snapshot unavailable."},
        },
        summary="Compare Random Forest vs geophone pulse count at the same review budget",
    )
    def post_review_compare(request: CompareRequest) -> Any:
        store = _require_store()
        try:
            return compare_methods(store, request.split, request.budget)
        except ReviewBudgetError as exc:
            return JSONResponse(
                status_code=422,
                content={"detail": str(exc), "eligible_count": exc.eligible_count},
            )

    return api


app = create_app()
