"""Tests for deterministic decision memo exporter (minerisk/memo.py)."""
from __future__ import annotations

import shutil
from pathlib import Path

from minerisk.memo import render_decision_memo, write_decision_memo
from minerisk.replay import (
    DEFAULT_OUT_DIR,
    RawShiftRecord,
    SnapshotStore,
    load_snapshot,
)


def _tiny_store(records: list[RawShiftRecord]) -> SnapshotStore:
    metrics = {
        "data": {"shifts": len(records)},
        "split": {
            "development_shifts": sum(1 for r in records if r.in_holdout == 0),
            "holdout_shifts": sum(1 for r in records if r.in_holdout == 1),
        },
        "selected": {"model": "Random forest", "best_baseline": "Geophone pulse count"},
        "alerts": {"count": 0, "hits": 0, "hazards": 0},
    }
    return SnapshotStore(
        out_dir=DEFAULT_OUT_DIR,
        snapshot_id="fixture12345",
        metrics=metrics,
        records=tuple(records),
        explanations={},
    )


def _row(sid: int, risk: float | None, pulses: int, hazard: int, in_holdout: int = 1) -> RawShiftRecord:
    split = "holdout" if in_holdout else ("warmup" if risk is None else "development")
    return RawShiftRecord(
        shift_no=sid,
        split=split,
        shift_type="Production",
        bumps=1,
        bump_energy_j=1000,
        geophone_pulses=pulses,
        geophone_energy=5000,
        seismic_grade="a",
        risk=risk,
        alert=0,
        hazard_next_shift=hazard,
        hazard_rate_63=0.05,
        in_holdout=in_holdout,
        anomaly_score=None,
        anomaly_flag=None,
        z_scores=(),
    )


def test_holdout_memo_matches_verified_counts_and_attribution():
    store = load_snapshot(DEFAULT_OUT_DIR)
    memo = render_decision_memo(store, split="holdout", budget=50)
    assert store.snapshot_id in memo
    assert "| Random forest (`model`) | 50 | 1 | 49 | 25 | 701 | 2.0% | 3.8% |" in memo
    assert "| Geophone pulse count (`pulses`) | 50 | 4 | 46 | 22 | 704 | 8.0% | 15.4% |" in memo
    assert "11 shared shift IDs" in memo
    assert "92" in memo and "87" in memo and "21" in memo
    assert "2208" in memo
    assert "Sikora, M. & Wrobel, L. (2010)" in memo
    assert "https://doi.org/10.24432/C5W902" in memo
    assert "CC BY 4.0" in memo
    assert "Do not use for mine operations" in memo


def test_zero_budget_memo_handles_undefined_precision_and_empty_false_alarm():
    store = load_snapshot(DEFAULT_OUT_DIR)
    memo = render_decision_memo(store, split="holdout", budget=0)
    assert "review budget of 0 shifts" in memo
    assert "N/A (undefined)" in memo
    assert "False alarm (model queue):** None in this split/budget configuration." in memo
    assert "Disagreement example (pulse-only hit):** None in this split/budget configuration." in memo


def test_missing_example_categories_are_stated_explicitly():
    # All positives selected by model, zero false alarms, zero disagreements -> all three categories empty!
    records = [
        _row(0, 0.9, 100, hazard=1, in_holdout=1),
        _row(1, 0.8, 90, hazard=1, in_holdout=1),
    ]
    memo = render_decision_memo(_tiny_store(records), split="holdout", budget=2)
    assert "Missed event (model queue):** None in this split/budget configuration." in memo
    assert "False alarm (model queue):** None in this split/budget configuration." in memo
    assert "Disagreement example (pulse-only hit):** None in this split/budget configuration." in memo


def test_write_decision_memo_writes_to_new_location_without_touching_analysis(tmp_path: Path):
    snap_dir = tmp_path / "outputs"
    shutil.copytree(DEFAULT_OUT_DIR, snap_dir)
    dest = tmp_path / "reports" / "SHIFTLAB_MEMO.md"
    written = write_decision_memo(out_path=dest, out_dir=snap_dir, split="development", budget=50)
    assert written == dest
    text = dest.read_text(encoding="utf-8")
    assert "| Random forest (`model`) | 50 | 9 | 41 | 50 | 1166 | 18.0% | 15.3% |" in text
    assert "| Geophone pulse count (`pulses`) | 50 | 7 | 43 | 52 | 1164 | 14.0% | 11.9% |" in text
    assert "20 shared shift IDs" in text
