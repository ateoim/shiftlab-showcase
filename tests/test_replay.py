"""Tests for historical replay service (minerisk/replay.py)."""
from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

import pytest

from minerisk.replay import (
    DEFAULT_OUT_DIR,
    ShiftNotFoundError,
    SnapshotError,
    load_snapshot,
)


@pytest.fixture(scope="module")
def snapshot():
    return load_snapshot(DEFAULT_OUT_DIR)


def _copy_snapshot(tmp_path: Path) -> Path:
    dest = tmp_path / "outputs"
    shutil.copytree(DEFAULT_OUT_DIR, dest)
    return dest


def test_health_reports_expected_counts(snapshot):
    health = snapshot.health()
    assert health.status == "ready"
    assert len(health.snapshot_id) == 12
    assert health.row_count == 2584
    assert health.warmup_shifts == 542
    assert health.development_scored_shifts == 1266
    assert health.holdout_shifts == 776
    assert health.holdout_start == 1808
    assert health.explanations_count == 776
    assert health.selected_model == "Random forest"
    assert health.best_baseline == "Geophone pulse count"


@pytest.mark.parametrize(
    "shift_no,expected_split,risk_present,exp_present,expected_hist_len",
    [
        (0, "warmup", False, False, 1),
        (541, "warmup", False, False, 21),
        (542, "development", True, False, 21),
        (1807, "development", True, False, 21),
        (1808, "holdout", True, True, 21),
        (2583, "holdout", True, True, 21),
    ],
)
def test_boundary_shifts(snapshot, shift_no, expected_split, risk_present, exp_present, expected_hist_len):
    obs = snapshot.get_observation(shift_no, history_window=21)
    assert obs.shift_no == shift_no
    assert obs.split == expected_split
    assert obs.risk_available is risk_present
    assert (obs.risk is not None) is risk_present
    assert obs.explanation_available is exp_present
    assert (obs.explanation is not None) is exp_present
    assert len(obs.prior_history) == expected_hist_len
    assert obs.prior_history[-1].shift_no == shift_no
    assert all(pt.shift_no <= shift_no for pt in obs.prior_history)
    assert obs.outcome_hidden is True

    # Serialised JSON must never leak future outcomes.
    payload = obs.model_dump_json()
    assert "hazard_next_shift" not in payload
    assert "classification" not in payload


def test_warmup_missing_risk_is_none_not_zero(snapshot):
    for sid in (0, 100, 541):
        obs = snapshot.get_observation(sid)
        assert obs.risk is None
        assert obs.risk_available is False
        assert obs.anomaly_score is None
        assert obs.anomaly_flag is None


def test_unknown_shift_raises_not_found(snapshot):
    for bad_id in (-1, 2584, 999999):
        with pytest.raises(ShiftNotFoundError):
            snapshot.get_observation(bad_id)
        with pytest.raises(ShiftNotFoundError):
            snapshot.get_outcome(bad_id)


def test_mutating_future_labels_and_rows_never_alters_earlier_observation(tmp_path):
    clean_dir = _copy_snapshot(tmp_path / "clean")
    mutated_dir = _copy_snapshot(tmp_path / "mutated")

    shifts_path = mutated_dir / "shifts.csv"
    with shifts_path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)

    target = 1850
    for row in rows:
        # Flip EVERY label in the entire file (past, present, and future).
        row["hazard_next_shift"] = "0" if row["hazard_next_shift"] == "1" else "1"
        # Mutate observable sensor readings and scores for strictly future rows.
        if int(row["shift_no"]) > target:
            row["geophone_pulses"] = "99999"
            row["bumps"] = "99"
            row["risk"] = "0.99999"

    with shifts_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    before = load_snapshot(clean_dir).get_observation(target, history_window=21)
    after = load_snapshot(mutated_dir).get_observation(target, history_window=21)
    assert before == after


def test_outcome_classifications_cover_all_four_categories(snapshot):
    seen = {}
    for rec in snapshot.records:
        if rec.in_holdout == 1:
            outcome = snapshot.get_outcome(rec.shift_no)
            seen.setdefault(outcome.classification, outcome)
            if len(seen) == 4:
                break
    assert set(seen) == {"hit", "miss", "false_alarm", "correct_negative"}
    assert seen["hit"].alert == 1 and seen["hit"].hazard_next_shift == 1
    assert seen["miss"].alert == 0 and seen["miss"].hazard_next_shift == 1
    assert seen["false_alarm"].alert == 1 and seen["false_alarm"].hazard_next_shift == 0
    assert seen["correct_negative"].alert == 0 and seen["correct_negative"].hazard_next_shift == 0


def test_missing_required_file_fails_loudly_and_restoring_recovers(tmp_path):
    snap_dir = _copy_snapshot(tmp_path)
    target_file = snap_dir / "shifts.csv"
    backup = target_file.read_bytes()

    target_file.unlink()
    with pytest.raises(SnapshotError, match="shifts.csv"):
        load_snapshot(snap_dir)

    target_file.write_bytes(backup)
    recovered = load_snapshot(snap_dir)
    assert recovered.health().status == "ready"


def test_duplicate_shift_id_is_rejected(tmp_path):
    snap_dir = _copy_snapshot(tmp_path)
    shifts_path = snap_dir / "shifts.csv"
    lines = shifts_path.read_text(encoding="utf-8").splitlines()
    lines.append(lines[1])  # duplicate shift 0
    shifts_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    with pytest.raises(SnapshotError, match="Duplicate shift_no"):
        load_snapshot(snap_dir)


def test_missing_column_is_rejected(tmp_path):
    snap_dir = _copy_snapshot(tmp_path)
    metrics_path = snap_dir / "metrics.json"
    metrics_path.write_text(json.dumps({"data": {"shifts": 2584}}), encoding="utf-8")
    with pytest.raises(SnapshotError, match="missing required section"):
        load_snapshot(snap_dir)


def test_empty_metrics_subsection_raises_snapshot_error(tmp_path):
    snap_dir = _copy_snapshot(tmp_path)
    metrics_path = snap_dir / "metrics.json"
    metrics_path.write_text(
        json.dumps({"data": {"shifts": 2584}, "split": {}, "selected": {}, "alerts": {}}),
        encoding="utf-8",
    )
    with pytest.raises(SnapshotError, match="development_shifts"):
        load_snapshot(snap_dir)
