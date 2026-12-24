"""Tests for retrospective equal-budget review queue (minerisk/review.py)."""
from __future__ import annotations

import random

import pytest
from pydantic import ValidationError

from minerisk.replay import DEFAULT_OUT_DIR, RawShiftRecord, load_snapshot
from minerisk.review import (
    EligibleRecord,
    ReviewBudgetError,
    ReviewRequest,
    compare_methods,
    evaluate_review,
    select_top_k,
    summarize_overlap,
)


@pytest.fixture(scope="module")
def snapshot():
    return load_snapshot(DEFAULT_OUT_DIR)


def _make_row(
    shift_no: int,
    risk: float | None,
    pulses: int,
    hazard: int,
    in_holdout: int = 0,
    alert: int = 0,
) -> RawShiftRecord:
    split = "holdout" if in_holdout else ("warmup" if risk is None else "development")
    return RawShiftRecord(
        shift_no=shift_no,
        split=split,
        shift_type="Production",
        bumps=0,
        bump_energy_j=0,
        geophone_pulses=pulses,
        geophone_energy=1000,
        seismic_grade="a",
        risk=risk,
        alert=alert,
        hazard_next_shift=hazard,
        hazard_rate_63=0.0,
        in_holdout=in_holdout,
        anomaly_score=None,
        anomaly_flag=None,
        z_scores=(),
    )


def test_reproduces_worked_development_and_holdout_counts(snapshot):
    dev = compare_methods(snapshot, "development", 50)
    assert dev.eligible_count == 1266
    assert dev.excluded_count == 542
    assert dev.positives_in_pool == 59
    assert dev.model.hits == 9 and dev.model.false_alarms == 41
    assert dev.pulses.hits == 7 and dev.pulses.false_alarms == 43
    assert dev.shared_count == 20

    hold = compare_methods(snapshot, "holdout", 50)
    assert hold.eligible_count == 776
    assert hold.excluded_count == 0
    assert hold.positives_in_pool == 26
    assert hold.model.hits == 1 and hold.model.false_alarms == 49
    assert hold.pulses.hits == 4 and hold.pulses.false_alarms == 46
    assert hold.shared_count == 11
    pulse_only_hits = {
        d.shift_no for d in hold.disagreements if d.selected_by == "pulses" and d.hazard_next_shift == 1
    }
    assert {2208, 2209, 2249}.issubset(pulse_only_hits)

    # Original causal alert policy remains separate and intact.
    assert hold.causal_alert_reference.alerts == 92
    assert hold.causal_alert_reference.hits == 5
    assert hold.causal_alert_reference.false_alarms == 87
    assert hold.causal_alert_reference.misses == 21


def test_flipping_every_outcome_keeps_ranking_identical():
    rows = [
        _make_row(10, 0.40, 100, hazard=1),
        _make_row(11, 0.40, 250, hazard=0),
        _make_row(12, 0.80, 50, hazard=0),
        _make_row(13, 0.15, 250, hazard=1),
    ]
    flipped = [
        _make_row(r.shift_no, r.risk, r.geophone_pulses, hazard=1 - r.hazard_next_shift)
        for r in rows
    ]
    for method in ("model", "pulses"):
        orig_res = evaluate_review(rows, "development", 3, method)
        flip_res = evaluate_review(flipped, "development", 3, method)
        assert orig_res.selected_shift_ids == flip_res.selected_shift_ids
        assert orig_res.ranking_values == flip_res.ranking_values


def test_ties_and_shuffled_input_order_produce_identical_ranking():
    base_rows = [
        _make_row(5, 0.50, 120, hazard=0),
        _make_row(2, 0.50, 120, hazard=1),
        _make_row(9, 0.50, 120, hazard=0),
        _make_row(1, 0.90, 80, hazard=0),
        _make_row(7, 0.20, 300, hazard=1),
    ]
    expected_model = [1, 2, 5]
    expected_pulses = [7, 2, 5]

    rng = random.Random(42)
    for _ in range(10):
        shuffled = list(base_rows)
        rng.shuffle(shuffled)
        assert evaluate_review(shuffled, "development", 3, "model").selected_shift_ids == expected_model
        assert evaluate_review(shuffled, "development", 3, "pulses").selected_shift_ids == expected_pulses


def test_zero_budget_and_zero_positives_return_nullable_metrics():
    rows = [
        _make_row(0, None, 999, hazard=1),  # warm-up excluded from both methods
        _make_row(1, 0.7, 50, hazard=0),
        _make_row(2, 0.3, 80, hazard=0),
    ]
    zero_budget = evaluate_review(rows, "development", 0, "model")
    assert zero_budget.excluded_count == 1
    assert zero_budget.eligible_count == 2
    assert zero_budget.selected_shift_ids == []
    assert zero_budget.precision is None
    assert zero_budget.recall is None

    no_positives = evaluate_review(rows, "development", 2, "pulses")
    assert no_positives.hits == 0
    assert no_positives.precision == 0.0
    assert no_positives.recall is None


def test_excessive_budget_reports_eligible_count():
    rows = [_make_row(1, 0.5, 10, 0), _make_row(2, 0.4, 20, 1)]
    with pytest.raises(ReviewBudgetError) as exc_info:
        evaluate_review(rows, "development", 3, "model")
    assert exc_info.value.eligible_count == 2


def test_duplicate_ids_and_non_finite_scores_are_rejected():
    dup_rows = [_make_row(1, 0.5, 10, 0), _make_row(1, 0.6, 20, 1)]
    with pytest.raises(ValueError, match="Duplicate shift_no"):
        evaluate_review(dup_rows, "development", 1, "model")

    with pytest.raises(ValueError, match="Non-finite"):
        select_top_k([EligibleRecord(shift_no=1, score=float("nan"))], 1)

    with pytest.raises(ValueError, match="Non-finite"):
        select_top_k([EligibleRecord(shift_no=1, score=float("inf"))], 1)


@pytest.mark.parametrize(
    "payload",
    [
        {"split": "development", "budget": -1, "method": "model"},
        {"split": "development", "budget": 10.5, "method": "model"},
        {"split": "development", "budget": True, "method": "model"},
        {"split": "development", "budget": "10", "method": "model"},
        {"split": "validation", "budget": 10, "method": "model"},
        {"split": "holdout", "budget": 10, "method": "random"},
        {"split": "holdout", "budget": 10, "method": "model", "extra": 1},
    ],
)
def test_review_request_rejects_malformed_inputs(payload):
    with pytest.raises(ValidationError):
        ReviewRequest.model_validate(payload)


def test_summarize_overlap_handles_empty_partial_and_duplicate_inputs(snapshot):
    empty = summarize_overlap([], [])
    assert empty.shared == 0
    assert empty.union == 0
    assert empty.jaccard is None

    partial = summarize_overlap([1, 2, 3], [2, 3, 4, 5])
    assert partial.shared == 2
    assert partial.model_only == 1
    assert partial.pulses_only == 2
    assert partial.union == 5
    assert partial.jaccard == pytest.approx(2 / 5)

    hold = compare_methods(snapshot, "holdout", 50)
    hold_overlap = summarize_overlap(hold.model.selected_shift_ids, hold.pulses.selected_shift_ids)
    assert hold_overlap.shared == 11
    assert hold_overlap.model_only == 39
    assert hold_overlap.pulses_only == 39
    assert hold_overlap.union == 89
    assert hold_overlap.jaccard == pytest.approx(11 / 89)

    with pytest.raises(ValueError, match="Duplicate shift IDs"):
        summarize_overlap([1, 1], [2])
