"""Retrospective equal-budget review queue and baseline comparison for ShiftLab.

Design contract:
- Ranking is strictly label-free: ``select_top_k`` receives only ``EligibleRecord``
  items (``shift_no`` and ``score``) and never sees ``hazard_next_shift``.
- Tie-breaking is deterministic: descending by ``score``, ascending by ``shift_no``.
- Both ``model`` and ``pulses`` use the exact same eligible shift pool for a fair
  equal-budget comparison, with excluded warm-up rows counted explicitly.
- Labels are joined only after ranking completes.
- The original causal alert policy is preserved as a separate reference object.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt

from .replay import RawShiftRecord, SnapshotStore

ReviewSplit = Literal["development", "holdout"]
RankingMethod = Literal["model", "pulses"]


class ReviewBudgetError(ValueError):
    """Raised when a review budget exceeds the eligible pool size."""

    def __init__(self, message: str, eligible_count: int) -> None:
        self.eligible_count = eligible_count
        super().__init__(message)


class ReviewRequest(BaseModel):
    """Strict request contract for ``POST /review``."""

    model_config = ConfigDict(extra="forbid")

    split: ReviewSplit
    budget: StrictInt = Field(ge=0)
    method: RankingMethod


class EligibleRecord(BaseModel):
    """Label-free ranking input used by ``select_top_k``."""

    model_config = ConfigDict(extra="forbid")

    shift_no: int
    score: float


class RankedShiftItem(BaseModel):
    """One ranked shift returned in a review queue."""

    model_config = ConfigDict(extra="forbid")

    rank: int
    shift_no: int
    score: float


class ReviewResult(BaseModel):
    """Typed output of an equal-budget retrospective review for one ranking method."""

    model_config = ConfigDict(extra="forbid")

    split: ReviewSplit
    method: RankingMethod
    budget: int
    eligible_count: int
    excluded_count: int
    reviewed_count: int
    positives_in_pool: int
    hits: int
    false_alarms: int
    misses: int
    correct_negatives: int
    precision: float | None
    recall: float | None
    selected_shift_ids: list[int]
    ranking_values: list[RankedShiftItem]
    tie_rule: str = "score descending, shift_no ascending"
    retrospective_note: str = (
        "Retrospective full-period batch ranking: uses the entire selected split "
        "to pick the top-k shifts and cannot be used prospectively as a live alert policy."
    )


class DisagreementRecord(BaseModel):
    """A shift selected by exactly one of the two methods at the chosen budget."""

    model_config = ConfigDict(extra="forbid")

    shift_no: int
    selected_by: Literal["model", "pulses"]
    model_risk: float
    model_rank: int
    geophone_pulses: int
    pulses_rank: int
    shift_type: str
    bumps: int
    bump_energy_j: int
    hazard_next_shift: int


class CausalAlertReference(BaseModel):
    """Saved causal rolling-quantile alert summary kept separate from batch top-k ranking."""

    model_config = ConfigDict(extra="forbid")

    split: ReviewSplit
    eligible_count: int
    alerts: int
    hits: int
    false_alarms: int
    misses: int
    positives: int
    precision: float | None
    recall: float | None
    note: str = (
        "Saved causal alert policy (threshold set from prior 200 forecasts only). "
        "Distinct from retrospective top-k batch ranking."
    )


class ReviewComparison(BaseModel):
    """Side-by-side equal-budget comparison of model risk vs geophone pulse count."""

    model_config = ConfigDict(extra="forbid")

    snapshot_id: str
    split: ReviewSplit
    budget: int
    eligible_count: int
    excluded_count: int
    positives_in_pool: int
    model: ReviewResult
    pulses: ReviewResult
    shared_shift_ids: list[int]
    shared_count: int
    model_only_shift_ids: list[int]
    pulses_only_shift_ids: list[int]
    disagreements: list[DisagreementRecord]
    causal_alert_reference: CausalAlertReference


class OverlapSummary(BaseModel):
    """Set-overlap summary between two equal-budget shift selections."""

    model_config = ConfigDict(extra="forbid")

    shared: int
    model_only: int
    pulses_only: int
    union: int
    jaccard: float | None


def summarize_overlap(
    model_ids: Sequence[int],
    pulses_ids: Sequence[int],
) -> OverlapSummary:
    """Compute overlap counts and Jaccard similarity for two ranked shift-ID lists.

    Rejects duplicate shift IDs within either input list. Returns ``jaccard=None``
    when both lists are empty (``union == 0``).
    """
    model_set = set(model_ids)
    pulses_set = set(pulses_ids)
    if len(model_set) != len(model_ids):
        raise ValueError("Duplicate shift IDs in model_ids.")
    if len(pulses_set) != len(pulses_ids):
        raise ValueError("Duplicate shift IDs in pulses_ids.")

    shared = len(model_set & pulses_set)
    model_only = len(model_set - pulses_set)
    pulses_only = len(pulses_set - model_set)
    union = len(model_set | pulses_set)
    jaccard = (shared / union) if union > 0 else None

    return OverlapSummary(
        shared=shared,
        model_only=model_only,
        pulses_only=pulses_only,
        union=union,
        jaccard=jaccard,
    )


def select_top_k(eligible: Sequence[EligibleRecord], budget: int) -> list[EligibleRecord]:
    """Rank label-free records descending by score, ties broken by ascending shift_no.

    This function has no access to ``hazard_next_shift`` labels.
    """
    if isinstance(budget, bool) or not isinstance(budget, int):
        raise TypeError("Budget must be an integer.")
    if budget < 0:
        raise ValueError("Budget cannot be negative.")

    seen: set[int] = set()
    validated: list[EligibleRecord] = []
    for item in eligible:
        if item.shift_no in seen:
            raise ValueError(f"Duplicate shift_no {item.shift_no} in eligible pool.")
        if not math.isfinite(item.score):
            raise ValueError(f"Non-finite score for shift_no {item.shift_no}: {item.score}.")
        seen.add(item.shift_no)
        validated.append(item)

    if budget > len(validated):
        raise ReviewBudgetError(
            f"Budget {budget} exceeds the eligible shift count ({len(validated)}).",
            eligible_count=len(validated),
        )
    if budget == 0:
        return []

    ordered = sorted(validated, key=lambda rec: (-rec.score, rec.shift_no))
    return ordered[:budget]


def _extract_split_rows(
    records: Sequence[RawShiftRecord],
    split: ReviewSplit,
) -> tuple[list[RawShiftRecord], int]:
    """Return eligible rows for ``split`` (having finite risk and pulses) and excluded count."""
    if split == "development":
        split_rows = [row for row in records if row.in_holdout == 0]
    elif split == "holdout":
        split_rows = [row for row in records if row.in_holdout == 1]
    else:
        raise ValueError(f"Unsupported split: {split!r}. Choose 'development' or 'holdout'.")

    seen: set[int] = set()
    eligible_rows: list[RawShiftRecord] = []
    excluded_count = 0

    for row in split_rows:
        if row.shift_no in seen:
            raise ValueError(f"Duplicate shift_no {row.shift_no} in split '{split}'.")
        seen.add(row.shift_no)

        if row.risk is None:
            excluded_count += 1
            continue
        if not math.isfinite(row.risk) or not math.isfinite(float(row.geophone_pulses)):
            raise ValueError(f"Invalid non-finite numeric value at shift_no {row.shift_no}.")
        eligible_rows.append(row)

    return eligible_rows, excluded_count


def _score_for_method(row: RawShiftRecord, method: RankingMethod) -> float:
    if method == "model":
        assert row.risk is not None
        return float(row.risk)
    if method == "pulses":
        return float(row.geophone_pulses)
    raise ValueError(f"Unsupported ranking method: {method!r}. Choose 'model' or 'pulses'.")


def evaluate_review(
    records: Sequence[RawShiftRecord],
    split: ReviewSplit,
    budget: int,
    method: RankingMethod,
) -> ReviewResult:
    """Rank eligible shifts without labels, then join labels to compute confusion counts."""
    if isinstance(budget, bool) or not isinstance(budget, int):
        raise TypeError("Budget must be an integer.")
    if budget < 0:
        raise ValueError("Budget cannot be negative.")

    eligible_rows, excluded_count = _extract_split_rows(records, split)
    eligible_pool = [
        EligibleRecord(shift_no=row.shift_no, score=_score_for_method(row, method))
        for row in eligible_rows
    ]
    selected = select_top_k(eligible_pool, budget)

    # Join labels strictly after selection is finalised.
    labels_by_id = {row.shift_no: row.hazard_next_shift for row in eligible_rows}
    selected_ids = [item.shift_no for item in selected]
    positives_in_pool = sum(labels_by_id.values())
    reviewed = len(selected_ids)
    hits = sum(labels_by_id[sid] for sid in selected_ids)
    false_alarms = reviewed - hits
    misses = positives_in_pool - hits
    correct_negatives = (len(eligible_rows) - reviewed) - misses

    precision = (hits / reviewed) if reviewed > 0 else None
    recall = (hits / positives_in_pool) if positives_in_pool > 0 else None

    return ReviewResult(
        split=split,
        method=method,
        budget=budget,
        eligible_count=len(eligible_rows),
        excluded_count=excluded_count,
        reviewed_count=reviewed,
        positives_in_pool=positives_in_pool,
        hits=hits,
        false_alarms=false_alarms,
        misses=misses,
        correct_negatives=correct_negatives,
        precision=precision,
        recall=recall,
        selected_shift_ids=selected_ids,
        ranking_values=[
            RankedShiftItem(rank=idx, shift_no=item.shift_no, score=item.score)
            for idx, item in enumerate(selected, start=1)
        ],
    )


def causal_alert_summary(records: Sequence[RawShiftRecord], split: ReviewSplit) -> CausalAlertReference:
    """Compute the saved causal alert policy summary on the eligible pool for ``split``."""
    eligible_rows, _ = _extract_split_rows(records, split)
    positives = sum(r.hazard_next_shift for r in eligible_rows)
    alerts = sum(r.alert for r in eligible_rows)
    hits = sum(1 for r in eligible_rows if r.alert == 1 and r.hazard_next_shift == 1)
    false_alarms = alerts - hits
    misses = positives - hits
    return CausalAlertReference(
        split=split,
        eligible_count=len(eligible_rows),
        alerts=alerts,
        hits=hits,
        false_alarms=false_alarms,
        misses=misses,
        positives=positives,
        precision=(hits / alerts) if alerts > 0 else None,
        recall=(hits / positives) if positives > 0 else None,
    )


def compare_methods(
    store: SnapshotStore,
    split: ReviewSplit,
    budget: int,
) -> ReviewComparison:
    """Compare ``model`` and ``pulses`` on the exact same eligible pool and budget."""
    model_res = evaluate_review(store.records, split, budget, "model")
    pulses_res = evaluate_review(store.records, split, budget, "pulses")

    eligible_rows, _ = _extract_split_rows(store.records, split)
    rows_by_id = {row.shift_no: row for row in eligible_rows}

    full_model_order = select_top_k(
        [EligibleRecord(shift_no=r.shift_no, score=float(r.risk)) for r in eligible_rows if r.risk is not None],
        len(eligible_rows),
    )
    full_pulses_order = select_top_k(
        [EligibleRecord(shift_no=r.shift_no, score=float(r.geophone_pulses)) for r in eligible_rows],
        len(eligible_rows),
    )
    model_rank_map = {item.shift_no: rank for rank, item in enumerate(full_model_order, start=1)}
    pulses_rank_map = {item.shift_no: rank for rank, item in enumerate(full_pulses_order, start=1)}

    model_set = set(model_res.selected_shift_ids)
    pulses_set = set(pulses_res.selected_shift_ids)
    shared = sorted(model_set & pulses_set)
    model_only = [sid for sid in model_res.selected_shift_ids if sid not in pulses_set]
    pulses_only = [sid for sid in pulses_res.selected_shift_ids if sid not in model_set]

    disagreements: list[DisagreementRecord] = []
    for sid in model_only:
        row = rows_by_id[sid]
        assert row.risk is not None
        disagreements.append(
            DisagreementRecord(
                shift_no=sid,
                selected_by="model",
                model_risk=row.risk,
                model_rank=model_rank_map[sid],
                geophone_pulses=row.geophone_pulses,
                pulses_rank=pulses_rank_map[sid],
                shift_type=row.shift_type,
                bumps=row.bumps,
                bump_energy_j=row.bump_energy_j,
                hazard_next_shift=row.hazard_next_shift,
            )
        )
    for sid in pulses_only:
        row = rows_by_id[sid]
        assert row.risk is not None
        disagreements.append(
            DisagreementRecord(
                shift_no=sid,
                selected_by="pulses",
                model_risk=row.risk,
                model_rank=model_rank_map[sid],
                geophone_pulses=row.geophone_pulses,
                pulses_rank=pulses_rank_map[sid],
                shift_type=row.shift_type,
                bumps=row.bumps,
                bump_energy_j=row.bump_energy_j,
                hazard_next_shift=row.hazard_next_shift,
            )
        )

    return ReviewComparison(
        snapshot_id=store.snapshot_id,
        split=split,
        budget=budget,
        eligible_count=model_res.eligible_count,
        excluded_count=model_res.excluded_count,
        positives_in_pool=model_res.positives_in_pool,
        model=model_res,
        pulses=pulses_res,
        shared_shift_ids=shared,
        shared_count=len(shared),
        model_only_shift_ids=model_only,
        pulses_only_shift_ids=pulses_only,
        disagreements=disagreements,
        causal_alert_reference=causal_alert_summary(store.records, split),
    )
