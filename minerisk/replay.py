"""Historical replay service for ShiftLab.

Loads immutable saved snapshot artefacts from ``outputs/`` and exposes two
strictly disjoint Pydantic models:

- ``ShiftObservation``: whitelisted fields available at or before ``shift_no``
  (never includes ``hazard_next_shift`` or any row with ``shift_no > target``).
- ``ShiftOutcome``: the subsequent-shift label and classification, returned
  only on explicit reveal.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from .data import ROOT

DEFAULT_OUT_DIR = ROOT / "outputs"
REQUIRED_FILES = ("shifts.csv", "metrics.json", "explanations.csv", "leaderboard.csv")
REQUIRED_SHIFT_COLUMNS = (
    "shift_no",
    "shift_type",
    "bumps",
    "bump_energy_j",
    "geophone_pulses",
    "geophone_energy",
    "seismic_grade",
    "risk",
    "alert",
    "hazard_next_shift",
    "hazard_rate_63",
    "in_holdout",
    "anomaly_score",
    "anomaly_flag",
)

SplitName = Literal["warmup", "development", "holdout"]
OutcomeClassification = Literal["hit", "miss", "false_alarm", "correct_negative"]


class SnapshotError(RuntimeError):
    """Raised when saved snapshot artefacts are missing, malformed, or inconsistent."""


class ShiftNotFoundError(KeyError):
    """Raised when a requested zero-based shift_no does not exist in the snapshot."""

    def __init__(self, shift_no: int) -> None:
        self.shift_no = shift_no
        super().__init__(f"Shift {shift_no} was not found in the loaded snapshot.")


class PriorShiftPoint(BaseModel):
    """Whitelisted observation fields for a shift at or before the replayed shift."""

    model_config = ConfigDict(extra="forbid")

    shift_no: int
    shift_type: str
    bumps: int
    bump_energy_j: int
    geophone_pulses: int
    geophone_energy: int
    seismic_grade: str
    hazard_rate_63: float
    risk: float | None
    alert: int
    anomaly_score: float | None
    anomaly_flag: int | None


class FeatureContribution(BaseModel):
    """One feature group's Shapley contribution to a holdout forecast."""

    model_config = ConfigDict(extra="forbid")

    feature_group: str
    contribution: float


class ShiftExplanation(BaseModel):
    """Grouped Shapley explanation for a holdout shift."""

    model_config = ConfigDict(extra="forbid")

    base: float
    contributions: list[FeatureContribution]
    top_driver_summary: str


class ShiftObservation(BaseModel):
    """Strict observation payload available at ``shift_no`` with future outcomes withheld."""

    model_config = ConfigDict(extra="forbid")

    shift_no: int
    split: SplitName
    shift_type: str
    bumps: int
    bump_energy_j: int
    geophone_pulses: int
    geophone_energy: int
    seismic_grade: str
    hazard_rate_63: float
    risk: float | None
    risk_available: bool
    alert: int
    anomaly_score: float | None
    anomaly_flag: int | None
    z_scores: dict[str, float]
    prior_history: list[PriorShiftPoint]
    explanation: ShiftExplanation | None
    explanation_available: bool
    explanation_note: str
    outcome_hidden: Literal[True] = True


class ShiftOutcome(BaseModel):
    """Historical next-shift outcome revealed only on explicit request."""

    model_config = ConfigDict(extra="forbid")

    shift_no: int
    split: SplitName
    hazard_next_shift: int
    alert: int
    classification: OutcomeClassification
    plain_english_summary: str


class SnapshotHealth(BaseModel):
    """Readiness summary for the loaded immutable snapshot."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["ready"] = "ready"
    snapshot_id: str
    row_count: int
    warmup_shifts: int
    development_scored_shifts: int
    holdout_shifts: int
    holdout_start: int
    explanations_count: int
    selected_model: str
    best_baseline: str


@dataclass(frozen=True)
class RawShiftRecord:
    """Internal validated row from ``shifts.csv``."""

    shift_no: int
    split: SplitName
    shift_type: str
    bumps: int
    bump_energy_j: int
    geophone_pulses: int
    geophone_energy: int
    seismic_grade: str
    risk: float | None
    alert: int
    hazard_next_shift: int
    hazard_rate_63: float
    in_holdout: int
    anomaly_score: float | None
    anomaly_flag: int | None
    z_scores: tuple[tuple[str, float], ...]


def _parse_int(value: str, field: str, row_idx: int) -> int:
    text = (value or "").strip()
    if text == "":
        raise SnapshotError(f"Missing integer value for '{field}' at row index {row_idx}.")
    try:
        parsed = int(text)
    except ValueError as exc:
        raise SnapshotError(f"Invalid integer '{value}' for '{field}' at row index {row_idx}.") from exc
    return parsed


def _parse_binary(value: str, field: str, row_idx: int) -> int:
    parsed = _parse_int(value, field, row_idx)
    if parsed not in (0, 1):
        raise SnapshotError(f"Expected 0 or 1 for '{field}' at row index {row_idx}, got {parsed}.")
    return parsed


def _parse_float(value: str, field: str, row_idx: int) -> float:
    text = (value or "").strip()
    if text == "":
        raise SnapshotError(f"Missing float value for '{field}' at row index {row_idx}.")
    try:
        parsed = float(text)
    except ValueError as exc:
        raise SnapshotError(f"Invalid float '{value}' for '{field}' at row index {row_idx}.") from exc
    if not math.isfinite(parsed):
        raise SnapshotError(f"Non-finite value '{value}' for '{field}' at row index {row_idx}.")
    return parsed


def _parse_optional_float(value: str, field: str, row_idx: int) -> float | None:
    text = (value or "").strip()
    if text == "":
        return None
    return _parse_float(text, field, row_idx)


def _parse_optional_binary(value: str, field: str, row_idx: int) -> int | None:
    text = (value or "").strip()
    if text == "":
        return None
    try:
        parsed_float = float(text)
    except ValueError as exc:
        raise SnapshotError(f"Invalid binary value '{value}' for '{field}' at row index {row_idx}.") from exc
    if not math.isfinite(parsed_float) or parsed_float not in (0.0, 1.0):
        raise SnapshotError(f"Expected 0 or 1 for '{field}' at row index {row_idx}, got {value!r}.")
    return int(parsed_float)


def _classify(alert: int, hazard_next_shift: int) -> OutcomeClassification:
    if alert == 1 and hazard_next_shift == 1:
        return "hit"
    if alert == 0 and hazard_next_shift == 1:
        return "miss"
    if alert == 1 and hazard_next_shift == 0:
        return "false_alarm"
    return "correct_negative"


def _format_driver_summary(base: float, contributions: list[FeatureContribution]) -> str:
    if not contributions:
        return (
            f"No grouped feature contributions were recorded relative to the "
            f"{100 * base:.1f}% fold baseline."
        )
    top = contributions[0]
    direction = "increased" if top.contribution >= 0 else "reduced"
    delta_pp = abs(100 * top.contribution)
    return (
        f"{top.feature_group} {direction} the model's score by {delta_pp:.1f} percentage points "
        f"relative to the {100 * base:.1f}% fold baseline. "
        "This describes model behaviour, not physical cause."
    )


def _format_outcome_summary(
    record: RawShiftRecord,
    classification: OutcomeClassification,
    explanation: ShiftExplanation | None,
) -> str:
    label_text = (
        "a high-energy seismic bump (>= 10^4 J) occurred in the next shift"
        if record.hazard_next_shift == 1
        else "no high-energy seismic bump occurred in the next shift"
    )
    alert_text = "The saved causal alert rule flagged this shift" if record.alert == 1 else "No causal alert was raised on this shift"
    labels = {
        "hit": "Hit (alert raised before a high-energy event).",
        "miss": "Miss (high-energy event occurred with no alert raised).",
        "false_alarm": "False alarm (alert raised with no high-energy event following).",
        "correct_negative": "Correct negative (no alert raised and no high-energy event followed).",
    }
    base_msg = f"{labels[classification]} {alert_text}, and {label_text}."
    if explanation is not None:
        return f"{base_msg} {explanation.top_driver_summary}"
    return base_msg


class SnapshotStore:
    """Read-only in-memory store backed by validated snapshot artefacts."""

    def __init__(
        self,
        out_dir: Path,
        snapshot_id: str,
        metrics: dict,
        records: tuple[RawShiftRecord, ...],
        explanations: dict[int, ShiftExplanation],
    ) -> None:
        self.out_dir = out_dir
        self.snapshot_id = snapshot_id
        self.metrics = metrics
        self.records = records
        self._by_id: dict[int, int] = {rec.shift_no: idx for idx, rec in enumerate(records)}
        self._explanations = explanations

    @property
    def shift_ids(self) -> list[int]:
        return [rec.shift_no for rec in self.records]

    def health(self) -> SnapshotHealth:
        warmup = sum(1 for r in self.records if r.split == "warmup")
        dev_scored = sum(1 for r in self.records if r.split == "development")
        holdout = sum(1 for r in self.records if r.split == "holdout")
        holdout_start = int(self.metrics["split"]["development_shifts"])
        return SnapshotHealth(
            status="ready",
            snapshot_id=self.snapshot_id,
            row_count=len(self.records),
            warmup_shifts=warmup,
            development_scored_shifts=dev_scored,
            holdout_shifts=holdout,
            holdout_start=holdout_start,
            explanations_count=len(self._explanations),
            selected_model=str(self.metrics["selected"]["model"]),
            best_baseline=str(self.metrics["selected"]["best_baseline"]),
        )

    def get_raw_record(self, shift_no: int) -> RawShiftRecord:
        idx = self._by_id.get(shift_no)
        if idx is None:
            raise ShiftNotFoundError(shift_no)
        return self.records[idx]

    def get_observation(self, shift_no: int, history_window: int = 21) -> ShiftObservation:
        if isinstance(history_window, bool) or not isinstance(history_window, int):
            raise TypeError("history_window must be an integer.")
        if history_window < 1:
            raise ValueError("history_window must be a positive integer.")
        idx = self._by_id.get(shift_no)
        if idx is None:
            raise ShiftNotFoundError(shift_no)
        target = self.records[idx]
        start = max(0, idx - history_window + 1)
        history_rows = [
            PriorShiftPoint(
                shift_no=row.shift_no,
                shift_type=row.shift_type,
                bumps=row.bumps,
                bump_energy_j=row.bump_energy_j,
                geophone_pulses=row.geophone_pulses,
                geophone_energy=row.geophone_energy,
                seismic_grade=row.seismic_grade,
                hazard_rate_63=row.hazard_rate_63,
                risk=row.risk,
                alert=row.alert,
                anomaly_score=row.anomaly_score,
                anomaly_flag=row.anomaly_flag,
            )
            for row in self.records[start : idx + 1]
            if row.shift_no <= target.shift_no
        ]
        explanation = self._explanations.get(shift_no)
        if explanation is not None:
            explanation_note = (
                "Grouped Shapley contributions for this holdout forecast. "
                "Shows model behaviour, not physical cause."
            )
        else:
            explanation_note = (
                "Grouped Shapley explanations are recorded for holdout shifts only "
                f"(shift_no >= {self.metrics['split']['development_shifts']})."
            )
        return ShiftObservation(
            shift_no=target.shift_no,
            split=target.split,
            shift_type=target.shift_type,
            bumps=target.bumps,
            bump_energy_j=target.bump_energy_j,
            geophone_pulses=target.geophone_pulses,
            geophone_energy=target.geophone_energy,
            seismic_grade=target.seismic_grade,
            hazard_rate_63=target.hazard_rate_63,
            risk=target.risk,
            risk_available=target.risk is not None,
            alert=target.alert,
            anomaly_score=target.anomaly_score,
            anomaly_flag=target.anomaly_flag,
            z_scores=dict(target.z_scores),
            prior_history=history_rows,
            explanation=explanation,
            explanation_available=explanation is not None,
            explanation_note=explanation_note,
            outcome_hidden=True,
        )

    def get_outcome(self, shift_no: int) -> ShiftOutcome:
        record = self.get_raw_record(shift_no)
        classification = _classify(record.alert, record.hazard_next_shift)
        explanation = self._explanations.get(shift_no)
        return ShiftOutcome(
            shift_no=record.shift_no,
            split=record.split,
            hazard_next_shift=record.hazard_next_shift,
            alert=record.alert,
            classification=classification,
            plain_english_summary=_format_outcome_summary(record, classification, explanation),
        )


def _compute_snapshot_id(out_dir: Path) -> str:
    digest = hashlib.sha256()
    for name in REQUIRED_FILES:
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update((out_dir / name).read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()[:12]


def _load_explanations(path: Path) -> dict[int, ShiftExplanation]:
    try:
        with path.open(encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            if not reader.fieldnames or "shift_no" not in reader.fieldnames or "base" not in reader.fieldnames:
                raise SnapshotError("explanations.csv must contain 'shift_no' and 'base' columns.")
            group_cols = [col for col in reader.fieldnames if col not in ("shift_no", "base")]
            explanations: dict[int, ShiftExplanation] = {}
            for row_idx, row in enumerate(reader):
                shift_no = _parse_int(row["shift_no"], "shift_no", row_idx)
                if shift_no in explanations:
                    raise SnapshotError(f"Duplicate shift_no {shift_no} in explanations.csv.")
                base = _parse_float(row["base"], "base", row_idx)
                contributions = [
                    FeatureContribution(
                        feature_group=col,
                        contribution=_parse_float(row[col], col, row_idx),
                    )
                    for col in group_cols
                ]
                contributions.sort(key=lambda item: (-abs(item.contribution), item.feature_group))
                explanations[shift_no] = ShiftExplanation(
                    base=base,
                    contributions=contributions,
                    top_driver_summary=_format_driver_summary(base, contributions),
                )
    except OSError as exc:
        raise SnapshotError(f"Failed to read explanations.csv: {exc}") from exc
    return explanations


def load_snapshot(out_dir: Path = DEFAULT_OUT_DIR) -> SnapshotStore:
    """Validate and load saved ShiftLab snapshot artefacts from ``out_dir``."""
    out_dir = Path(out_dir)
    missing = [name for name in REQUIRED_FILES if not (out_dir / name).is_file()]
    if missing:
        raise SnapshotError(
            f"Missing required snapshot artefact(s) in {out_dir}: {', '.join(missing)}."
        )

    try:
        metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SnapshotError(f"Invalid metrics.json: {exc}") from exc

    for section in ("data", "split", "selected", "alerts"):
        if section not in metrics or not isinstance(metrics[section], dict):
            raise SnapshotError(f"metrics.json is missing required section '{section}'.")

    if "development_shifts" not in metrics["split"]:
        raise SnapshotError("metrics.json split section is missing 'development_shifts'.")
    for key in ("model", "best_baseline"):
        if not metrics["selected"].get(key):
            raise SnapshotError(f"metrics.json selected section is missing '{key}'.")

    # Verify leaderboard.csv is readable and non-empty.
    try:
        with (out_dir / "leaderboard.csv").open(encoding="utf-8", newline="") as stream:
            lb_reader = csv.DictReader(stream)
            if not lb_reader.fieldnames or "model" not in lb_reader.fieldnames:
                raise SnapshotError("leaderboard.csv is missing expected columns.")
            if not list(lb_reader):
                raise SnapshotError("leaderboard.csv contains no rows.")
    except OSError as exc:
        raise SnapshotError(f"Failed to read leaderboard.csv: {exc}") from exc

    explanations = _load_explanations(out_dir / "explanations.csv")

    records: list[RawShiftRecord] = []
    seen_ids: set[int] = set()
    try:
        with (out_dir / "shifts.csv").open(encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            if not reader.fieldnames:
                raise SnapshotError("shifts.csv has no header row.")
            missing_cols = [col for col in REQUIRED_SHIFT_COLUMNS if col not in reader.fieldnames]
            if missing_cols:
                raise SnapshotError(f"shifts.csv is missing required column(s): {', '.join(missing_cols)}.")
            z_cols = [col for col in reader.fieldnames if col.startswith("z_")]

            for row_idx, row in enumerate(reader):
                shift_no = _parse_int(row["shift_no"], "shift_no", row_idx)
                if shift_no in seen_ids:
                    raise SnapshotError(f"Duplicate shift_no {shift_no} in shifts.csv.")
                seen_ids.add(shift_no)

                risk = _parse_optional_float(row["risk"], "risk", row_idx)
                if risk is not None and not (0.0 <= risk <= 1.0):
                    raise SnapshotError(f"risk out of [0, 1] range at shift {shift_no}: {risk}.")

                in_holdout = _parse_binary(row["in_holdout"], "in_holdout", row_idx)
                split: SplitName
                if in_holdout == 1:
                    split = "holdout"
                elif risk is None:
                    split = "warmup"
                else:
                    split = "development"

                z_pairs: list[tuple[str, float]] = []
                for z_col in z_cols:
                    z_val = _parse_optional_float(row[z_col], z_col, row_idx)
                    if z_val is not None:
                        z_pairs.append((z_col[2:], z_val))

                records.append(
                    RawShiftRecord(
                        shift_no=shift_no,
                        split=split,
                        shift_type=row["shift_type"].strip(),
                        bumps=_parse_int(row["bumps"], "bumps", row_idx),
                        bump_energy_j=_parse_int(row["bump_energy_j"], "bump_energy_j", row_idx),
                        geophone_pulses=_parse_int(row["geophone_pulses"], "geophone_pulses", row_idx),
                        geophone_energy=_parse_int(row["geophone_energy"], "geophone_energy", row_idx),
                        seismic_grade=row["seismic_grade"].strip(),
                        risk=risk,
                        alert=_parse_binary(row["alert"], "alert", row_idx),
                        hazard_next_shift=_parse_binary(row["hazard_next_shift"], "hazard_next_shift", row_idx),
                        hazard_rate_63=_parse_float(row["hazard_rate_63"], "hazard_rate_63", row_idx),
                        in_holdout=in_holdout,
                        anomaly_score=_parse_optional_float(row["anomaly_score"], "anomaly_score", row_idx),
                        anomaly_flag=_parse_optional_binary(row["anomaly_flag"], "anomaly_flag", row_idx),
                        z_scores=tuple(z_pairs),
                    )
                )
    except OSError as exc:
        raise SnapshotError(f"Failed to read shifts.csv: {exc}") from exc

    if not records:
        raise SnapshotError("shifts.csv contains no shift records.")

    # Ensure deterministic ascending shift_no order internally.
    records.sort(key=lambda rec: rec.shift_no)

    expected_rows = metrics["data"].get("shifts")
    if expected_rows is not None and len(records) != int(expected_rows):
        raise SnapshotError(
            f"shifts.csv row count ({len(records)}) disagrees with metrics.json ({expected_rows})."
        )

    holdout_count = sum(1 for r in records if r.in_holdout == 1)
    expected_holdout = metrics["split"].get("holdout_shifts")
    if expected_holdout is not None and holdout_count != int(expected_holdout):
        raise SnapshotError(
            f"shifts.csv holdout count ({holdout_count}) disagrees with metrics.json ({expected_holdout})."
        )

    snapshot_id = _compute_snapshot_id(out_dir)
    return SnapshotStore(
        out_dir=out_dir,
        snapshot_id=snapshot_id,
        metrics=metrics,
        records=tuple(records),
        explanations=explanations,
    )
