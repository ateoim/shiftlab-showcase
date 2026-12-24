"""Deterministic Markdown decision memo exporter for ShiftLab.

Every figure is computed directly from the same ``SnapshotStore`` and
``ReviewComparison`` objects used by the API and Streamlit UI. Runs offline
with zero credentials and zero paid inference.

Usage:
    python -m minerisk.memo --split holdout --budget 50 --out reports/SHIFTLAB_MEMO.md
"""
from __future__ import annotations

import argparse
from pathlib import Path

from .data import ROOT
from .replay import DEFAULT_OUT_DIR, RawShiftRecord, SnapshotStore, load_snapshot
from .review import ReviewComparison, ReviewSplit, compare_methods

DEFAULT_MEMO_PATH = ROOT / "reports" / "SHIFTLAB_MEMO.md"


def _fmt_pct(value: float | None) -> str:
    if value is None:
        return "N/A (undefined)"
    return f"{100 * value:.1f}%"


def _verdict_sentence(comparison: ReviewComparison) -> str:
    m_hits = comparison.model.hits
    p_hits = comparison.pulses.hits
    if comparison.budget == 0:
        return (
            "With a review budget of 0 shifts, neither ranking selected any records "
            "(precision is undefined)."
        )
    if m_hits > p_hits:
        return (
            f"At a {comparison.budget}-shift review budget on the {comparison.split} split, "
            f"the Random Forest found {m_hits} positive shifts versus {p_hits} for geophone "
            f"pulse count (+{m_hits - p_hits} for the model)."
        )
    if p_hits > m_hits:
        return (
            f"At a {comparison.budget}-shift review budget on the {comparison.split} split, "
            f"geophone pulse count found {p_hits} positive shifts versus {m_hits} for the "
            f"Random Forest (+{p_hits - m_hits} for the single sensor)."
        )
    return (
        f"At a {comparison.budget}-shift review budget on the {comparison.split} split, "
        f"both methods tied with {m_hits} positive shifts each."
    )


def _find_examples(
    store: SnapshotStore,
    comparison: ReviewComparison,
) -> tuple[RawShiftRecord | None, RawShiftRecord | None, RawShiftRecord | None]:
    """Locate one model miss, one model false alarm, and one pulse-only hit (if any exist)."""
    split_rows = [
        r
        for r in store.records
        if (r.in_holdout == 1 if comparison.split == "holdout" else r.in_holdout == 0)
        and r.risk is not None
    ]
    rows_by_id = {r.shift_no: r for r in split_rows}
    model_selected = set(comparison.model.selected_shift_ids)

    # First missed positive in the split (lowest shift_no not selected by model).
    miss_example = next(
        (r for r in split_rows if r.hazard_next_shift == 1 and r.shift_no not in model_selected),
        None,
    )
    # Highest-ranked false alarm selected by the model.
    false_alarm_example = next(
        (
            rows_by_id[sid]
            for sid in comparison.model.selected_shift_ids
            if rows_by_id[sid].hazard_next_shift == 0
        ),
        None,
    )
    # Highest-ranked disagreement hit found by pulses only (or any disagreement if none).
    disagreement_hit = next(
        (
            rows_by_id[d.shift_no]
            for d in comparison.disagreements
            if d.selected_by == "pulses" and d.hazard_next_shift == 1
        ),
        None,
    )
    return miss_example, false_alarm_example, disagreement_hit


def render_decision_memo(
    store: SnapshotStore,
    split: ReviewSplit = "holdout",
    budget: int = 50,
) -> str:
    """Render a deterministic Markdown decision memo traced to saved artefacts."""
    comparison = compare_methods(store, split, budget)
    dev_reference: ReviewComparison | None = None
    if split == "holdout":
        dev_eligible = sum(1 for r in store.records if r.in_holdout == 0 and r.risk is not None)
        if budget <= dev_eligible:
            dev_reference = compare_methods(store, "development", budget)

    miss_ex, fa_ex, pulse_hit_ex = _find_examples(store, comparison)
    causal = comparison.causal_alert_reference
    split_rows = [
        r
        for r in store.records
        if (r.in_holdout == 1 if split == "holdout" else r.in_holdout == 0) and r.risk is not None
    ]
    id_range = f"{split_rows[0].shift_no}–{split_rows[-1].shift_no}" if split_rows else "none"

    lines: list[str] = [
        "# ShiftLab Decision Memo",
        "",
        ("> **Research prototype only.** Retrospective study of historical UCI Seismic-Bumps records. "
        "Do not use for mine operations, staffing, evacuation, equipment, or safety decisions."),
        "",
        "## Summary",
        "",
        _verdict_sentence(comparison),
        "",
        f"- **Snapshot ID:** `{comparison.snapshot_id}`",
        f"- **Evaluation window:** `{comparison.split}` (eligible shift IDs {id_range})",
        (f"- **Eligible pool:** {comparison.eligible_count} shifts "
        f"({comparison.excluded_count} warm-up / unscored shifts excluded; "
        f"{comparison.positives_in_pool} high-energy next-shift events in pool)"),
        f"- **Review budget:** {comparison.budget} shifts (tie rule: `{comparison.model.tie_rule}`)",
        (f"- **List overlap:** {comparison.shared_count} shared shift IDs "
        f"({len(comparison.model_only_shift_ids)} model-only, "
        f"{len(comparison.pulses_only_shift_ids)} pulses-only)"),
        "",
        "## Equal-Budget Comparison (Retrospective Batch Queue)",
        "",
        "| Method | Reviewed | Hits | False alarms | Misses | Correct negatives | Precision | Recall |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        (
            f"| Random forest (`model`) | {comparison.model.reviewed_count} | {comparison.model.hits} | "
            f"{comparison.model.false_alarms} | {comparison.model.misses} | "
            f"{comparison.model.correct_negatives} | {_fmt_pct(comparison.model.precision)} | "
            f"{_fmt_pct(comparison.model.recall)} |"
        ),
        (
            f"| Geophone pulse count (`pulses`) | {comparison.pulses.reviewed_count} | {comparison.pulses.hits} | "
            f"{comparison.pulses.false_alarms} | {comparison.pulses.misses} | "
            f"{comparison.pulses.correct_negatives} | {_fmt_pct(comparison.pulses.precision)} | "
            f"{_fmt_pct(comparison.pulses.recall)} |"
        ),
        "",
        ("*Note:* Retrospective top-k ranking inspects the full evaluation period before selecting shifts "
        "and cannot be deployed as a live streaming alert rule without changing the procedure."),
    ]

    if dev_reference is not None:
        lines.extend(
            [
                "",
                "## Development vs Holdout Context",
                "",
                (f"On development shifts ({dev_reference.eligible_count} eligible, "
                f"{dev_reference.excluded_count} warm-up excluded, "
                f"{dev_reference.positives_in_pool} positives) at the same budget of {budget}:"),
                (f"- **Random forest:** {dev_reference.model.hits} hits / {dev_reference.model.false_alarms} false alarms "
                f"(precision {_fmt_pct(dev_reference.model.precision)}, recall {_fmt_pct(dev_reference.model.recall)})."),
                (f"- **Geophone pulse count:** {dev_reference.pulses.hits} hits / {dev_reference.pulses.false_alarms} false alarms "
                f"(precision {_fmt_pct(dev_reference.pulses.precision)}, recall {_fmt_pct(dev_reference.pulses.recall)})."),
                f"- **Shared IDs on development:** {dev_reference.shared_count}.",
                "",
                ("Because the holdout window has already been examined, treat these holdout figures as descriptive "
                "evidence rather than a new independent validation."),
            ]
        )

    lines.extend(
        [
            "",
            "## Separate Reference: Saved Causal Alert Policy",
            "",
            (f"On the same `{causal.split}` pool ({causal.eligible_count} shifts, {causal.positives} positives), "
            f"the saved rolling-quantile causal alert policy flagged **{causal.alerts}** shifts: "
            f"**{causal.hits}** hits, **{causal.false_alarms}** false alarms, and **{causal.misses}** misses "
            f"(precision {_fmt_pct(causal.precision)}, recall {_fmt_pct(causal.recall)}). "
            "This threshold only used prior forecasts and is kept separate from the retrospective top-k batch queue."),
            "",
            "## Concrete Case Examples",
            "",
        ]
    )

    if miss_ex is not None:
        lines.append(
            f"- **Missed event (model queue):** Shift `{miss_ex.shift_no}` ({miss_ex.shift_type}, "
            f"model risk {100 * (miss_ex.risk or 0.0):.2f}%, geophone pulses {miss_ex.geophone_pulses}, "
            f"bumps {miss_ex.bumps}, saved alert={miss_ex.alert}) was followed by a high-energy event "
            "(`hazard_next_shift=1`) but was not inside the model's selected review budget."
        )
    else:
        lines.append("- **Missed event (model queue):** None in this split/budget configuration.")

    if fa_ex is not None:
        lines.append(
            f"- **False alarm (model queue):** Shift `{fa_ex.shift_no}` ({fa_ex.shift_type}, "
            f"model risk {100 * (fa_ex.risk or 0.0):.2f}%, geophone pulses {fa_ex.geophone_pulses}, "
            f"bumps {fa_ex.bumps}, saved alert={fa_ex.alert}) was selected by the model queue "
            "but no high-energy event followed (`hazard_next_shift=0`)."
        )
    else:
        lines.append("- **False alarm (model queue):** None in this split/budget configuration.")

    if pulse_hit_ex is not None:
        lines.append(
            f"- **Disagreement example (pulse-only hit):** Shift `{pulse_hit_ex.shift_no}` "
            f"({pulse_hit_ex.shift_type}, model risk {100 * (pulse_hit_ex.risk or 0.0):.2f}%, "
            f"geophone pulses {pulse_hit_ex.geophone_pulses}, bumps {pulse_hit_ex.bumps}) was selected "
            "by geophone pulse count, missed by the model queue, and followed by a high-energy event."
        )
    else:
        lines.append("- **Disagreement example (pulse-only hit):** None in this split/budget configuration.")

    lines.extend(
        [
            "",
            "## Uncertainty, Limitations, and Next Experiment",
            "",
            (f"- **Small positive count:** Only {comparison.positives_in_pool} positive shifts appear in the "
            f"`{comparison.split}` pool, so differences of a few hits are highly sensitive to period drift."),
            ("- **Single-site scope:** Records come from two working longwalls of one Polish coal mine with no "
            "explicit timestamps, mine coordinates, or boundary markers between longwalls."),
            ("- **Non-operational boundary:** The target label indicates a high-energy seismic event (>= 10^4 J) "
            "in the following shift; it does not predict rockbursts or certify safe working conditions."),
            ("- **Next experiment:** Freeze one candidate ranking policy and prospective threshold rule before "
            "evaluating on genuinely new, previously uninspected shifts with explicit longwall/time metadata "
            "and confirmed operational review costs."),
            "",
            "## Data Attribution",
            "",
            ("Source dataset: Sikora, M. & Wrobel, L. (2010). *seismic-bumps*. UCI Machine Learning Repository. "
            "https://doi.org/10.24432/C5W902 — licensed under CC BY 4.0 "
            "(https://creativecommons.org/licenses/by/4.0/). "
            "Derived outputs in `outputs/` and this memo are computed deterministically from the saved "
            "forward-prediction snapshot without external API calls."),
            "",
        ]
    )
    return "\n".join(lines)


def write_decision_memo(
    out_path: Path = DEFAULT_MEMO_PATH,
    out_dir: Path = DEFAULT_OUT_DIR,
    split: ReviewSplit = "holdout",
    budget: int = 50,
) -> Path:
    """Generate and write the deterministic ShiftLab decision memo to ``out_path``."""
    store = load_snapshot(out_dir)
    content = render_decision_memo(store, split=split, budget=budget)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(content, encoding="utf-8")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Export deterministic ShiftLab decision memo.")
    parser.add_argument("--split", choices=("development", "holdout"), default="holdout")
    parser.add_argument("--budget", type=int, default=50)
    parser.add_argument("--out", type=Path, default=DEFAULT_MEMO_PATH)
    args = parser.parse_args()
    written = write_decision_memo(out_path=args.out, split=args.split, budget=args.budget)
    print(f"Wrote {written}")


if __name__ == "__main__":
    main()
