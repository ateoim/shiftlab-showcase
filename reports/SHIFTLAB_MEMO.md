# ShiftLab Decision Memo

> **Research prototype only.** Retrospective study of historical UCI Seismic-Bumps records. Do not use for mine operations, staffing, evacuation, equipment, or safety decisions.

## Summary

At a 50-shift review budget on the holdout split, geophone pulse count found 4 positive shifts versus 1 for the Random Forest (+3 for the single sensor).

- **Snapshot ID:** `7a9972fe8fa2`
- **Evaluation window:** `holdout` (eligible shift IDs 1808–2583)
- **Eligible pool:** 776 shifts (0 warm-up / unscored shifts excluded; 26 high-energy next-shift events in pool)
- **Review budget:** 50 shifts (tie rule: `score descending, shift_no ascending`)
- **List overlap:** 11 shared shift IDs (39 model-only, 39 pulses-only)

## Equal-Budget Comparison (Retrospective Batch Queue)

| Method | Reviewed | Hits | False alarms | Misses | Correct negatives | Precision | Recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| Random forest (`model`) | 50 | 1 | 49 | 25 | 701 | 2.0% | 3.8% |
| Geophone pulse count (`pulses`) | 50 | 4 | 46 | 22 | 704 | 8.0% | 15.4% |

*Note:* Retrospective top-k ranking inspects the full evaluation period before selecting shifts and cannot be deployed as a live streaming alert rule without changing the procedure.

## Development vs Holdout Context

On development shifts (1266 eligible, 542 warm-up excluded, 59 positives) at the same budget of 50:
- **Random forest:** 9 hits / 41 false alarms (precision 18.0%, recall 15.3%).
- **Geophone pulse count:** 7 hits / 43 false alarms (precision 14.0%, recall 11.9%).
- **Shared IDs on development:** 20.

Because the holdout window has already been examined, treat these holdout figures as descriptive evidence rather than a new independent validation.

## Separate Reference: Saved Causal Alert Policy

On the same `holdout` pool (776 shifts, 26 positives), the saved rolling-quantile causal alert policy flagged **92** shifts: **5** hits, **87** false alarms, and **21** misses (precision 5.4%, recall 19.2%). This threshold only used prior forecasts and is kept separate from the retrospective top-k batch queue.

## Concrete Case Examples

- **Missed event (model queue):** Shift `1825` (Production, model risk 4.74%, geophone pulses 696, bumps 2, saved alert=0) was followed by a high-energy event (`hazard_next_shift=1`) but was not inside the model's selected review budget.
- **False alarm (model queue):** Shift `2033` (Production, model risk 13.88%, geophone pulses 722, bumps 2, saved alert=1) was selected by the model queue but no high-energy event followed (`hazard_next_shift=0`).
- **Disagreement example (pulse-only hit):** Shift `2208` (Production, model risk 6.18%, geophone pulses 1155, bumps 2) was selected by geophone pulse count, missed by the model queue, and followed by a high-energy event.

## Uncertainty, Limitations, and Next Experiment

- **Small positive count:** Only 26 positive shifts appear in the `holdout` pool, so differences of a few hits are highly sensitive to period drift.
- **Single-site scope:** Records come from two working longwalls of one Polish coal mine with no explicit timestamps, mine coordinates, or boundary markers between longwalls.
- **Non-operational boundary:** The target label indicates a high-energy seismic event (>= 10^4 J) in the following shift; it does not predict rockbursts or certify safe working conditions.
- **Next experiment:** Freeze one candidate ranking policy and prospective threshold rule before evaluating on genuinely new, previously uninspected shifts with explicit longwall/time metadata and confirmed operational review costs.

## Data Attribution

Source dataset: Sikora, M. & Wrobel, L. (2010). *seismic-bumps*. UCI Machine Learning Repository. https://doi.org/10.24432/C5W902 — licensed under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Derived outputs in `outputs/` and this memo are computed deterministically from the saved forward-prediction snapshot without external API calls.
