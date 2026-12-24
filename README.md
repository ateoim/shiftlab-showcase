# ShiftLab — Historical Mine Forecast Replay & Equal-Budget Review

ShiftLab compares two ways to choose historical mine shifts for review. With a limit of 50 cases, the random forest found nine positive records in development and one in the later period. A single geophone signal found seven and four. Explore a disagreement, inspect what was available at the time, and reproduce the comparison locally.

> **Research prototype only.** Educational retrospective study of the [UCI Seismic-Bumps dataset](https://doi.org/10.24432/C5W902) (Sikora & Wrobel, 2010, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). The target indicates a high-energy seismic event ($\ge 10^4\text{ J}$) in the next shift. It is not a rockburst prediction and must never be used for mine operations, staffing, evacuation, or safety decisions.

![ShiftLab Replay & Reveal on Shift 2208](docs/shiftlab-replay.png)

![ShiftLab Retrospective Top-50 Comparison (Holdout)](docs/shiftlab-compare.png)

## Worked Results (Reproducible Locally in Under 2 Minutes)

| Split (eligible IDs) | Excluded warm-up | Positives | Random forest (`model`, top 50) | Geophone pulses (`pulses`, top 50) | Shared IDs |
|---|---:|---:|---|---|---:|
| Development (`542–1807`, 1,266) | 542 | 59 | **9 hits**, 41 false (18.0% prec / 15.3% rec) | **7 hits**, 43 false (14.0% prec / 11.9% rec) | 20 |
| Holdout (`1808–2583`, 776) | 0 | 26 | **1 hit**, 49 false (2.0% prec / 3.8% rec) | **4 hits**, 46 false (8.0% prec / 15.4% rec) | 11 |

- **Pulse-only holdout hits:** Shifts `2208` (1,155 pulses, 6.18% model risk), `2209`, and `2249`.
- **Top model false alarm on holdout:** Shift `2033` (13.88% model risk, `alert=1`, no event followed).
- **Separate causal alert policy reference (holdout):** 92 alerts raised → 5 hits, 87 false alarms, 21 misses (thresholds used prior forecasts only; kept separate from retrospective full-period top-50 batch ranking).

## Quick Start (Python 3.12, Offline)

```powershell
# Windows PowerShell (on macOS/Linux use python3.12 and .venv/bin/python)
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt

# Run all 48 automated tests (replay leakage, tie rules, API contracts, memo, Streamlit UI)
.venv\Scripts\python.exe -m pytest -q

# Start local FastAPI service on loopback (OpenAPI docs at http://127.0.0.1:8000/docs)
.venv\Scripts\python.exe -m uvicorn minerisk.api:app --host 127.0.0.1 --port 8000

# Start Streamlit walkthrough in a second terminal (http://127.0.0.1:8501)
.venv\Scripts\python.exe -m streamlit run app.py --server.address=127.0.0.1 --server.port=8501

# Export deterministic Markdown decision memo (offline, no API keys)
.venv\Scripts\python.exe -m minerisk.memo --split holdout --budget 50 --out reports/SHIFTLAB_MEMO.md
```

### API Smoke-Test Examples

```bash
# 1. Health & snapshot verification
curl -s http://127.0.0.1:8000/health

# 2. Historical observation (outcome withheld; never serialises hazard_next_shift)
curl -s http://127.0.0.1:8000/shifts/2208

# 3. Explicit reveal of historical next-shift outcome
curl -s http://127.0.0.1:8000/shifts/2208/outcome

# 4. Valid equal-budget holdout comparison (geophone pulses top-50 -> 4 hits)
curl -s -X POST http://127.0.0.1:8000/review \
  -H "Content-Type: application/json" \
  -d '{"split":"holdout","budget":50,"method":"pulses"}'

# 5. Intentional invalid budget -> HTTP 422 with eligible_count=776
curl -i -X POST http://127.0.0.1:8000/review \
  -H "Content-Type: application/json" \
  -d '{"split":"holdout","budget":900,"method":"model"}'
```

## API Endpoints

| Route | Behaviour |
|---|---|
| `GET /health` | Readiness status, snapshot hash (`7a9972fe8fa2`), and row counts (`503` if an artefact is missing or corrupt). |
| `GET /shifts/{shift_no}` | Whitelisted observation, bounded prior history ($\le \text{shift\_no}$), and holdout Shapley contributions. Never serialises future labels. |
| `GET /shifts/{shift_no}/outcome` | Explicit reveal of `hazard_next_shift` and classification (`hit`, `miss`, `false_alarm`, `correct_negative`). |
| `POST /review` | Strict retrospective ranking (`split`, `budget`, `method`; `422` with `eligible_count` on invalid or oversized budgets). |
| `POST /review/compare` | Side-by-side equal-budget comparison, shared IDs, disagreements, and separate causal alert summary. |

## Architecture & Guarantees

- **Disjoint replay models (`minerisk/replay.py`):** `ShiftObservation` and `ShiftOutcome` are strict Pydantic v2 models (`extra="forbid"`). Warm-up records (`0–541`) explicitly preserve `risk=None` rather than imputing `0.0`.
- **Label-free ranking (`minerisk/review.py`):** `select_top_k` receives only `(shift_no, score)` pairs, ranks descending by score with ascending `shift_no` tie-breaking, and joins labels strictly afterward.
- **Shared domain logic:** Both FastAPI (`minerisk/api.py`), Streamlit (`views/shiftlab.py`), and the Markdown memo exporter (`minerisk/memo.py`) call the exact same Python domain functions. Switching shifts in the UI automatically resets revealed state.
- **Local-only security boundary:** No authentication is included; bind services to `127.0.0.1` only and do not expose directly to the public internet.

## Limitations, Verification Status & Attribution

- **Small sample & descriptive holdout:** Only 26 holdout positives exist; neither ranking justifies operational use, and holdout results are descriptive because the window has already been examined.
- **Retrospective vs. live alerting:** Full-period top-50 ranking uses the entire split's score distribution and cannot be deployed prospectively as a streaming alert policy.
- **Verification status:** Native Python 3.12 execution, `ruff check`, `pytest` (`48` tests), and GitHub Actions CI (`ubuntu-latest`) are verified. `Dockerfile` and `docker-compose.yml` are included for convenience but have not been built or run locally where Docker Desktop is not installed.
- **Authorship & licensing:** AI-assisted engineering build scoped, reviewed, and maintained by `ateoim`. Code is licensed under MIT ([LICENSE](LICENSE)).
- **Data attribution:** Sikora, M. & Wrobel, L. (2010). *seismic-bumps*. UCI Machine Learning Repository. https://doi.org/10.24432/C5W902 — CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Derived outputs in `outputs/` and `reports/SHIFTLAB_MEMO.md` are computed from this dataset.
