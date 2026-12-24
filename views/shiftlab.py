"""ShiftLab analyst walkthrough: causal replay, reveal reset, batch comparison, and memo export."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from minerisk.memo import render_decision_memo
from minerisk.replay import (
    DEFAULT_OUT_DIR,
    REQUIRED_FILES,
    SnapshotError,
    SnapshotStore,
    load_snapshot,
)
from minerisk.review import ReviewBudgetError, compare_methods

BLUE, ORANGE, AQUA, RED = "#257de0", "#f47230", "#00b894", "#ec4647"
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"


def _snapshot_fingerprint() -> tuple[tuple[str, int, int], ...]:
    items: list[tuple[str, int, int]] = []
    for name in REQUIRED_FILES:
        path = DEFAULT_OUT_DIR / name
        if not path.is_file():
            raise SnapshotError(f"Missing required snapshot artefact in {DEFAULT_OUT_DIR}: {name}.")
        stat = path.stat()
        items.append((name, stat.st_mtime_ns, stat.st_size))
    return tuple(items)


@st.cache_resource
def get_store(fingerprint: tuple[tuple[str, int, int], ...]) -> SnapshotStore:
    return load_snapshot(DEFAULT_OUT_DIR)


def _style(figure: go.Figure, height: int, x: str = "", y: str = "", legend: bool = False) -> go.Figure:
    figure.update_layout(
        height=height,
        margin={"l": 10, "r": 20, "t": 30 if legend else 10, "b": 10},
        plot_bgcolor="white",
        paper_bgcolor="white",
        font={"color": MUTED, "size": 13},
        showlegend=legend,
        legend={"orientation": "h", "y": 1.02, "yanchor": "bottom", "x": 0},
        hoverlabel={"bgcolor": "white", "font_color": INK},
    )
    figure.update_xaxes(title={"text": x, "standoff": 10}, automargin=True, gridcolor=GRID, zeroline=False)
    figure.update_yaxes(title={"text": y, "standoff": 10}, automargin=True, gridcolor=GRID, zeroline=False)
    return figure


def _fmt_pct(value: float | None) -> str:
    return "N/A" if value is None else f"{100 * value:.1f}%"


def _curated_examples(store: SnapshotStore) -> dict[str, int]:
    """Build real curated shift shortcuts directly from the loaded snapshot."""
    hold_rows = [r for r in store.records if r.in_holdout == 1]
    false_alarm = next((r.shift_no for r in hold_rows if r.alert == 1 and r.hazard_next_shift == 0), 1808)
    missed_event = next((r.shift_no for r in hold_rows if r.alert == 0 and r.hazard_next_shift == 1), 1808)
    caught_hit = next((r.shift_no for r in hold_rows if r.alert == 1 and r.hazard_next_shift == 1), 1808)
    pulse_hit = 2208 if 2208 in store.shift_ids else missed_event
    return {
        f"Pulse-only hit (Shift {pulse_hit})": pulse_hit,
        f"Holdout false alarm (Shift {false_alarm})": false_alarm,
        f"Holdout missed event (Shift {missed_event})": missed_event,
        f"Holdout caught hit (Shift {caught_hit})": caught_hit,
        "Warm-up unscored shift (Shift 0)": 0,
        "Custom shift ID": -1,
    }


try:
    store = get_store(_snapshot_fingerprint())
except SnapshotError as exc:
    st.error(f"Snapshot validation failed: {exc}")
    st.stop()

health = store.health()

st.title("ShiftLab: Forecast Replay & Equal-Budget Review")
st.caption(
    f"Snapshot `{health.snapshot_id}` · {health.row_count:,} historical shifts "
    f"({health.warmup_shifts} warm-up, {health.development_scored_shifts} development scored, "
    f"{health.holdout_shifts} holdout). **Research prototype only — not for mine operations or safety decisions.**"
)

replay_tab, compare_tab, memo_tab = st.tabs(
    ["1. Replay & Reveal", "2. Retrospective Batch Comparison", "3. Decision Memo Export"]
)

with replay_tab:
    st.subheader("Historical shift replay (outcome hidden by default)")
    st.caption(
        "Inspect only what was available up to the selected shift. "
        "Switching shifts automatically hides the previous outcome."
    )

    presets = _curated_examples(store)
    preset_col, shift_col, window_col = st.columns([2, 1, 1])
    preset_label = preset_col.selectbox("Quick example", list(presets), key="shiftlab_preset")
    preset_id = presets[preset_label]

    if "shiftlab_shift_no" not in st.session_state:
        st.session_state["shiftlab_shift_no"] = preset_id if preset_id >= 0 else 2208
    if "shiftlab_last_preset" not in st.session_state:
        st.session_state["shiftlab_last_preset"] = preset_label

    if preset_label != st.session_state["shiftlab_last_preset"]:
        st.session_state["shiftlab_last_preset"] = preset_label
        if preset_id >= 0:
            st.session_state["shiftlab_shift_no"] = preset_id

    selected_shift = int(
        shift_col.number_input(
            "Shift ID (0–2583)",
            min_value=0,
            max_value=health.row_count - 1,
            step=1,
            key="shiftlab_shift_no",
        )
    )
    history_window = int(
        window_col.slider("Prior shifts shown", min_value=5, max_value=63, value=21, key="shiftlab_window")
    )

    # Reset reveal state immediately whenever the selected shift changes.
    if st.session_state.get("shiftlab_revealed_shift") != selected_shift:
        st.session_state["shiftlab_revealed"] = False
        st.session_state["shiftlab_revealed_shift"] = selected_shift

    obs = store.get_observation(selected_shift, history_window=history_window)

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Split", obs.split.capitalize())
    m2.metric("Forecast risk", f"{100 * obs.risk:.2f}%" if obs.risk_available and obs.risk is not None else "Unavailable (warm-up)")
    m3.metric("Saved causal alert", "Raised" if obs.alert == 1 else "None")
    m4.metric("Geophone pulses", f"{obs.geophone_pulses:,}")
    m5.metric("Bumps this shift", f"{obs.bumps} ({obs.bump_energy_j:,} J)")

    left, right = st.columns(2)
    with left:
        st.markdown("**Prior observations (up to current shift only)**")
        hist_df = pd.DataFrame([pt.model_dump() for pt in obs.prior_history])
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=hist_df["shift_no"],
                y=hist_df["geophone_pulses"],
                name="Geophone pulses",
                mode="lines+markers",
                line={"color": BLUE, "width": 2},
            )
        )
        fig.add_vline(x=obs.shift_no, line={"color": ORANGE, "width": 1.5, "dash": "dash"})
        st.plotly_chart(
            _style(fig, 280, x="Shift ID (<= selected)", y="Geophone pulses", legend=True),
            key="shiftlab_prior_plot",
            config={"displayModeBar": False},
            theme=None,
        )
        with st.expander("Raw prior observations"):
            st.dataframe(hist_df, hide_index=True, width="stretch")

    with right:
        st.markdown("**Model feature contributions**")
        if obs.explanation_available and obs.explanation is not None:
            st.caption(obs.explanation.top_driver_summary)
            contribs = list(reversed(obs.explanation.contributions))
            vals = [100 * c.contribution for c in contribs]
            names = [c.feature_group for c in contribs]
            efig = go.Figure(
                go.Bar(
                    x=vals,
                    y=names,
                    orientation="h",
                    marker={"color": [RED if v > 0 else BLUE for v in vals]},
                    text=[f"{v:+.2f}" for v in vals],
                    textposition="outside",
                    cliponaxis=False,
                )
            )
            reach = max(2.0, max(abs(v) for v in vals)) * 2.6
            efig.update_xaxes(range=[-reach, reach])
            efig = _style(efig, 280, x="Percentage points")
            efig.update_layout(margin={"l": 10, "r": 36, "t": 10, "b": 10})
            st.plotly_chart(
                efig,
                key="shiftlab_explain_plot",
                config={"displayModeBar": False},
                theme=None,
            )
        else:
            st.info(obs.explanation_note)

    st.divider()
    btn_col, state_col = st.columns([1, 3])
    if not st.session_state["shiftlab_revealed"]:
        if btn_col.button("Reveal next-shift outcome", type="primary", key="shiftlab_reveal_btn"):
            st.session_state["shiftlab_revealed"] = True
            st.rerun()
        state_col.info(
            "Outcome hidden (`outcome_hidden=True`). Review the prior readings above before clicking Reveal."
        )
    else:
        if btn_col.button("Hide outcome", key="shiftlab_hide_btn"):
            st.session_state["shiftlab_revealed"] = False
            st.rerun()
        outcome = store.get_outcome(selected_shift)
        badge_map = {
            "hit": ("success", "HIT"),
            "miss": ("error", "MISS"),
            "false_alarm": ("warning", "FALSE ALARM"),
            "correct_negative": ("info", "CORRECT NEGATIVE"),
        }
        level, label = badge_map[outcome.classification]
        getattr(state_col, level)(f"**{label}** (Shift `{outcome.shift_no}`): {outcome.plain_english_summary}")


with compare_tab:
    st.subheader("Retrospective equal-budget comparison (Model vs Single Sensor)")
    st.warning(
        "Retrospective batch queue: ranks the entire selected split by descending score "
        "(ties broken by ascending shift ID) and joins labels only afterward. "
        "This cannot be used prospectively as a live alert policy."
    )

    c1, c2 = st.columns([1, 1])
    chosen_split = c1.radio(
        "Evaluation split",
        ["holdout", "development"],
        horizontal=True,
        key="shiftlab_split",
    )
    chosen_budget = int(
        c2.number_input(
            "Review budget (shifts)",
            value=50,
            step=1,
            key="shiftlab_budget",
            help="Enter 0 to test empty selection, or a negative / oversized number to test error handling.",
        )
    )

    comparison = None
    if chosen_budget < 0:
        st.error(
            f"Invalid review budget ({chosen_budget}): budget must be a non-negative integer. "
            "Set budget to 0 or a positive integer up to the eligible shift count to recover."
        )
    else:
        try:
            comparison = compare_methods(store, chosen_split, chosen_budget)
        except ReviewBudgetError as exc:
            st.error(
                f"Invalid review budget ({chosen_budget}): {exc} "
                f"Eligible shifts in `{chosen_split}`: {exc.eligible_count}. "
                f"Choose a budget between 0 and {exc.eligible_count}."
            )

    if comparison is not None:
        st.caption(
            f"Split `{comparison.split}` · Eligible: **{comparison.eligible_count}** shifts · "
            f"Excluded warm-up: **{comparison.excluded_count}** · "
            f"Positives in pool: **{comparison.positives_in_pool}** · "
            f"Shared IDs: **{comparison.shared_count}**"
        )

        col_m, col_p, col_o = st.columns(3)
        col_m.metric(
            "Random forest hits / reviewed",
            f"{comparison.model.hits} / {comparison.model.reviewed_count}",
            delta=f"Precision {_fmt_pct(comparison.model.precision)} | Recall {_fmt_pct(comparison.model.recall)}",
            delta_color="off",
        )
        col_p.metric(
            "Geophone pulses hits / reviewed",
            f"{comparison.pulses.hits} / {comparison.pulses.reviewed_count}",
            delta=f"Precision {_fmt_pct(comparison.pulses.precision)} | Recall {_fmt_pct(comparison.pulses.recall)}",
            delta_color="off",
        )
        col_o.metric(
            "Shared shift IDs",
            str(comparison.shared_count),
            delta=f"{len(comparison.model_only_shift_ids)} model-only, {len(comparison.pulses_only_shift_ids)} pulses-only",
            delta_color="off",
        )

        # Bar comparison chart
        bar_fig = go.Figure(
            [
                go.Bar(
                    name="Hits",
                    x=["Random forest", "Geophone pulses"],
                    y=[comparison.model.hits, comparison.pulses.hits],
                    marker={"color": AQUA},
                ),
                go.Bar(
                    name="False alarms",
                    x=["Random forest", "Geophone pulses"],
                    y=[comparison.model.false_alarms, comparison.pulses.false_alarms],
                    marker={"color": ORANGE},
                ),
            ]
        )
        bar_fig.update_layout(barmode="group")
        st.plotly_chart(
            _style(bar_fig, 280, y="Reviewed shifts", legend=True),
            key="shiftlab_compare_bar",
            config={"displayModeBar": False},
            theme=None,
        )

        causal = comparison.causal_alert_reference
        st.info(
            f"**Separate reference — Saved causal alert policy (`{causal.split}`):** "
            f"{causal.alerts} alerts raised -> {causal.hits} hits, {causal.false_alarms} false alarms, "
            f"{causal.misses} misses (precision {_fmt_pct(causal.precision)}, recall {_fmt_pct(causal.recall)}). "
            "Thresholds used earlier forecasts only."
        )

        st.subheader("Inspectable disagreements")
        if not comparison.disagreements:
            st.write("No disagreements at this review budget.")
        else:
            filt = st.radio(
                "Filter disagreements",
                ["All", "Pulses-only", "Model-only"],
                horizontal=True,
                key="shiftlab_disagreement_filter",
            )
            filtered = [
                d
                for d in comparison.disagreements
                if filt == "All"
                or (filt == "Pulses-only" and d.selected_by == "pulses")
                or (filt == "Model-only" and d.selected_by == "model")
            ]
            dis_df = pd.DataFrame([d.model_dump() for d in filtered])
            st.dataframe(dis_df, hide_index=True, width="stretch")

            if filtered:
                pick_dis = st.selectbox(
                    "Inspect disagreement prior observations",
                    [d.shift_no for d in filtered],
                    key="shiftlab_dis_pick",
                )
                dis_obs = store.get_observation(int(pick_dis), history_window=21)
                dis_hist = pd.DataFrame([pt.model_dump() for pt in dis_obs.prior_history])
                dfig = go.Figure(
                    go.Scatter(
                        x=dis_hist["shift_no"],
                        y=dis_hist["geophone_pulses"],
                        mode="lines+markers",
                        line={"color": BLUE, "width": 2},
                        name="Geophone pulses",
                    )
                )
                dfig.add_vline(x=dis_obs.shift_no, line={"color": RED, "width": 1.5, "dash": "dash"})
                st.plotly_chart(
                    _style(dfig, 240, x="Shift ID (<= selected)", y="Geophone pulses"),
                    key="shiftlab_dis_plot",
                    config={"displayModeBar": False},
                    theme=None,
                )
                with st.expander("Raw prior observations for disagreement"):
                    st.dataframe(dis_hist, hide_index=True, width="stretch")

with memo_tab:
    st.subheader("Deterministic decision memo")
    if comparison is None:
        st.warning("Fix the review budget in Tab 2 to generate the matching decision memo.")
    else:
        memo_md = render_decision_memo(store, split=chosen_split, budget=chosen_budget)
        st.download_button(
            "Download decision memo (.md)",
            data=memo_md,
            file_name=f"shiftlab_memo_{chosen_split}_top{chosen_budget}.md",
            mime="text/markdown",
            key="shiftlab_memo_download",
        )
        st.markdown(memo_md)
