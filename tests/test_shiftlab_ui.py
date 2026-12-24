"""Streamlit AppTest suite for ShiftLab analyst walkthrough (views/shiftlab.py)."""
from __future__ import annotations

from streamlit.testing.v1 import AppTest

from minerisk.data import ROOT


def _run_shiftlab() -> AppTest:
    return AppTest.from_file(str(ROOT / "views" / "shiftlab.py"), default_timeout=60).run()


def _by_key(widgets, key: str):
    return next(w for w in widgets if w.key == key)


def test_initial_render_hides_outcome_and_reveal_resets_on_shift_switch():
    app = _run_shiftlab()
    assert not app.exception

    # Before clicking Reveal, outcome must be hidden.
    assert any("outcome_hidden=True" in item.value for item in app.info)
    assert not any("HIT" in item.value or "MISS" in item.value or "FALSE ALARM" in item.value for item in app.success)

    # Reveal outcome for default shift (2208 -> holdout pulse-only hit with no causal alert -> MISS).
    _by_key(app.button, "shiftlab_reveal_btn").click().run()
    assert not app.exception
    assert any("Shift `2208`" in item.value for item in list(app.error) + list(app.success) + list(app.warning) + list(app.info))

    # Switch to a different shift -> reveal state must reset immediately!
    _by_key(app.number_input, "shiftlab_shift_no").set_value(1808).run()
    assert not app.exception
    assert any("outcome_hidden=True" in item.value for item in app.info)
    assert any(w.key == "shiftlab_reveal_btn" for w in app.button)


def test_warmup_shift_shows_unavailable_risk_not_zero():
    app = _run_shiftlab()
    _by_key(app.number_input, "shiftlab_shift_no").set_value(0).run()
    assert not app.exception
    risk_metric = next(m for m in app.metric if m.label == "Forecast risk")
    assert risk_metric.value == "Unavailable (warm-up)"


def test_curated_false_alarm_and_missed_event_render_cleanly():
    app = _run_shiftlab()
    preset = _by_key(app.selectbox, "shiftlab_preset")
    fa_option = next(opt for opt in preset.options if "false alarm" in opt.lower())
    preset.select(fa_option).run()
    assert not app.exception
    _by_key(app.button, "shiftlab_reveal_btn").click().run()
    assert not app.exception
    assert any("FALSE ALARM" in w.value for w in app.warning)

    miss_option = next(opt for opt in preset.options if "missed event" in opt.lower())
    preset.select(miss_option).run()
    assert not app.exception
    # Switching preset resets reveal!
    assert any("outcome_hidden=True" in item.value for item in app.info)
    _by_key(app.button, "shiftlab_reveal_btn").click().run()
    assert not app.exception
    assert any("MISS" in w.value for w in app.error)


def test_batch_comparison_splits_zero_budget_and_invalid_budget_recovery():
    app = _run_shiftlab()

    # Default holdout top-50 metrics match verified counts (1 vs 4, 11 shared).
    m_metric = next(m for m in app.metric if m.label == "Random forest hits / reviewed")
    p_metric = next(m for m in app.metric if m.label == "Geophone pulses hits / reviewed")
    assert m_metric.value == "1 / 50"
    assert p_metric.value == "4 / 50"

    # Switch to development split (9 vs 7, 20 shared).
    _by_key(app.radio, "shiftlab_split").set_value("development").run()
    assert not app.exception
    m_metric = next(m for m in app.metric if m.label == "Random forest hits / reviewed")
    p_metric = next(m for m in app.metric if m.label == "Geophone pulses hits / reviewed")
    assert m_metric.value == "9 / 50"
    assert p_metric.value == "7 / 50"

    # Zero budget -> empty state, no crash.
    _by_key(app.number_input, "shiftlab_budget").set_value(0).run()
    assert not app.exception
    assert any("No disagreements" in m.value for m in app.markdown)

    # Oversized budget -> clear error with eligible count (1266 for development).
    _by_key(app.number_input, "shiftlab_budget").set_value(2000).run()
    assert not app.exception
    assert any("1266" in err.value for err in app.error)

    # Negative budget -> clear error.
    _by_key(app.number_input, "shiftlab_budget").set_value(-5).run()
    assert not app.exception
    assert any("non-negative" in err.value for err in app.error)

    # Recover to 50.
    _by_key(app.number_input, "shiftlab_budget").set_value(50).run()
    assert not app.exception
    assert not app.error
