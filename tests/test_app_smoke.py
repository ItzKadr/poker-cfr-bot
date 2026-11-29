"""Streamlit smoke tests (cold start without artifacts, and an interactive hand)."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")


@pytest.fixture()
def cold_start(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Point the app at an empty artifacts folder: everything must be computed in memory."""
    monkeypatch.setenv("POKER_CFR_ARTIFACTS", str(tmp_path / "no-artifacts"))


def test_app_runs() -> None:
    at = AppTest.from_file(APP, default_timeout=180).run()
    assert not at.exception


def test_app_cold_start_and_play_a_hand(cold_start: None) -> None:
    at = AppTest.from_file(APP, default_timeout=180).run()
    assert not at.exception
    at.toggle(key="xray").set_value(True).run()
    assert not at.exception
    at.button(key="deal_btn").click().run()
    assert not at.exception
    for _ in range(6):  # play the first legal action until the hand ends
        actions = [b for b in at.button if b.key and b.key.startswith("act_")]
        if not actions:
            break
        actions[0].click().run()
        assert not at.exception
    assert any("Hand over" in s.value for s in at.success) or any("Hand over" in e.value for e in at.error) or any(
        "Hand over" in i.value for i in at.info
    )


def test_app_leduc_cold_start(cold_start: None) -> None:
    at = AppTest.from_file(APP, default_timeout=180).run()
    at.selectbox(key="game").set_value("leduc").run()
    assert not at.exception
    at.button(key="deal_btn").click().run()
    assert not at.exception
    at.toggle(key="xray").set_value(True).run()
    assert not at.exception
