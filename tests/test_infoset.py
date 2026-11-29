"""Regret Matching, Regret Matching+ and the InformationSet / InfosetTable API."""

from __future__ import annotations

import numpy as np
import pytest

from src.infoset import InformationSet, InfosetTable, LayoutBuilder, normalize_strategy_sum, regret_matching


def test_regret_matching_hand_computed() -> None:
    # positive parts [10, 0, 5] -> [10/15, 0, 5/15]
    np.testing.assert_allclose(regret_matching(np.array([10.0, -5.0, 5.0])), [2 / 3, 0.0, 1 / 3])


def test_regret_matching_uniform_when_no_positive_regret() -> None:
    np.testing.assert_allclose(regret_matching(np.array([-1.0, -2.0, 0.0])), [1 / 3, 1 / 3, 1 / 3])


def test_regret_matching_respects_legal_mask_and_batches() -> None:
    regrets = np.array([[3.0, 1.0, 100.0], [-1.0, -1.0, 7.0]])
    mask = np.array([[True, True, False], [True, True, False]])
    out = regret_matching(regrets, mask)
    np.testing.assert_allclose(out, [[0.75, 0.25, 0.0], [0.5, 0.5, 0.0]])
    np.testing.assert_allclose(out.sum(axis=1), 1.0)


def test_average_strategy_normalisation() -> None:
    np.testing.assert_allclose(normalize_strategy_sum(np.array([1.0, 3.0])), [0.25, 0.75])
    np.testing.assert_allclose(normalize_strategy_sum(np.zeros(4)), np.full(4, 0.25))


def test_information_set_regret_matching_plus_clips_cumulative_regret() -> None:
    info = InformationSet("Kb", ("p", "b"))
    info.update_regrets(np.array([-2.0, 1.0]), plus=True)
    np.testing.assert_allclose(info.regret_sum, [0.0, 1.0])  # -2 clipped to 0
    info.update_regrets(np.array([3.0, -4.0]), plus=True)
    np.testing.assert_allclose(info.regret_sum, [3.0, 0.0])  # 1 - 4 clipped to 0
    np.testing.assert_allclose(info.current_strategy(), [1.0, 0.0])
    # without RM+ the negative regret is kept and "remembered"
    plain = InformationSet("Kb", ("p", "b"))
    plain.update_regrets(np.array([-2.0, 1.0]))
    plain.update_regrets(np.array([3.0, -4.0]))
    np.testing.assert_allclose(plain.regret_sum, [1.0, -3.0])


def test_information_set_weighted_strategy_accumulation() -> None:
    info = InformationSet("J", ("p", "b"))
    info.accumulate_strategy(reach=0.5, weight=1.0, strategy=np.array([1.0, 0.0]))  # t = 1
    info.accumulate_strategy(reach=1.0, weight=2.0, strategy=np.array([0.0, 1.0]))  # t = 2 (linear)
    np.testing.assert_allclose(info.strategy_sum, [0.5, 2.0])
    np.testing.assert_allclose(info.average_strategy(), [0.2, 0.8])
    assert info.to_dict() == pytest.approx({"p": 0.2, "b": 0.8})


def test_infoset_table_views_write_through() -> None:
    builder = LayoutBuilder(("f", "c", "r"))
    builder.add("K:", ("c", "r"), 0)
    builder.add("K:r", ("f", "c", "r"), 1)
    assert builder.add("K:", ("c", "r"), 0) == 0  # idempotent
    with pytest.raises(ValueError):
        builder.add("K:", ("f", "c"), 0)
    table = InfosetTable(builder.build())
    view = table["K:"]
    view.update_regrets(np.array([1.0, 3.0]))
    np.testing.assert_allclose(table.regret_sum[0], [0.0, 1.0, 3.0])  # column of 'f' untouched
    strategies = table.current_strategy()
    np.testing.assert_allclose(strategies[0], [0.0, 0.25, 0.75])
    np.testing.assert_allclose(strategies[1], [1 / 3, 1 / 3, 1 / 3])
