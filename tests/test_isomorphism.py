"""Suit isomorphism: 24 canonical Leduc deals with exact weights == 120 raw permutations."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import pytest

from src.cfr import CFRConfig, CFRSolver, evaluate_policy, exploitability
from src.leduc import LeducHoldem, canonical_deals
from src.tree import get_tree

J, Q, K = 0, 1, 2


def test_canonical_weights_sum_to_one_and_count() -> None:
    deals = canonical_deals()
    assert len(deals) == 24
    assert sum(d.prob for d in deals) == pytest.approx(1.0, abs=1e-15)
    weights = {d.ranks: d.prob for d in deals}
    assert weights[(J, Q, K)] == pytest.approx(8 / 120)  # 2 * 2 * 2 suit choices
    assert weights[(J, J, Q)] == pytest.approx(4 / 120)  # 2 * 1 * 2
    assert (K, K, K) not in weights  # only two kings exist


def test_folded_weights_equal_aggregated_permutations() -> None:
    raw = LeducHoldem(fold_suits=False).chance_outcomes()
    assert len(raw) == 120
    aggregated: dict[tuple[int, ...], float] = defaultdict(float)
    for deal in raw:
        aggregated[deal.ranks] += deal.prob
    folded = {d.ranks: d.prob for d in canonical_deals()}
    assert set(aggregated) == set(folded)
    for ranks, prob in folded.items():
        assert aggregated[ranks] == pytest.approx(prob, abs=1e-15)
    # marginal of each private card is uniform over ranks
    for seat in range(3):
        marginal = np.zeros(3)
        for ranks, prob in folded.items():
            marginal[ranks[seat]] += prob
        np.testing.assert_allclose(marginal, 1 / 3)


def test_same_policy_same_value_and_exploitability_on_both_trees() -> None:
    folded, unfolded = get_tree("leduc", True), get_tree("leduc", False)
    assert folded.layout.keys != () and set(folded.layout.keys) == set(unfolded.layout.keys)
    solver = CFRSolver(folded, CFRConfig("cfr+"))
    solver.solve(60)
    policy = solver.average_policy()
    a, b = evaluate_policy(folded, policy), evaluate_policy(unfolded, policy)
    assert a.game_value == pytest.approx(b.game_value, abs=1e-12)
    assert a.exploitability == pytest.approx(b.exploitability, abs=1e-12)
    assert a.br_value_p0 == pytest.approx(b.br_value_p0, abs=1e-12)
    # uniform strategy too
    ua, ub = exploitability(folded, folded.uniform_strategy()), exploitability(unfolded, unfolded.uniform_strategy())
    assert ua.exploitability == pytest.approx(ub.exploitability, abs=1e-12)


@pytest.mark.parametrize("variant", ["vanilla", "cfr+", "linear"])
def test_training_on_folded_and_unfolded_trees_is_equivalent(variant: str) -> None:
    """Infoset-level regrets are identical sums, so the iterates coincide (up to round-off)."""
    config = CFRConfig(variant, averaging_delay=0)
    a = CFRSolver(get_tree("leduc", True), config)
    b = CFRSolver(get_tree("leduc", False), config)
    a.solve(30)
    b.solve(30)
    pa, pb = a.average_policy().strategy, b.average_policy().strategy
    diff = max(abs(pa[k][x] - pb[k][x]) for k in pa for x in pa[k])
    assert diff < 1e-9
