"""CFR / CFR+ / Linear CFR convergence, exploitability and Kuhn equilibrium structure."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from src.cfr import VARIANTS, CFRConfig, CFRSolver, best_response, checkpoint_schedule, expected_value, exploitability
from src.games import make_game
from src.kuhn import KUHN_GAME_VALUE, kuhn_equilibrium_summary
from src.reference import ReferenceCFR
from src.tree import get_tree


@pytest.fixture(scope="module")
def kuhn_cfr_plus() -> CFRSolver:
    solver = CFRSolver(get_tree("kuhn"), CFRConfig("cfr+"))
    solver.solve(3000)
    return solver


def test_infoset_counts() -> None:
    assert get_tree("kuhn").num_infosets == 12
    assert get_tree("leduc").num_infosets == 288


def test_uniform_kuhn_exploitability_matches_known_value() -> None:
    # Uniform random play in Kuhn: BR_0 = 1/2, BR_1 = 5/12 -> NashConv 11/12, exploitability 11/24
    tree = get_tree("kuhn")
    report = exploitability(tree, tree.uniform_strategy())
    assert report.br_value_p0 == pytest.approx(0.5)
    assert report.br_value_p1 == pytest.approx(5 / 12)
    assert report.exploitability == pytest.approx(11 / 24)
    assert report.mbb_per_hand == pytest.approx(1000 * 11 / 24)


def test_best_response_dp_matches_brute_force_over_pure_strategies() -> None:
    """The information-set DP must equal the max over all 2^6 pure strategies of the responder."""
    tree = get_tree("kuhn")
    rng = np.random.default_rng(0)
    strategy = rng.dirichlet(np.ones(2), size=tree.num_infosets)
    for responder in (0, 1):
        rows = [i for i in range(tree.num_infosets) if tree.layout.players[i] == responder]
        best = -np.inf
        for pure in itertools.product((0, 1), repeat=len(rows)):
            profile = strategy.copy()
            profile[rows] = np.eye(2)[list(pure)]
            value = expected_value(tree, profile)
            best = max(best, value if responder == 0 else -value)
        assert best_response(tree, strategy, responder).value == pytest.approx(best, abs=1e-12)


def _clairvoyant_value(game_name: str, strategy: np.ndarray, responder: int) -> float:
    """Value of a 'cheating' responder that maximises per history (sees the opponent's card)."""
    tree = get_tree(game_name)
    game = tree.game
    col = {a: i for i, a in enumerate(game.alphabet)}
    total = 0.0
    for deal in tree.deals:

        def rec(history: str) -> float:
            if game.is_terminal(history):
                u = game.utility(history, deal.ranks)
                return u if responder == 0 else -u
            actions = game.legal_actions(history)
            values = [rec(game.next_history(history, a)) for a in actions]
            player = game.current_player(history)
            if player == responder:
                return max(values)
            row = strategy[tree.layout.index[game.infoset_key(history, deal.ranks, player)]]
            return sum(row[col[a]] * v for a, v in zip(actions, values))

        total += deal.prob * rec("")
    return total


@pytest.mark.parametrize("game", ["kuhn", "leduc"])
def test_best_response_respects_information_constraints(game: str) -> None:
    """The information-set BR must be weaker than a per-history (card-peeking) maximiser."""
    tree = get_tree(game)
    strategy = tree.uniform_strategy()
    gaps = []
    for responder in (0, 1):
        br = best_response(tree, strategy, responder)
        own_keys = {k for k in tree.layout.keys if tree.layout.players[tree.layout.index[k]] == responder}
        assert set(br.actions) == own_keys  # one pure action per responder infoset
        clairvoyant = _clairvoyant_value(game, strategy, responder)
        assert br.value <= clairvoyant + 1e-12
        gaps.append(clairvoyant - br.value)
    # (in Kuhn, player 0's best reply to uniform happens not to need the card: gap 0 there)
    assert max(gaps) > 1e-3


@pytest.mark.parametrize("variant", VARIANTS)
def test_exploitability_decreases_and_kuhn_reaches_1e_2(variant: str) -> None:
    solver = CFRSolver(get_tree("kuhn"), CFRConfig(variant))
    points = solver.solve(1500, checkpoints=[10, 100, 1500])
    values = [p.exploitability for p in points]
    assert values[0] > values[1] > values[2]
    assert values[-1] < 1e-2
    assert all(p.exploitability >= -1e-12 for p in points)


def test_kuhn_game_value(kuhn_cfr_plus: CFRSolver) -> None:
    value = expected_value(kuhn_cfr_plus.tree, kuhn_cfr_plus.average_strategy())
    assert value == pytest.approx(KUHN_GAME_VALUE, abs=1e-3)


def test_kuhn_nash_bluff_ratio(kuhn_cfr_plus: CFRSolver) -> None:
    s = kuhn_equilibrium_summary(kuhn_cfr_plus.average_policy().strategy)
    alpha = s["alpha"]
    assert -1e-6 <= alpha <= 1 / 3 + 0.01
    assert s["bet_K"] == pytest.approx(3 * alpha, abs=0.02)  # value bets = 3 x bluffs
    assert s["bet_Q"] < 0.01  # the middle card checks
    assert s["p0_call_Q_after_pb"] == pytest.approx(alpha + 1 / 3, abs=0.03)
    assert s["p0_call_J_after_pb"] < 0.01 and s["p0_call_K_after_pb"] > 0.99
    # player 1's equilibrium is unique
    assert s["p1_bluff_J_after_p"] == pytest.approx(1 / 3, abs=0.02)
    assert s["p1_call_Q_vs_b"] == pytest.approx(1 / 3, abs=0.02)
    assert s["p1_bet_K_after_p"] > 0.99 and s["p1_call_K_vs_b"] > 0.99


@pytest.mark.parametrize("game, iterations", [("kuhn", 300), ("leduc", 150)])
def test_cfr_plus_and_linear_beat_vanilla_at_equal_iterations(game: str, iterations: int) -> None:
    tree = get_tree(game)
    final = {}
    for variant in VARIANTS:
        solver = CFRSolver(tree, CFRConfig(variant))
        solver.solve(iterations)
        final[variant] = exploitability(tree, solver.average_strategy()).exploitability
    assert final["cfr+"] < final["vanilla"]
    assert final["linear"] < final["vanilla"]


@pytest.mark.parametrize("variant", VARIANTS)
def test_strategies_are_valid_distributions(variant: str) -> None:
    tree = get_tree("leduc")
    solver = CFRSolver(tree, CFRConfig(variant))
    solver.solve(30)
    mask = tree.layout.legal_mask
    for table in (solver.average_strategy(), solver.current_strategy()):
        assert np.all(table >= 0.0)
        assert np.all(table[~mask] == 0.0)
        np.testing.assert_allclose(table.sum(axis=1), 1.0, atol=1e-12)
    policy = solver.average_policy()
    assert len(policy) == 288
    for probs in policy.strategy.values():
        assert sum(probs.values()) == pytest.approx(1.0)
    # CFR+ keeps cumulative regrets non-negative
    if variant == "cfr+":
        assert np.all(solver.table.regret_sum >= 0.0)


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("game, iterations", [("kuhn", 25), ("leduc", 4)])
def test_vectorised_solver_matches_textbook_reference(variant: str, game: str, iterations: int) -> None:
    config = CFRConfig(variant, averaging_delay=0)
    reference = ReferenceCFR(make_game(game), config)
    reference.train(iterations)
    solver = CFRSolver(get_tree(game), config)
    solver.solve(iterations)
    ref = reference.average_strategy()
    vec = solver.average_policy().strategy
    assert set(ref) == set(vec)
    for key, probs in vec.items():
        for action, p in probs.items():
            assert ref[key][action] == pytest.approx(p, abs=1e-10)
    for key in ("K", "Jp") if game == "kuhn" else ("K:", "QJ:rc/r"):
        np.testing.assert_allclose(solver.infoset(key).regret_sum, reference.infosets[key].regret_sum, atol=1e-10)


def test_cfr_plus_averaging_delay() -> None:
    tree = get_tree("kuhn")
    solver = CFRSolver(tree, CFRConfig("cfr+", averaging_delay=5))
    solver.solve(5)
    np.testing.assert_allclose(solver.table.strategy_sum, 0.0)  # weights max(t - 5, 0) = 0
    solver.solve(1)
    assert solver.table.strategy_sum.sum() > 0


def test_checkpoint_schedule() -> None:
    sched = checkpoint_schedule(1000, 100)
    assert sched[-1] == 1000 and 100 in sched and 500 in sched and 1 in sched
    assert sched == sorted(set(sched))
    assert checkpoint_schedule(7, 100) == [1, 2, 4, 7]  # log-spaced early points + final


def test_config_validation() -> None:
    with pytest.raises(ValueError):
        CFRConfig("mccfr")  # type: ignore[arg-type]
    assert CFRConfig("vanilla").use_alternating is False
    assert CFRConfig("cfr+").use_alternating is True
    assert CFRConfig("vanilla", alternating=True).use_alternating is True
