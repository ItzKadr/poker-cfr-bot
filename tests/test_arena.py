"""Bot play, Bayesian beliefs and policy serialisation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.arena import advance_bot, apply_action, belief_over_hand, card_label, is_bot_turn, new_hand, payoff_for
from src.cfr import CFRConfig, CFRSolver
from src.games import make_game
from src.policy import Policy
from src.tree import get_tree

J, Q, K = 0, 1, 2


@pytest.fixture(scope="module")
def kuhn_policy() -> Policy:
    solver = CFRSolver(get_tree("kuhn"), CFRConfig("cfr+"))
    solver.solve(2000)
    return solver.average_policy()


@pytest.fixture(scope="module")
def leduc_policy() -> Policy:
    solver = CFRSolver(get_tree("leduc"), CFRConfig("cfr+"))
    solver.solve(100)
    return solver.average_policy()


def test_kuhn_belief_after_bet_is_one_quarter_jack(kuhn_policy: Policy) -> None:
    # Player 1 holds Q and sees a bet. Under equilibrium P(bet|J) = alpha, P(bet|K) = 3 alpha,
    # so P(J | bet) = alpha / (alpha + 3 alpha) = 1/4 whatever alpha is.
    belief = belief_over_hand(make_game("kuhn"), kuhn_policy, "b", observer=1, observer_rank=Q)
    assert belief.consistent
    assert belief.prior == pytest.approx({"J": 0.5, "Q": 0.0, "K": 0.5})
    assert belief.probs["J"] == pytest.approx(0.25, abs=0.02)
    assert belief.probs["K"] == pytest.approx(0.75, abs=0.02)
    assert belief.probs["Q"] == 0.0


def test_belief_falls_back_to_prior_on_zero_probability_evidence() -> None:
    # A policy that never bets: observing a bet is impossible under the model.
    game = make_game("kuhn")
    never_bet = Policy("kuhn", {k: {"p": 1.0, "b": 0.0} for k in get_tree("kuhn").layout.keys})
    belief = belief_over_hand(game, never_bet, "b", observer=1, observer_rank=K)
    assert not belief.consistent
    assert belief.probs == belief.prior


def test_leduc_belief_uses_card_removal(leduc_policy: Policy) -> None:
    game = make_game("leduc")
    belief = belief_over_hand(game, leduc_policy, "rc/", observer=1, observer_rank=K, board_rank=K)
    # both kings are accounted for: the opponent cannot hold one
    assert belief.prior["K"] == 0.0 and belief.probs["K"] == 0.0
    assert belief.prior["J"] == pytest.approx(0.5)
    assert sum(belief.probs.values()) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        belief_over_hand(game, leduc_policy, "rc/", observer=1, observer_rank=K)


@pytest.mark.parametrize("game_name", ["kuhn", "leduc"])
def test_random_hands_against_bot_are_legal_and_zero_sum(game_name: str, kuhn_policy: Policy, leduc_policy: Policy) -> None:
    game = make_game(game_name)
    policy = kuhn_policy if game_name == "kuhn" else leduc_policy
    rng = np.random.default_rng(7)
    for i in range(200):
        hand = new_hand(game, rng, human_seat=i % 2)
        assert len(set(hand.cards)) == game.cards_dealt
        advance_bot(game, policy, hand, rng)
        while not game.is_terminal(hand.history):
            assert not is_bot_turn(game, hand)
            legal = game.legal_actions(hand.history)
            apply_action(game, hand, legal[int(rng.integers(len(legal)))])
            advance_bot(game, policy, hand, rng)
        assert payoff_for(game, hand, 0) == -payoff_for(game, hand, 1)
        assert abs(payoff_for(game, hand, hand.human_seat)) <= (2 if game_name == "kuhn" else 13)


def test_card_labels() -> None:
    assert card_label(make_game("kuhn"), 2) == "K"
    assert card_label(make_game("leduc"), 5).startswith("K")


def test_policy_roundtrip_and_sampling(tmp_path: Path, kuhn_policy: Policy) -> None:
    path = kuhn_policy.save(tmp_path / "kuhn.json")
    loaded = Policy.load(path)
    assert loaded.strategy == kuhn_policy.strategy and loaded.game == "kuhn"
    tree = get_tree("kuhn")
    np.testing.assert_allclose(loaded.to_table(tree.layout), kuhn_policy.to_table(tree.layout))
    rng = np.random.default_rng(0)
    draws = [loaded.sample("Kb", rng) for _ in range(200)]
    assert draws.count("b") >= 195  # K (almost) always calls
    assert loaded.action_probs("unknown", ("p", "b")) == {"p": 0.5, "b": 0.5}
