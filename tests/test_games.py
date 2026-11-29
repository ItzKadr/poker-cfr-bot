"""Rules of the Kuhn and Leduc engines."""

from __future__ import annotations

import pytest

from src.kuhn import KuhnPoker
from src.leduc import LeducHoldem, hand_strength
from src.tree import get_tree

J, Q, K = 0, 1, 2


def test_kuhn_counts() -> None:
    game = KuhnPoker()
    deals = game.chance_outcomes()
    assert len(deals) == 6
    assert sum(d.prob for d in deals) == pytest.approx(1.0)
    assert get_tree("kuhn").num_infosets == 12


@pytest.mark.parametrize(
    "history, ranks, expected",
    [
        ("pp", (K, J), 1.0),  # check-check, K wins the 2-chip pot
        ("pp", (J, Q), -1.0),
        ("bp", (J, K), 1.0),  # player 1 folds to a bet
        ("bb", (Q, K), -2.0),  # bet-call showdown
        ("pbp", (K, J), -1.0),  # player 0 folds after check-bet
        ("pbb", (K, Q), 2.0),
    ],
)
def test_kuhn_utilities(history: str, ranks: tuple[int, int], expected: float) -> None:
    assert KuhnPoker().utility(history, ranks) == expected


def test_kuhn_labels() -> None:
    game = KuhnPoker()
    assert [m.label for m in game.replay("pbb")] == ["Check", "Bet", "Call"]
    assert [m.player for m in game.replay("pbb")] == [0, 1, 0]
    assert game.parse_key("Kpb") == ("K", None, "pb")


def test_leduc_counts() -> None:
    tree = get_tree("leduc")
    assert tree.num_infosets == 288
    assert tree.num_decision_nodes == 36
    assert tree.num_deals == 24
    assert get_tree("leduc", fold_suits=False).num_deals == 120


def test_leduc_betting_rules() -> None:
    game = LeducHoldem()
    assert game.legal_actions("") == ("c", "r")
    assert game.legal_actions("r") == ("f", "c", "r")
    assert game.legal_actions("rr") == ("f", "c")  # max 2 raises per round
    assert game.next_history("c", "c") == "cc/"  # round closes, board revealed
    assert game.next_history("r", "c") == "rc/"
    assert game.current_player("cc/") == 0
    assert game.next_history("cc/r", "c") == "cc/rc"
    assert game.is_terminal("cc/rc") and game.is_terminal("rf") and not game.is_terminal("rc/")
    with pytest.raises(ValueError):
        game.next_history("rr", "r")


def test_leduc_contributions_and_payoffs() -> None:
    game = LeducHoldem()
    assert game.contributions("") == (1.0, 1.0)
    assert game.contributions("rrc/") == (5.0, 5.0)  # 1 + 2 + 2
    assert game.contributions("rrc/rrc") == (13.0, 13.0)  # + 4 + 4: the maximum pot is 26
    # pair beats high card, higher pair/high card wins, equal ranks split
    assert hand_strength(J, J) > hand_strength(K, Q)
    assert game.utility("rrc/rrc", (J, K, J)) == 13.0
    assert game.utility("cc/cc", (Q, K, J)) == -1.0
    assert game.utility("cc/cc", (Q, Q, K)) == 0.0
    assert game.utility("crf", (J, K, Q)) == -1.0  # player 0 folds to a 2-chip bet
    assert game.utility("rc/rf", (J, K, Q)) == 3.0  # player 1 folds in round 2


def test_leduc_keys_and_labels() -> None:
    game = LeducHoldem()
    assert game.infoset_key("r", (K, Q, J), 1) == "Q:r"
    assert game.infoset_key("rc/r", (K, Q, J), 1) == "QJ:rc/r"
    assert game.parse_key("QJ:rc/r") == ("Q", "J", "rc/r")
    labels = [m.label for m in game.replay("rrc/cr")]
    assert labels == ["Bet", "Raise", "Call", "Check", "Bet"]
    assert [m.round for m in game.replay("rrc/cr")] == [0, 0, 0, 1, 1]
