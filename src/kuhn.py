"""Kuhn poker (Kuhn, 1950).

Rules: a 3-card deck J < Q < K, each player antes 1 chip and receives one card. Player 0 acts
first; actions are ``p`` (pass = check, or fold when facing a bet) and ``b`` (bet = bet 1 chip,
or call). Terminal histories: ``pp``, ``bp``, ``bb``, ``pbp``, ``pbb``.

There are 6 equally likely deals and 12 information sets (3 cards x 4 decision points:
``""`` and ``"pb"`` for player 0, ``"p"`` and ``"b"`` for player 1).

Nash equilibria (player 0's family, parameter alpha in [0, 1/3]):
  * bet J with probability alpha, never bet Q, bet K with probability 3*alpha;
  * after ``pb``: fold J, call Q with probability alpha + 1/3, always call K.
Player 1's equilibrium is unique: bet K, check Q, bluff J with prob 1/3 after a check;
facing a bet call K, call Q with prob 1/3, fold J. The game value is -1/18 for player 0.
"""

from __future__ import annotations

from itertools import permutations

from .game import Deal, PokerGame

__all__ = ["KuhnPoker", "KUHN_GAME_VALUE", "kuhn_equilibrium_summary"]

KUHN_GAME_VALUE: float = -1.0 / 18.0


class KuhnPoker(PokerGame):
    """Kuhn poker engine implementing :class:`~src.game.PokerGame`."""

    name = "kuhn"
    title = "Kuhn poker"
    alphabet = ("p", "b")
    rank_names = ("J", "Q", "K")
    suits_per_rank = 1
    has_board = False
    ante = 1.0
    bet_size = 1.0
    TERMINALS = frozenset({"pp", "bp", "bb", "pbp", "pbb"})

    def chance_outcomes(self) -> list[Deal]:
        deals = list(permutations(range(self.num_ranks), 2))
        return [Deal(ranks=d, prob=1.0 / len(deals), cards=d) for d in deals]

    def is_terminal(self, history: str) -> bool:
        return history in self.TERMINALS

    def current_player(self, history: str) -> int:
        return len(history) % 2

    def legal_actions(self, history: str) -> tuple[str, ...]:
        if self.is_terminal(history):
            return ()
        return self.alphabet

    def contributions(self, history: str) -> tuple[float, float]:
        chips = [self.ante, self.ante]
        for i, action in enumerate(history):
            if action == "b":
                chips[i % 2] += self.bet_size
        return chips[0], chips[1]

    def utility(self, history: str, ranks: tuple[int, ...]) -> float:
        c0, c1 = self.contributions(history)
        if history in ("bp", "pbp"):  # the last player to act folded
            folder = (len(history) - 1) % 2
            return c1 if folder == 1 else -c0
        return c1 if ranks[0] > ranks[1] else -c0  # showdown, pot is balanced

    def infoset_key(self, history: str, ranks: tuple[int, ...], player: int) -> str:
        return self.rank_names[ranks[player]] + history

    def parse_key(self, key: str) -> tuple[str, str | None, str]:
        return key[0], None, key[1:]

    def action_label(self, history: str, action: str) -> str:
        facing_bet = "b" in history
        if action == "p":
            return "Fold" if facing_bet else "Check"
        return "Call" if facing_bet else "Bet"


def kuhn_equilibrium_summary(strategy: dict[str, dict[str, float]]) -> dict[str, float]:
    """Extract the quantities that characterise Kuhn equilibria from ``{key: {action: prob}}``.

    Returns ``alpha = P(bet | J)``, ``bet_Q``, ``bet_K`` (should be ``3 * alpha``), player 0's
    call probabilities after ``pb`` and player 1's bluff / call frequencies.
    """

    def bet(key: str) -> float:
        return float(strategy[key]["b"])

    return {
        "alpha": bet("J"),
        "bet_Q": bet("Q"),
        "bet_K": bet("K"),
        "three_alpha": 3.0 * bet("J"),
        "p0_call_J_after_pb": bet("Jpb"),
        "p0_call_Q_after_pb": bet("Qpb"),
        "p0_call_K_after_pb": bet("Kpb"),
        "p1_bluff_J_after_p": bet("Jp"),
        "p1_bet_Q_after_p": bet("Qp"),
        "p1_bet_K_after_p": bet("Kp"),
        "p1_call_J_vs_b": bet("Jb"),
        "p1_call_Q_vs_b": bet("Qb"),
        "p1_call_K_vs_b": bet("Kb"),
    }
