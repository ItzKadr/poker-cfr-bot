"""Leduc Hold'em (Southey et al., 2005) with suit-isomorphic chance folding.

Rules
-----
* Deck of 6 cards: J, J, Q, Q, K, K (two suits). Each player antes 1 chip and gets one card.
* Two betting rounds. One public board card is revealed after round 1.
* Actions: ``f`` fold (only when facing a bet), ``c`` check/call, ``r`` bet/raise.
  Bet/raise size is 2 chips in round 1 and 4 chips in round 2; at most 2 raises per round.
  Player 0 acts first in both rounds.
* Showdown: a private card that pairs the board beats any unpaired hand; otherwise the higher
  rank wins; equal ranks split the pot.

There are 6 decision points per round (``""``, ``c``, ``cr``, ``crr``, ``r``, ``rr``), so the
game has ``3 * 6 + (3 * 3) * (5 * 6) = 18 + 270 = 288`` information sets.

Suit isomorphism
----------------
Suits never matter for payoffs, so the 120 ordered deals ``(p0 card, p1 card, board)`` collapse
onto 24 canonical rank triples. The probability of a rank triple is the number of suit
assignments realising it divided by 120::

    P(r0, r1, rb) = prod_r  P(2, k_r) / (6 * 5 * 4),     k_r = #{r0, r1, rb equal to r}

with ``P(n, k) = n! / (n-k)!`` (zero when ``k > n``; three cards of one rank are impossible).
E.g. ``(J, Q, K)`` has weight 8/120 and ``(J, J, Q)`` has weight 4/120. 6 * 8 + 18 * 4 = 120.
"""

from __future__ import annotations

from itertools import permutations, product
from math import perm

from .game import Deal, PokerGame

__all__ = ["LeducHoldem", "canonical_deals", "hand_strength"]


def hand_strength(private_rank: int, board_rank: int) -> int:
    """Showdown strength: a pair with the board beats every high card."""
    return 100 + private_rank if private_rank == board_rank else private_rank


def canonical_deals(num_ranks: int = 3, suits_per_rank: int = 2) -> list[Deal]:
    """The 24 canonical ``(p0 rank, p1 rank, board rank)`` outcomes with exact probabilities."""
    deck_size = num_ranks * suits_per_rank
    total = deck_size * (deck_size - 1) * (deck_size - 2)
    deals: list[Deal] = []
    for ranks in product(range(num_ranks), repeat=3):
        ways = 1
        for rank in range(num_ranks):
            ways *= perm(suits_per_rank, ranks.count(rank))
        if ways:
            deals.append(Deal(ranks=ranks, prob=ways / total))
    return deals


class LeducHoldem(PokerGame):
    """Leduc Hold'em engine implementing :class:`~src.game.PokerGame`.

    Parameters
    ----------
    fold_suits:
        If True (default) enumerate the 24 rank-isomorphic deals with exact weights; otherwise
        enumerate all 120 ordered card permutations with probability 1/120 each.
    """

    name = "leduc"
    title = "Leduc Hold'em"
    alphabet = ("f", "c", "r")
    rank_names = ("J", "Q", "K")
    suits_per_rank = 2
    has_board = True
    ante = 1.0
    raise_sizes = (2.0, 4.0)
    max_raises = 2

    def __init__(self, fold_suits: bool = True) -> None:
        self.fold_suits = fold_suits

    def __repr__(self) -> str:
        return f"LeducHoldem(fold_suits={self.fold_suits})"

    # ------------------------------------------------------------------ chance
    def chance_outcomes(self) -> list[Deal]:
        if self.fold_suits:
            return canonical_deals(self.num_ranks, self.suits_per_rank)
        perms = list(permutations(self.deck, 3))
        return [Deal(tuple(self.card_rank(c) for c in cards), 1.0 / len(perms), cards) for cards in perms]

    # ------------------------------------------------------------------ betting
    @staticmethod
    def _rounds(history: str) -> list[str]:
        return history.split("/")

    @staticmethod
    def _round_closed(actions: str) -> bool:
        """A round ends with check-check or with a call of a bet/raise."""
        return len(actions) >= 2 and actions[-1] == "c"

    def round_index(self, history: str) -> int:
        return history.count("/")

    def board_visible(self, history: str) -> bool:
        return "/" in history

    def is_terminal(self, history: str) -> bool:
        if history.endswith("f"):
            return True
        rounds = self._rounds(history)
        return len(rounds) == 2 and self._round_closed(rounds[1])

    def current_player(self, history: str) -> int:
        return len(self._rounds(history)[-1]) % 2

    def legal_actions(self, history: str) -> tuple[str, ...]:
        if self.is_terminal(history):
            return ()
        actions = self._rounds(history)[-1]
        if not actions.endswith("r"):
            return ("c", "r")
        if actions.count("r") < self.max_raises:
            return ("f", "c", "r")
        return ("f", "c")

    def next_history(self, history: str, action: str) -> str:
        nxt = super().next_history(history, action)
        rounds = self._rounds(nxt)
        if len(rounds) == 1 and action != "f" and self._round_closed(rounds[0]):
            nxt += "/"  # round 1 closed: board card is dealt, round 2 starts
        return nxt

    def contributions(self, history: str) -> tuple[float, float]:
        chips = [self.ante, self.ante]
        for rnd, actions in enumerate(self._rounds(history)):
            for i, action in enumerate(actions):
                player = i % 2
                if action == "r":
                    chips[player] = chips[1 - player] + self.raise_sizes[rnd]
                elif action == "c":
                    chips[player] = chips[1 - player]
        return chips[0], chips[1]

    def utility(self, history: str, ranks: tuple[int, ...]) -> float:
        c0, c1 = self.contributions(history)
        if history.endswith("f"):
            folder = (len(self._rounds(history)[-1]) - 1) % 2
            return c1 if folder == 1 else -c0
        s0 = hand_strength(ranks[0], ranks[2])
        s1 = hand_strength(ranks[1], ranks[2])
        if s0 > s1:
            return c1
        if s0 < s1:
            return -c0
        return 0.0

    # ------------------------------------------------------------------ information
    def infoset_key(self, history: str, ranks: tuple[int, ...], player: int) -> str:
        private = self.rank_names[ranks[player]]
        if self.board_visible(history):
            return f"{private}{self.rank_names[ranks[2]]}:{history}"
        return f"{private}:{history}"

    def parse_key(self, key: str) -> tuple[str, str | None, str]:
        cards, history = key.split(":", 1)
        return cards[0], (cards[1] if len(cards) > 1 else None), history

    def action_label(self, history: str, action: str) -> str:
        facing_bet = self._rounds(history)[-1].endswith("r")
        if action == "f":
            return "Fold"
        if action == "c":
            return "Call" if facing_bet else "Check"
        return "Raise" if facing_bet else "Bet"
