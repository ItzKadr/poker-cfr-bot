"""Shared interface for two-player zero-sum poker games with public betting.

Both Kuhn poker and Leduc Hold'em share a convenient structure that the solver exploits:

* all chance happens up front - a *deal* fixes both private cards (and the Leduc board card,
  which is simply revealed later);
* the betting sequence (the *history* string) never depends on the cards, so one betting tree
  is shared by every deal; cards only change payoffs and which information set a node maps to.

A history is a string of action characters (Leduc additionally uses ``'/'`` to separate the
two betting rounds). Utilities are always reported from player 0's point of view (zero-sum).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

__all__ = ["Deal", "Move", "PokerGame"]


@dataclass(frozen=True)
class Deal:
    """One chance outcome.

    Attributes
    ----------
    ranks:
        ``(rank of player 0, rank of player 1[, board rank])`` as integer ranks (J=0, Q=1, K=2).
    prob:
        Probability of the outcome; probabilities of all deals of a game sum to 1.
    cards:
        Concrete card ids when the deal is a raw (unfolded) permutation; empty for folded deals.
    """

    ranks: tuple[int, ...]
    prob: float
    cards: tuple[int, ...] = ()


class Move(NamedTuple):
    """A decoded action of a history (for display)."""

    player: int
    action: str
    label: str
    round: int


class PokerGame(ABC):
    """Abstract game: implement the betting rules, payoffs and information-set keys."""

    name: str = ""
    title: str = ""
    alphabet: tuple[str, ...] = ()
    rank_names: tuple[str, ...] = ("J", "Q", "K")
    suits_per_rank: int = 1
    has_board: bool = False
    ante: float = 1.0
    big_blind: float = 1.0  # chips per big blind for mbb/hand (we use the 1-chip ante)

    # ------------------------------------------------------------------ cards
    @property
    def num_ranks(self) -> int:
        return len(self.rank_names)

    @property
    def deck(self) -> tuple[int, ...]:
        """Concrete card ids ``0..n-1``; rank = id // suits_per_rank."""
        return tuple(range(self.num_ranks * self.suits_per_rank))

    @property
    def cards_dealt(self) -> int:
        return 3 if self.has_board else 2

    def card_rank(self, card: int) -> int:
        return card // self.suits_per_rank

    def card_suit(self, card: int) -> int:
        return card % self.suits_per_rank

    def deal_random(self, rng: np.random.Generator) -> tuple[int, ...]:
        """Sample concrete cards ``(p0, p1[, board])`` without replacement."""
        return tuple(int(c) for c in rng.permutation(len(self.deck))[: self.cards_dealt])

    # ------------------------------------------------------------------ rules
    @abstractmethod
    def chance_outcomes(self) -> list[Deal]:
        """All deals with their exact probabilities."""

    @abstractmethod
    def is_terminal(self, history: str) -> bool:
        """True when the hand is over (fold or showdown)."""

    @abstractmethod
    def current_player(self, history: str) -> int:
        """Player (0/1) to act at a non-terminal history."""

    @abstractmethod
    def legal_actions(self, history: str) -> tuple[str, ...]:
        """Legal action characters at a non-terminal history (sub-sequence of ``alphabet``)."""

    @abstractmethod
    def contributions(self, history: str) -> tuple[float, float]:
        """Chips each player has put into the pot (antes included)."""

    @abstractmethod
    def utility(self, history: str, ranks: tuple[int, ...]) -> float:
        """Chips won by player 0 at a terminal history (player 1 receives the negative)."""

    @abstractmethod
    def infoset_key(self, history: str, ranks: tuple[int, ...], player: int) -> str:
        """Key of the information set of ``player`` (own card + public info + history)."""

    @abstractmethod
    def parse_key(self, key: str) -> tuple[str, str | None, str]:
        """Inverse of :meth:`infoset_key`: ``(private rank name, board rank name or None, history)``."""

    @abstractmethod
    def action_label(self, history: str, action: str) -> str:
        """Human readable label of ``action`` taken at ``history`` (Check / Bet / Call / Fold / Raise)."""

    # ------------------------------------------------------------------ helpers
    def next_history(self, history: str, action: str) -> str:
        """History after ``action`` (games may append round separators)."""
        if action not in self.legal_actions(history):
            raise ValueError(f"illegal action {action!r} at history {history!r}")
        return history + action

    def round_index(self, history: str) -> int:
        """Betting round (0-based) of the player to act at ``history``."""
        return 0

    def board_visible(self, history: str) -> bool:
        """True once the public board card has been revealed."""
        return False

    def pot(self, history: str) -> float:
        return float(sum(self.contributions(history)))

    def replay(self, history: str) -> list[Move]:
        """Decode a history into a list of :class:`Move` (player, action, label, round)."""
        moves: list[Move] = []
        prefix = ""
        for ch in history:
            if ch == "/":
                prefix += ch
                continue
            player = self.current_player(prefix)
            moves.append(Move(player, ch, self.action_label(prefix, ch), self.round_index(prefix)))
            prefix += ch
        return moves

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"
