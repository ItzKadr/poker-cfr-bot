r"""Compiled game tree, vectorised over chance outcomes.

Because the betting tree of Kuhn / Leduc does not depend on the cards, we enumerate it *once*
and attach to every node NumPy arrays indexed by deal ``d = 0..D-1``:

* decision node: the information-set id of the acting player for every deal, plus a 0/1
  aggregation matrix ``M`` (``U x D``, ``U`` = distinct infosets at the node) so that
  ``M @ x`` sums any per-deal quantity into per-infoset totals;
* terminal node: player 0's payoff for every deal.

A CFR traversal then visits each betting node once and does all deals in one vector op
(``D = 6`` for Kuhn, ``D = 24`` for folded Leduc, ``D = 120`` unfolded) instead of recursing
``D`` times. Infoset keys, legal actions and payoffs are computed once at build time and
cached (:func:`get_tree`), so the hot loop never touches strings or copies game states.
Table look-ups use precomputed *flat* indices (``np.take`` on a raveled ``(N, A)`` table),
which is ~5x faster than 2-D fancy indexing for these tiny arrays.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from .game import Deal, PokerGame
from .games import make_game
from .infoset import InfosetLayout, LayoutBuilder

__all__ = ["Node", "GameTree", "get_tree"]


@dataclass(slots=True, eq=False)
class Node:
    """A betting node. ``player == -1`` marks a terminal node."""

    history: str
    player: int
    actions: tuple[str, ...] = ()
    children: tuple[int, ...] = ()
    cols: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.intp))
    infosets: np.ndarray | None = None  # (D,) infoset id per deal
    unique: np.ndarray | None = None  # (U,) distinct infoset ids at this node
    position: np.ndarray | None = None  # (D,) index into ``unique`` for each deal
    aggregate: np.ndarray | None = None  # (U, D) 0/1 matrix: sums deals into infosets
    representative: np.ndarray | None = None  # (U,) one deal belonging to each infoset
    gather: np.ndarray | None = None  # (k, D) flat indices of sigma(I(d), a) in an (N, A) table
    block: np.ndarray | None = None  # (U, k) flat indices of (infoset, action) for table updates
    utility: np.ndarray | None = None  # (D,) chips won by player 0 (terminal only)

    @property
    def is_terminal(self) -> bool:
        return self.player < 0


class GameTree:
    """Betting tree of ``game`` with per-deal infoset ids and payoffs."""

    def __init__(self, game: PokerGame) -> None:
        self.game = game
        self.deals: tuple[Deal, ...] = tuple(game.chance_outcomes())
        self.chance = np.array([d.prob for d in self.deals], dtype=np.float64)
        if not np.isclose(self.chance.sum(), 1.0):
            raise ValueError(f"chance probabilities sum to {self.chance.sum()}, expected 1")
        self._ranks = [d.ranks for d in self.deals]
        self._col = {a: i for i, a in enumerate(game.alphabet)}
        builder = LayoutBuilder(game.alphabet)
        self.nodes: list[Node] = []
        self.root = self._build("", builder)
        self.layout: InfosetLayout = builder.build()

    # ------------------------------------------------------------------ build
    def _build(self, history: str, builder: LayoutBuilder) -> int:
        game = self.game
        node_id = len(self.nodes)
        if game.is_terminal(history):
            utility = np.array([game.utility(history, r) for r in self._ranks], dtype=np.float64)
            self.nodes.append(Node(history, -1, utility=utility))
            return node_id

        player = game.current_player(history)
        actions = game.legal_actions(history)
        ids = np.array(
            [builder.add(game.infoset_key(history, r, player), actions, player) for r in self._ranks],
            dtype=np.intp,
        )
        unique, position = np.unique(ids, return_inverse=True)
        num_deals = len(self._ranks)
        aggregate = np.zeros((len(unique), num_deals))
        aggregate[position, np.arange(num_deals)] = 1.0
        representative = np.array([np.flatnonzero(position == u)[0] for u in range(len(unique))])
        cols = np.array([self._col[a] for a in actions], dtype=np.intp)
        width = len(game.alphabet)  # row stride of the flattened (N, A) tables
        node = Node(
            history=history,
            player=player,
            actions=actions,
            cols=cols,
            infosets=ids,
            unique=unique,
            position=position.reshape(-1),
            aggregate=aggregate,
            representative=representative,
            gather=cols[:, None] + width * ids[None, :],
            block=unique[:, None] * width + cols[None, :],
        )
        self.nodes.append(node)
        node.children = tuple(self._build(game.next_history(history, a), builder) for a in actions)
        return node_id

    # ------------------------------------------------------------------ info
    @property
    def num_deals(self) -> int:
        return len(self.deals)

    @property
    def num_infosets(self) -> int:
        return self.layout.num_infosets

    @property
    def num_decision_nodes(self) -> int:
        return sum(not n.is_terminal for n in self.nodes)

    @property
    def num_terminal_nodes(self) -> int:
        return sum(n.is_terminal for n in self.nodes)

    def uniform_strategy(self) -> np.ndarray:
        """Uniform-random strategy table ``(N, A)``."""
        return self.layout.uniform_strategy()

    def __repr__(self) -> str:
        return (
            f"GameTree({self.game!r}: deals={self.num_deals}, infosets={self.num_infosets}, "
            f"decision_nodes={self.num_decision_nodes}, terminals={self.num_terminal_nodes})"
        )


@lru_cache(maxsize=8)
def get_tree(name: str, fold_suits: bool = True) -> GameTree:
    """Build (once) and cache the compiled tree of a game. Treat the result as read-only."""
    return GameTree(make_game(name, fold_suits=fold_suits))
