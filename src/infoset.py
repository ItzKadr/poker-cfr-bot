r"""Information sets, Regret Matching and Regret Matching+.

Notation (Zinkevich et al., 2007)
---------------------------------
* :math:`I` - an information set: every history :math:`h` the acting player cannot tell apart
  (same private card, same public betting / board).
* :math:`A(I)` - legal actions at :math:`I`.
* :math:`R^T(I,a)` - cumulative counterfactual regret after :math:`T` iterations.
* :math:`S^T(I,a)` - cumulative reach-weighted strategy, used for the *average* strategy.

Formulas implemented here
-------------------------
Regret Matching (Hart & Mas-Colell, 2000)::

    sigma^{T+1}(I, a) = R^{T,+}(I, a) / sum_b R^{T,+}(I, b)       with x^+ = max(x, 0)
                      = 1 / |A(I)|                                if the denominator is 0

Regret Matching+ (Tammelin, 2014) clips the *cumulative* regret after every update::

    R^T(I, a) = max(R^{T-1}(I, a) + w_T * r^T(I, a), 0)

Weighted average strategy (w_t = 1 for vanilla CFR, w_t = t for Linear CFR / CFR+)::

    S^T(I, a)          = sum_t w_t * pi_i^{sigma^t}(I) * sigma^t(I, a)
    sigma_bar^T(I, a)  = S^T(I, a) / sum_b S^T(I, b)

Storage layout
--------------
For speed, all accumulators live in one structure-of-arrays :class:`InfosetTable`
(``N x A`` matrices, ``A`` = size of the game's action alphabet, illegal entries masked).
:class:`InformationSet` is a light object exposing the per-infoset API; it either owns its
arrays (stand-alone use, e.g. the textbook solver) or is a *view* into one table row.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

__all__ = [
    "regret_matching",
    "normalize_strategy_sum",
    "InformationSet",
    "InfosetLayout",
    "LayoutBuilder",
    "InfosetTable",
]


def _as_mask(values: np.ndarray, legal_mask: np.ndarray | None) -> np.ndarray:
    if legal_mask is None:
        return np.ones(values.shape, dtype=bool)
    mask = np.asarray(legal_mask, dtype=bool)
    if mask.shape != values.shape:
        raise ValueError(f"legal mask shape {mask.shape} != values shape {values.shape}")
    return mask


def _normalize(weights: np.ndarray, legal: np.ndarray) -> np.ndarray:
    """Normalise non-negative ``weights`` along the last axis; uniform over legal actions if all 0."""
    total = weights.sum(axis=-1, keepdims=True)
    uniform = legal / np.maximum(legal.sum(axis=-1, keepdims=True), 1)
    safe_total = np.where(total > 0.0, total, 1.0)
    return np.where(total > 0.0, weights / safe_total, uniform)


def regret_matching(regret_sum: np.ndarray, legal_mask: np.ndarray | None = None) -> np.ndarray:
    r"""Current strategy from cumulative regrets: :math:`\sigma(a) \propto \max(R(a), 0)`.

    Works for one information set (shape ``(A,)``) or a whole table (shape ``(N, A)``).
    Illegal actions (``legal_mask == False``) always get probability 0.

    Example: regrets ``[10, -5, 5]`` -> positive part ``[10, 0, 5]`` -> ``[2/3, 0, 1/3]``.
    """
    regrets = np.asarray(regret_sum, dtype=np.float64)
    legal = _as_mask(regrets, legal_mask)
    positive = np.where(legal, np.maximum(regrets, 0.0), 0.0)
    return _normalize(positive, legal)


def normalize_strategy_sum(strategy_sum: np.ndarray, legal_mask: np.ndarray | None = None) -> np.ndarray:
    r"""Average strategy :math:`\bar\sigma(a) = S(a) / \sum_b S(b)` (uniform if never reached)."""
    sums = np.asarray(strategy_sum, dtype=np.float64)
    legal = _as_mask(sums, legal_mask)
    return _normalize(np.where(legal, np.maximum(sums, 0.0), 0.0), legal)


class InformationSet:
    """Regret / strategy accumulators of a single information set.

    Parameters
    ----------
    key:
        Canonical infoset key, e.g. ``"Kpb"`` (Kuhn) or ``"KQ:rc/r"`` (Leduc).
    actions:
        Legal actions at this infoset, in a fixed order.
    player:
        Acting player (0 or 1).
    regret_row, strategy_row, columns:
        Optional views into an :class:`InfosetTable` row; ``columns`` selects the legal entries.
        When omitted, the infoset owns fresh zero-initialised arrays.
    """

    __slots__ = ("key", "actions", "player", "_cols", "_regret", "_strategy")

    def __init__(
        self,
        key: str,
        actions: Sequence[str],
        player: int = 0,
        *,
        regret_row: np.ndarray | None = None,
        strategy_row: np.ndarray | None = None,
        columns: np.ndarray | None = None,
    ) -> None:
        self.key = key
        self.actions = tuple(actions)
        self.player = int(player)
        num_actions = len(self.actions)
        self._cols = np.arange(num_actions) if columns is None else np.asarray(columns, dtype=np.intp)
        if len(self._cols) != num_actions:
            raise ValueError("columns must have one entry per legal action")
        width = int(self._cols.max()) + 1 if num_actions else 0
        self._regret = np.zeros(width) if regret_row is None else regret_row
        self._strategy = np.zeros(width) if strategy_row is None else strategy_row

    @property
    def num_actions(self) -> int:
        return len(self.actions)

    @property
    def regret_sum(self) -> np.ndarray:
        """Cumulative regrets ``R(I, a)`` over legal actions (a copy)."""
        return self._regret[self._cols].copy()

    @property
    def strategy_sum(self) -> np.ndarray:
        """Cumulative weighted strategy ``S(I, a)`` over legal actions (a copy)."""
        return self._strategy[self._cols].copy()

    def current_strategy(self) -> np.ndarray:
        """Regret Matching strategy for the next iteration."""
        return regret_matching(self.regret_sum)

    def average_strategy(self) -> np.ndarray:
        """Normalised average strategy - the quantity that converges to a Nash equilibrium."""
        return normalize_strategy_sum(self.strategy_sum)

    def update_regrets(self, instant_regret: np.ndarray, weight: float = 1.0, plus: bool = False) -> None:
        """``R <- R + weight * r``; with ``plus=True`` apply Regret Matching+ clipping ``R <- max(R, 0)``."""
        updated = self._regret[self._cols] + weight * np.asarray(instant_regret, dtype=np.float64)
        if plus:
            np.maximum(updated, 0.0, out=updated)
        self._regret[self._cols] = updated

    def accumulate_strategy(self, reach: float, weight: float = 1.0, strategy: np.ndarray | None = None) -> None:
        """``S <- S + weight * pi_i(I) * sigma(I)`` (``sigma`` defaults to the current strategy)."""
        sigma = self.current_strategy() if strategy is None else np.asarray(strategy, dtype=np.float64)
        self._strategy[self._cols] += weight * reach * sigma

    def to_dict(self, average: bool = True) -> dict[str, float]:
        """``{action: probability}`` for the average (default) or current strategy."""
        probs = self.average_strategy() if average else self.current_strategy()
        return {a: float(p) for a, p in zip(self.actions, probs)}

    def __repr__(self) -> str:
        probs = ", ".join(f"{a}={p:.3f}" for a, p in self.to_dict().items())
        return f"InformationSet({self.key!r}, player={self.player}, avg=[{probs}])"


@dataclass(frozen=True)
class InfosetLayout:
    """Static description of all information sets of a game (independent of any solver state)."""

    alphabet: tuple[str, ...]
    keys: tuple[str, ...]
    players: np.ndarray
    legal_mask: np.ndarray
    index: dict[str, int] = field(repr=False)

    @property
    def num_infosets(self) -> int:
        return len(self.keys)

    @property
    def num_actions(self) -> int:
        return len(self.alphabet)

    def legal_columns(self, i: int) -> np.ndarray:
        return np.flatnonzero(self.legal_mask[i])

    def legal_actions(self, i: int) -> tuple[str, ...]:
        return tuple(self.alphabet[c] for c in self.legal_columns(i))

    def uniform_strategy(self) -> np.ndarray:
        return normalize_strategy_sum(np.zeros(self.legal_mask.shape), self.legal_mask)


class LayoutBuilder:
    """Registers information sets while a game tree is being enumerated."""

    def __init__(self, alphabet: Sequence[str]) -> None:
        self.alphabet = tuple(alphabet)
        self._col = {a: i for i, a in enumerate(self.alphabet)}
        self._keys: list[str] = []
        self._index: dict[str, int] = {}
        self._players: list[int] = []
        self._legal: list[tuple[str, ...]] = []

    def add(self, key: str, legal_actions: Sequence[str], player: int) -> int:
        """Return the index of ``key``, registering it on first sight (idempotent)."""
        idx = self._index.get(key)
        legal = tuple(legal_actions)
        if idx is not None:
            if self._legal[idx] != legal or self._players[idx] != player:
                raise ValueError(f"inconsistent information set {key!r}: perfect recall violated")
            return idx
        idx = len(self._keys)
        self._index[key] = idx
        self._keys.append(key)
        self._players.append(int(player))
        self._legal.append(legal)
        return idx

    def build(self) -> InfosetLayout:
        mask = np.zeros((len(self._keys), len(self.alphabet)), dtype=bool)
        for i, legal in enumerate(self._legal):
            mask[i, [self._col[a] for a in legal]] = True
        return InfosetLayout(
            alphabet=self.alphabet,
            keys=tuple(self._keys),
            players=np.asarray(self._players, dtype=np.int8),
            legal_mask=mask,
            index=dict(self._index),
        )


class InfosetTable:
    """Structure-of-arrays storage of ``R`` and ``S`` for every information set of a layout."""

    def __init__(self, layout: InfosetLayout) -> None:
        self.layout = layout
        shape = layout.legal_mask.shape
        self.regret_sum = np.zeros(shape)
        self.strategy_sum = np.zeros(shape)

    def __len__(self) -> int:
        return self.layout.num_infosets

    def __contains__(self, key: object) -> bool:
        return key in self.layout.index

    def current_strategy(self) -> np.ndarray:
        """Regret Matching applied to every infoset at once, shape ``(N, A)``."""
        return regret_matching(self.regret_sum, self.layout.legal_mask)

    def average_strategy(self) -> np.ndarray:
        """Average strategy of every infoset, shape ``(N, A)``."""
        return normalize_strategy_sum(self.strategy_sum, self.layout.legal_mask)

    def __getitem__(self, key: str) -> InformationSet:
        i = self.layout.index[key]
        return InformationSet(
            key,
            self.layout.legal_actions(i),
            int(self.layout.players[i]),
            regret_row=self.regret_sum[i],
            strategy_row=self.strategy_sum[i],
            columns=self.layout.legal_columns(i),
        )

    def infosets(self) -> list[InformationSet]:
        return [self[k] for k in self.layout.keys]
