"""Textbook CFR: one scalar recursion per deal over a dictionary of :class:`InformationSet`.

This is the classic formulation (cf. Neller & Lanctot, "An Introduction to CFR", 2013) but
with exhaustive chance enumeration instead of chance sampling, so it performs *exactly* the
same updates as the vectorised :class:`~src.cfr.CFRSolver`. It exists to

* validate the vectorised engine (tests assert identical average strategies), and
* demonstrate the ~5x speed-up of the suit isomorphism in the scalar setting, where the cost
  is proportional to the number of deals (120 raw Leduc permutations vs 24 canonical ones).

Updates are buffered during a traversal and applied once per information set afterwards:
``R(I) <- R(I) + w * sum_{h in I} r(h)`` (then RM+ clipping), ``S(I) <- S(I) + w * pi_i(I) sigma(I)``.
"""

from __future__ import annotations

import numpy as np

from .cfr import CFRConfig, iteration_weights
from .game import PokerGame
from .infoset import InformationSet
from .policy import Policy

__all__ = ["ReferenceCFR"]


class ReferenceCFR:
    """Scalar recursive CFR / CFR+ / Linear CFR (slow, readable, exact)."""

    def __init__(self, game: PokerGame, config: CFRConfig | None = None) -> None:
        self.game = game
        self.config = config or CFRConfig()
        self.deals = game.chance_outcomes()
        self.infosets: dict[str, InformationSet] = {}
        self.iteration = 0
        self._sigma: dict[str, np.ndarray] = {}
        self._regret_buffer: dict[str, np.ndarray] = {}
        self._own_reach: dict[str, float] = {}

    def _get(self, key: str, history: str, player: int) -> InformationSet:
        info = self.infosets.get(key)
        if info is None:
            info = InformationSet(key, self.game.legal_actions(history), player)
            self.infosets[key] = info
        return info

    def step(self) -> None:
        t = self.iteration + 1
        regret_weight, strategy_weight, plus = iteration_weights(self.config, t)
        groups = ((0,), (1,)) if self.config.use_alternating else ((0, 1),)
        for update in groups:
            self._sigma, self._regret_buffer, self._own_reach = {}, {}, {}
            for deal in self.deals:
                self._cfr("", deal.ranks, 1.0, 1.0, deal.prob, update)
            for key, regret in self._regret_buffer.items():
                self.infosets[key].update_regrets(regret, regret_weight, plus)
            if strategy_weight > 0.0:
                for key, reach in self._own_reach.items():
                    self.infosets[key].accumulate_strategy(reach, strategy_weight, self._sigma[key])
        self.iteration = t

    def _cfr(
        self, history: str, ranks: tuple[int, ...], reach0: float, reach1: float, chance: float, update: tuple[int, ...]
    ) -> float:
        game = self.game
        if game.is_terminal(history):
            return game.utility(history, ranks)
        player = game.current_player(history)
        key = game.infoset_key(history, ranks, player)
        info = self._get(key, history, player)
        sigma = self._sigma.get(key)
        if sigma is None:  # strategy is frozen for the whole traversal
            sigma = info.current_strategy()
            self._sigma[key] = sigma
        values = np.zeros(info.num_actions)
        for j, action in enumerate(info.actions):
            child = game.next_history(history, action)
            if player == 0:
                values[j] = self._cfr(child, ranks, reach0 * sigma[j], reach1, chance, update)
            else:
                values[j] = self._cfr(child, ranks, reach0, reach1 * sigma[j], chance, update)
        node_value = float(sigma @ values)
        if player in update:
            sign, opp, own = (1.0, reach1, reach0) if player == 0 else (-1.0, reach0, reach1)
            instant = sign * chance * opp * (values - node_value)
            previous = self._regret_buffer.get(key)
            self._regret_buffer[key] = instant if previous is None else previous + instant
            self._own_reach[key] = own
        return node_value

    def train(self, iterations: int) -> None:
        for _ in range(int(iterations)):
            self.step()

    def average_strategy(self) -> dict[str, dict[str, float]]:
        return {key: info.to_dict(average=True) for key, info in self.infosets.items()}

    def average_policy(self) -> Policy:
        meta = {"variant": self.config.variant, "iterations": self.iteration, "solver": "reference"}
        return Policy(game=self.game.name, strategy=self.average_strategy(), meta=meta)
