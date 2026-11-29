r"""Counterfactual Regret Minimisation: vanilla CFR, CFR+ and Linear CFR.

Counterfactual value and regret (Zinkevich et al., 2007)
--------------------------------------------------------
For player :math:`i`, information set :math:`I` and the current profile :math:`\sigma^t`::

    v_i(I)      = sum_{h in I} pi_{-i}(h) * pi_c(h) * u_i(h)          (counterfactual value)
    r^t(I, a)   = v_i(I -> a) - v_i(I)                               (instantaneous regret)

``pi_{-i}`` is the opponent's reach probability and ``pi_c`` the chance probability: the value
is "counterfactual" because player i's own reach is replaced by 1 (as if i had tried to reach I).

Variants (``t`` = 1-based iteration)
------------------------------------
=========  ==================================  ===========================  ===============
variant    cumulative regret                   average-strategy weight w_t  updates
=========  ==================================  ===========================  ===============
vanilla    R += r                              1                            simultaneous
cfr+       R = max(R + r, 0)  (RM+)            max(t - d, 0) (delay d)      alternating
linear     R += t * r                          t                            alternating
=========  ==================================  ===========================  ===============

* CFR+ - Tammelin (2014); Tammelin, Burch, Johanson & Bowling (2015).
* Linear CFR - Brown & Sandholm (2019), DCFR with alpha = beta = gamma = 1.

Best response & exploitability
------------------------------
:func:`best_response` is an exact dynamic programme over the compiled tree. Walking bottom-up,
at every responder node the opponent-and-chance-weighted values of each action are summed over
all histories of an information set and the arg-max action is chosen *per information set*
(not per history), so the response cannot peek at the opponent's card::

    BR_i(sigma_{-i}) = max_{sigma_i} u_i(sigma_i, sigma_{-i})
    NashConv(sigma)   = BR_0(sigma_1) + BR_1(sigma_0)       (>= 0, = 0 iff Nash)
    exploitability    = NashConv / 2   [chips/hand];  mbb/hand = 1000 * exploitability / big blind
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Callable, Iterable, Literal

import numpy as np

from .infoset import InfosetTable
from .policy import Policy
from .tree import GameTree

__all__ = [
    "Variant",
    "VARIANTS",
    "CFRConfig",
    "iteration_weights",
    "CFRSolver",
    "ConvergencePoint",
    "BestResponse",
    "ExploitabilityReport",
    "best_response",
    "expected_value",
    "exploitability",
    "evaluate_policy",
    "checkpoint_schedule",
]

logger = logging.getLogger(__name__)

Variant = Literal["vanilla", "cfr+", "linear"]
VARIANTS: tuple[Variant, ...] = ("vanilla", "cfr+", "linear")


@dataclass(frozen=True)
class CFRConfig:
    """Solver configuration.

    Attributes
    ----------
    variant:
        ``"vanilla"``, ``"cfr+"`` or ``"linear"``.
    alternating:
        Alternating (one player per traversal) vs simultaneous updates; ``None`` picks the
        variant's default (vanilla: simultaneous, CFR+ / Linear: alternating).
    averaging_delay:
        CFR+ only: iteration ``t`` contributes ``max(t - d, 0)`` to the average strategy, i.e.
        the first ``d`` (noisy) iterates are discarded. ``d = 10`` was slightly better than
        ``d = 0`` at every checkpoint on Leduc in our runs; ``d = 0`` is plain linear averaging.
    """

    variant: Variant = "cfr+"
    alternating: bool | None = None
    averaging_delay: int = 10

    def __post_init__(self) -> None:
        if self.variant not in VARIANTS:
            raise ValueError(f"unknown variant {self.variant!r}; expected one of {VARIANTS}")
        if self.averaging_delay < 0:
            raise ValueError("averaging_delay must be >= 0")

    @property
    def use_alternating(self) -> bool:
        if self.alternating is None:
            return self.variant != "vanilla"
        return self.alternating


def iteration_weights(config: CFRConfig, t: int) -> tuple[float, float, bool]:
    """Return ``(regret weight, average-strategy weight, use RM+ clipping)`` for iteration ``t``."""
    if config.variant == "vanilla":
        return 1.0, 1.0, False
    if config.variant == "cfr+":
        return 1.0, float(max(t - config.averaging_delay, 0)), True
    return float(t), float(t), False  # linear


@dataclass(frozen=True)
class BestResponse:
    """Exact best response of ``responder`` against a fixed opponent strategy."""

    responder: int
    value: float  # expected chips/hand for the responder
    actions: dict[str, str]  # responder infoset key -> best (pure) action


@dataclass(frozen=True)
class ExploitabilityReport:
    """Best-response values, NashConv and exploitability of a strategy profile."""

    br_value_p0: float  # player 0 best-responding to player 1's strategy
    br_value_p1: float  # player 1 best-responding to player 0's strategy
    game_value: float  # value of the profile for player 0
    big_blind: float = 1.0

    @property
    def nash_conv(self) -> float:
        return self.br_value_p0 + self.br_value_p1

    @property
    def exploitability(self) -> float:
        """Average gain of a best responder over the two seats, chips/hand."""
        return 0.5 * self.nash_conv

    @property
    def mbb_per_hand(self) -> float:
        return 1000.0 * self.exploitability / self.big_blind


@dataclass(frozen=True)
class ConvergencePoint:
    """Snapshot of solver quality at one iteration."""

    iteration: int
    exploitability: float  # average strategy, chips/hand
    exploitability_mbb: float  # average strategy, mbb/hand
    current_exploitability: float  # current (last-iterate) strategy, chips/hand
    game_value: float  # value of the average profile for player 0
    solve_seconds: float  # cumulative solver time, evaluation excluded


# ---------------------------------------------------------------------------------------------
# Evaluation: game value, best response, exploitability
# ---------------------------------------------------------------------------------------------
def expected_value(tree: GameTree, strategy: np.ndarray) -> float:
    """Expected chips/hand won by player 0 when both players follow ``strategy`` (``N x A``)."""
    nodes = tree.nodes

    def rec(node_id: int, reach: np.ndarray) -> float:
        node = nodes[node_id]
        if node.player < 0:
            return float(reach @ node.utility)
        probs = flat.take(node.gather)  # (k, D)
        return sum(rec(child, reach * probs[j]) for j, child in enumerate(node.children))

    flat = np.ascontiguousarray(strategy).reshape(-1)
    return rec(tree.root, tree.chance)


def best_response(tree: GameTree, strategy: np.ndarray, responder: int) -> BestResponse:
    """Exact best response of ``responder`` to the opponent part of ``strategy`` (``N x A``).

    Dynamic programming bottom-up over the betting tree, vectorised over deals. The recursion
    returns, per deal, ``pi_c * pi_opp * u_responder`` under the best response below the node,
    so summing a vector over the deals of an infoset yields its counterfactual value.
    """
    nodes = tree.nodes
    layout = tree.layout
    num_deals = tree.num_deals
    arange = np.arange(num_deals)
    sign = 1.0 if responder == 0 else -1.0
    choice: dict[int, int] = {}

    def rec(node_id: int, weight: np.ndarray) -> np.ndarray:
        node = nodes[node_id]
        if node.player < 0:
            return sign * node.utility * weight
        if node.player == responder:
            values = np.stack([rec(child, weight) for child in node.children])  # (k, D)
            q = node.aggregate @ values.T  # (U, k) counterfactual action values per infoset
            best = q.argmax(axis=1)
            for infoset, b in zip(node.unique, best):
                choice[int(infoset)] = int(node.cols[b])
            return values[best[node.position], arange]
        probs = flat.take(node.gather)  # (k, D)
        total = np.zeros(num_deals)
        for j, child in enumerate(node.children):
            total += rec(child, weight * probs[j])
        return total

    flat = np.ascontiguousarray(strategy).reshape(-1)
    value = float(rec(tree.root, tree.chance).sum())
    actions = {layout.keys[i]: layout.alphabet[c] for i, c in sorted(choice.items())}
    return BestResponse(responder=responder, value=value, actions=actions)


def exploitability(tree: GameTree, strategy: np.ndarray) -> ExploitabilityReport:
    """Exploitability report of the profile ``strategy`` (``N x A``) on ``tree``."""
    return ExploitabilityReport(
        br_value_p0=best_response(tree, strategy, 0).value,
        br_value_p1=best_response(tree, strategy, 1).value,
        game_value=expected_value(tree, strategy),
        big_blind=tree.game.big_blind,
    )


def evaluate_policy(tree: GameTree, policy: Policy) -> ExploitabilityReport:
    """Exploitability of a :class:`Policy` (matched to the tree by infoset keys)."""
    return exploitability(tree, policy.to_table(tree.layout))


def checkpoint_schedule(iterations: int, every: int, early_points: int = 8) -> list[int]:
    """Iterations at which to evaluate: every ``every`` iterations, the final one, and a few
    log-spaced early checkpoints (1, 2, 4, ...) so log-log curves cover the first decade."""
    if iterations < 1:
        return []
    every = max(1, int(every))
    points = set(range(every, iterations + 1, every)) | {iterations}
    if every > 1:
        early = np.unique(np.round(np.logspace(0, np.log10(every), early_points)).astype(int))
        points |= {int(p) for p in early if p < every}
    return sorted(p for p in points if 1 <= p <= iterations)


# ---------------------------------------------------------------------------------------------
# Solver
# ---------------------------------------------------------------------------------------------
class CFRSolver:
    """Full-width CFR family solver on a compiled :class:`GameTree`.

    Each iteration performs one (simultaneous) or two (alternating) depth-first traversals of
    the betting tree; every traversal handles all deals at once with NumPy vectors.
    """

    def __init__(self, tree: GameTree, config: CFRConfig | None = None) -> None:
        self.tree = tree
        self.config = config or CFRConfig()
        self.table = InfosetTable(tree.layout)
        self.iteration = 0
        self.solve_seconds = 0.0
        self._nodes = tree.nodes
        self._chance = tree.chance
        self._ones = np.ones(tree.num_deals)
        self._sigma = tree.uniform_strategy().reshape(-1)  # flat (N*A,) current strategy
        self._regret_flat = self.table.regret_sum.reshape(-1)  # views: writes hit the table
        self._strategy_flat = self.table.strategy_sum.reshape(-1)
        self._update = (False, False)
        self._regret_weight = 1.0
        self._strategy_weight = 1.0
        self._plus = False

    # ------------------------------------------------------------------ iterations
    def step(self) -> None:
        """Run one CFR iteration (updates regrets and strategy sums in place)."""
        t = self.iteration + 1
        self._regret_weight, self._strategy_weight, self._plus = iteration_weights(self.config, t)
        if self.config.use_alternating:
            for player in (0, 1):
                self._traverse_root((player == 0, player == 1))
        else:
            self._traverse_root((True, True))
        self.iteration = t

    def _traverse_root(self, update: tuple[bool, bool]) -> None:
        self._sigma = self.table.current_strategy().reshape(-1)  # regret matching for every infoset
        self._update = update
        self._traverse(self.tree.root, self._ones, self._ones)

    def _traverse(self, node_id: int, reach0: np.ndarray, reach1: np.ndarray) -> np.ndarray:
        """Return player 0's expected payoff per deal below ``node_id`` and update the tables."""
        node = self._nodes[node_id]
        if node.player < 0:
            return node.utility
        player = node.player
        probs = self._sigma.take(node.gather)  # (k, D) current strategy of every deal's infoset
        values = np.empty(probs.shape)  # (k, D) player 0 payoff after each action
        if player == 0:
            for j, child in enumerate(node.children):
                values[j] = self._traverse(child, reach0 * probs[j], reach1)
        else:
            for j, child in enumerate(node.children):
                values[j] = self._traverse(child, reach0, reach1 * probs[j])
        node_value = (probs * values).sum(axis=0)

        if self._update[player]:
            if player == 0:
                cf_weight, own_reach = self._chance * reach1, reach0
            else:
                cf_weight, own_reach = -self._chance * reach0, reach1  # player 1 utility = -u_0
            # r(I, a) = sum_{h in I} pi_c(h) pi_opp(h) (v(h, a) - v(h)), summed by the 0/1 matrix
            instant = node.aggregate @ ((values - node_value) * cf_weight).T  # (U, k)
            block = node.block  # (U, k) flat indices, unique -> plain fancy assignment is safe
            regrets = self._regret_flat.take(block) + self._regret_weight * instant
            if self._plus:
                np.maximum(regrets, 0.0, out=regrets)
            self._regret_flat[block] = regrets
            if self._strategy_weight > 0.0:
                # own reach is identical for every history of an infoset (perfect recall)
                own = self._strategy_weight * own_reach[node.representative]
                self._strategy_flat[block] += own[:, None] * self._sigma.take(block)
        return node_value

    def solve(
        self,
        iterations: int,
        checkpoints: Iterable[int] | None = None,
        callback: Callable[[ConvergencePoint], None] | None = None,
    ) -> list[ConvergencePoint]:
        """Run ``iterations`` more iterations, evaluating at the absolute iteration numbers in
        ``checkpoints``. Returns the recorded :class:`ConvergencePoint` list."""
        targets = set(checkpoints or ())
        history: list[ConvergencePoint] = []
        for _ in range(int(iterations)):
            start = time.perf_counter()
            self.step()
            self.solve_seconds += time.perf_counter() - start
            if self.iteration in targets:
                point = self.evaluate()
                history.append(point)
                logger.debug(
                    "%s %s it=%d expl=%.6f", self.tree.game.name, self.config.variant, point.iteration, point.exploitability
                )
                if callback is not None:
                    callback(point)
        return history

    # ------------------------------------------------------------------ results
    def current_strategy(self) -> np.ndarray:
        return self.table.current_strategy()

    def average_strategy(self) -> np.ndarray:
        return self.table.average_strategy()

    def evaluate(self) -> ConvergencePoint:
        avg = exploitability(self.tree, self.average_strategy())
        cur = exploitability(self.tree, self.current_strategy())
        return ConvergencePoint(
            iteration=self.iteration,
            exploitability=avg.exploitability,
            exploitability_mbb=avg.mbb_per_hand,
            current_exploitability=cur.exploitability,
            game_value=avg.game_value,
            solve_seconds=self.solve_seconds,
        )

    def average_policy(self) -> Policy:
        meta = {
            "variant": self.config.variant,
            "iterations": self.iteration,
            "alternating": self.config.use_alternating,
            "averaging_delay": self.config.averaging_delay,
        }
        return Policy.from_table(self.tree.game.name, self.tree.layout, self.average_strategy(), meta)

    def infoset(self, key: str):
        """:class:`~src.infoset.InformationSet` view of one infoset (regrets, strategies)."""
        return self.table[key]
