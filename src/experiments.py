"""Experiments shared by ``train.py`` and the Streamlit app.

* :func:`run_variant` / :func:`run_benchmark` - solve a game with CFR variants and record
  exploitability curves.
* :func:`isomorphism_benchmark` - compare the folded (24 rank deals) and unfolded (120 card
  permutations) Leduc trees: equality of results and wall-clock speed-up, for both the
  vectorised and the textbook scalar solver.
"""

from __future__ import annotations

import logging
import time
from dataclasses import asdict, dataclass
from typing import Callable, Iterable

import numpy as np

from .cfr import (
    VARIANTS,
    CFRConfig,
    CFRSolver,
    ConvergencePoint,
    ExploitabilityReport,
    Variant,
    checkpoint_schedule,
    evaluate_policy,
)
from .games import make_game
from .policy import Policy
from .reference import ReferenceCFR
from .tree import get_tree

__all__ = [
    "variant_slug",
    "RunResult",
    "run_variant",
    "run_benchmark",
    "curves_rows",
    "IsomorphismResult",
    "isomorphism_benchmark",
]

logger = logging.getLogger(__name__)


def variant_slug(variant: str) -> str:
    """File-name friendly variant name (``"cfr+"`` -> ``"cfr_plus"``)."""
    return variant.replace("+", "_plus")


@dataclass
class RunResult:
    """Outcome of solving one game with one CFR variant."""

    game: str
    variant: str
    iterations: int
    points: list[ConvergencePoint]
    policy: Policy
    report: ExploitabilityReport
    solve_seconds: float

    @property
    def iterations_per_second(self) -> float:
        return self.iterations / self.solve_seconds if self.solve_seconds > 0 else float("nan")

    def summary(self) -> dict[str, float | int | str]:
        return {
            "game": self.game,
            "variant": self.variant,
            "iterations": self.iterations,
            "exploitability_chips": self.report.exploitability,
            "exploitability_mbb": self.report.mbb_per_hand,
            "nash_conv": self.report.nash_conv,
            "game_value_p0": self.report.game_value,
            "br_value_p0": self.report.br_value_p0,
            "br_value_p1": self.report.br_value_p1,
            "solve_seconds": self.solve_seconds,
            "iterations_per_second": self.iterations_per_second,
        }


def run_variant(
    game: str,
    variant: Variant,
    iterations: int,
    every: int,
    averaging_delay: int = CFRConfig().averaging_delay,
    fold_suits: bool = True,
    callback: Callable[[ConvergencePoint], None] | None = None,
) -> RunResult:
    """Solve ``game`` with ``variant`` for ``iterations`` iterations, evaluating on a schedule."""
    tree = get_tree(game, fold_suits)
    solver = CFRSolver(tree, CFRConfig(variant=variant, averaging_delay=averaging_delay))
    points = solver.solve(iterations, checkpoint_schedule(iterations, every), callback)
    policy = solver.average_policy()
    report = evaluate_policy(tree, policy)
    logger.info(
        "%-6s %-8s it=%-7d expl=%.3e chips (%.4f mbb/hand) value=%+.5f time=%.1fs",
        game,
        variant,
        iterations,
        report.exploitability,
        report.mbb_per_hand,
        report.game_value,
        solver.solve_seconds,
    )
    return RunResult(game, variant, iterations, points, policy, report, solver.solve_seconds)


def run_benchmark(
    game: str,
    iterations: int,
    every: int,
    variants: Iterable[Variant] = VARIANTS,
    averaging_delay: int = CFRConfig().averaging_delay,
) -> list[RunResult]:
    """Run several variants on the same game with the same budget."""
    return [run_variant(game, v, iterations, every, averaging_delay) for v in variants]


def curves_rows(results: Iterable[RunResult]) -> list[dict[str, float | int | str]]:
    """Flatten convergence histories into rows (one per game x variant x checkpoint)."""
    rows: list[dict[str, float | int | str]] = []
    for res in results:
        for p in res.points:
            rows.append({"game": res.game, "variant": res.variant, **asdict(p)})
    return rows


@dataclass(frozen=True)
class IsomorphismResult:
    """Folded (24 deals) vs unfolded (120 deals) Leduc: equivalence and speed."""

    folded_deals: int
    unfolded_deals: int
    infosets: int
    variant: str
    vectorized_iterations: int
    vectorized_ms_folded: float
    vectorized_ms_unfolded: float
    reference_iterations: int
    reference_ms_folded: float
    reference_ms_unfolded: float
    equivalence_iterations: int
    max_strategy_diff: float
    value_folded: float
    value_unfolded: float
    exploitability_folded: float
    exploitability_unfolded: float

    @property
    def vectorized_speedup(self) -> float:
        return self.vectorized_ms_unfolded / self.vectorized_ms_folded

    @property
    def reference_speedup(self) -> float:
        return self.reference_ms_unfolded / self.reference_ms_folded

    @property
    def reference_vs_vectorized_speedup(self) -> float:
        return self.reference_ms_folded / self.vectorized_ms_folded

    def to_dict(self) -> dict[str, float | int | str]:
        out: dict[str, float | int | str] = asdict(self)
        out["vectorized_speedup"] = self.vectorized_speedup
        out["reference_speedup"] = self.reference_speedup
        out["reference_vs_vectorized_speedup"] = self.reference_vs_vectorized_speedup
        return out


def _paired_ms_per_iteration(
    step_a: Callable[[], None], step_b: Callable[[], None], iterations: int, repeats: int
) -> tuple[float, float]:
    """Best-of-``repeats`` milliseconds per iteration of two solvers, measured in interleaved
    blocks (after one warm-up step each) so background CPU load hits both alike."""
    step_a()
    step_b()
    per_block = max(1, iterations // repeats)
    best_a = best_b = float("inf")
    for _ in range(repeats):
        for step, which in ((step_a, "a"), (step_b, "b")):
            start = time.perf_counter()
            for _ in range(per_block):
                step()
            ms = 1000.0 * (time.perf_counter() - start) / per_block
            if which == "a":
                best_a = min(best_a, ms)
            else:
                best_b = min(best_b, ms)
    return best_a, best_b


def _max_policy_diff(a: Policy, b: Policy) -> float:
    return max(abs(a.strategy[k][x] - b.strategy[k][x]) for k in a.strategy for x in a.strategy[k])


def isomorphism_benchmark(
    vectorized_iterations: int = 200,
    reference_iterations: int = 5,
    equivalence_iterations: int = 50,
    variant: Variant = "cfr+",
) -> IsomorphismResult:
    """Measure the suit-isomorphism speed-up on Leduc and check that results are identical.

    Timings are best-of-k over interleaved blocks (like :mod:`timeit`), because wall-clock
    numbers on a shared machine are noisy; ``*_iterations`` is the total timed budget.

    Equivalence is checked twice: (1) training the folded and the unfolded tree for
    ``equivalence_iterations`` gives the same average strategy (up to float round-off), and
    (2) the same policy has the same game value / exploitability on both trees.
    """
    folded, unfolded = get_tree("leduc", True), get_tree("leduc", False)
    config = CFRConfig(variant=variant, averaging_delay=0)

    vec_f = CFRSolver(folded, config)
    vec_u = CFRSolver(unfolded, config)
    ms_vf, ms_vu = _paired_ms_per_iteration(vec_f.step, vec_u.step, vectorized_iterations, repeats=5)

    ref_f = ReferenceCFR(make_game("leduc", True), config)
    ref_u = ReferenceCFR(make_game("leduc", False), config)
    ms_rf, ms_ru = _paired_ms_per_iteration(ref_f.step, ref_u.step, reference_iterations, repeats=max(1, reference_iterations // 2))

    eq_f, eq_u = CFRSolver(folded, config), CFRSolver(unfolded, config)
    eq_f.solve(equivalence_iterations)
    eq_u.solve(equivalence_iterations)
    policy_f, policy_u = eq_f.average_policy(), eq_u.average_policy()
    rep_f, rep_u = evaluate_policy(folded, policy_f), evaluate_policy(unfolded, policy_f)

    result = IsomorphismResult(
        folded_deals=folded.num_deals,
        unfolded_deals=unfolded.num_deals,
        infosets=folded.num_infosets,
        variant=variant,
        vectorized_iterations=vectorized_iterations,
        vectorized_ms_folded=ms_vf,
        vectorized_ms_unfolded=ms_vu,
        reference_iterations=reference_iterations,
        reference_ms_folded=ms_rf,
        reference_ms_unfolded=ms_ru,
        equivalence_iterations=equivalence_iterations,
        max_strategy_diff=_max_policy_diff(policy_f, policy_u),
        value_folded=rep_f.game_value,
        value_unfolded=rep_u.game_value,
        exploitability_folded=rep_f.exploitability,
        exploitability_unfolded=rep_u.exploitability,
    )
    logger.info(
        "isomorphism: vectorised %.2f -> %.2f ms/it (x%.2f), scalar %.1f -> %.1f ms/it (x%.2f), max diff %.1e",
        ms_vu,
        ms_vf,
        result.vectorized_speedup,
        ms_ru,
        ms_rf,
        result.reference_speedup,
        result.max_strategy_diff,
    )
    if not np.isclose(rep_f.exploitability, rep_u.exploitability, atol=1e-10):
        logger.warning("folded/unfolded exploitability mismatch: %g vs %g", rep_f.exploitability, rep_u.exploitability)
    return result
