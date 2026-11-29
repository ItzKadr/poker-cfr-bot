"""Solve Kuhn poker and Leduc Hold'em with vanilla CFR, CFR+ and Linear CFR.

Examples
--------
    python train.py                    # quick mode (~1-2 minutes on a laptop CPU)
    python train.py --mode full        # 100k iterations per game x variant (~10 minutes)
    python train.py --games leduc --variants cfr+ --leduc-iterations 20000 --no-mlflow

Outputs (``artifacts/``)
------------------------
    strategies/<game>_<variant>.json   average strategy {infoset key: {action: prob}}
    curves.csv                         exploitability / game value at each checkpoint
    summary.json                       final metrics, Kuhn equilibrium check, isomorphism benchmark
    plots/convergence_<game>.png       log-log exploitability curves (iterations, seconds, last iterate)

Everything is also logged to a local MLflow store (``mlflow.db`` + ``mlruns/``); an MLflow
failure never stops the pipeline.
"""

from __future__ import annotations

import os

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import argparse
import csv
import json
import logging
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from src.cfr import VARIANTS
from src.experiments import RunResult, curves_rows, isomorphism_benchmark, run_variant, variant_slug
from src.games import GAME_NAMES
from src.kuhn import KUHN_GAME_VALUE, kuhn_equilibrium_summary

ROOT = Path(__file__).resolve().parent
logger = logging.getLogger("train")

VARIANT_COLORS = {"vanilla": "#2a78d6", "cfr+": "#eb6834", "linear": "#1baf7a"}
VARIANT_LABELS = {"vanilla": "Vanilla CFR", "cfr+": "CFR+", "linear": "Linear CFR"}

MODES: dict[str, dict[str, tuple[int, int]]] = {
    # game: (iterations, evaluate every k iterations)
    "quick": {"kuhn": (10_000, 100), "leduc": (10_000, 100)},
    "full": {"kuhn": (100_000, 1_000), "leduc": (100_000, 1_000)},
}


@dataclass(frozen=True)
class TrainConfig:
    mode: str
    games: tuple[str, ...]
    variants: tuple[str, ...]
    iterations: dict[str, int]
    eval_every: dict[str, int]
    cfr_plus_delay: int
    out_dir: Path
    use_mlflow: bool
    run_isomorphism: bool
    experiment: str = "poker-cfr"
    isomorphism_iterations: dict[str, int] = field(
        default_factory=lambda: {"vectorized": 500, "reference": 12, "equivalence": 50}
    )


# ---------------------------------------------------------------------------------------------
# MLflow (fail-safe)
# ---------------------------------------------------------------------------------------------
class SafeMlflow:
    """Thin wrapper over :class:`mlflow.tracking.MlflowClient`; every call swallows errors."""

    def __init__(self, enabled: bool, root: Path, experiment: str) -> None:
        self.client: Any = None
        self.experiment_id: str | None = None
        if not enabled:
            return
        try:
            for name in ("mlflow", "alembic", "mlflow.store.db.utils"):
                logging.getLogger(name).setLevel(logging.WARNING)
            from mlflow.tracking import MlflowClient

            self.client = MlflowClient(tracking_uri=f"sqlite:///{(root / 'mlflow.db').as_posix()}")
            exp = self.client.get_experiment_by_name(experiment)
            if exp is None:
                self.experiment_id = self.client.create_experiment(
                    experiment, artifact_location=(root / "mlruns").as_uri()
                )
            else:
                self.experiment_id = exp.experiment_id
            logger.info("MLflow tracking: sqlite:///%s (experiment %r)", (root / "mlflow.db").name, experiment)
        except Exception as exc:  # noqa: BLE001 - MLflow must never kill training
            logger.warning("MLflow disabled (%s: %s)", type(exc).__name__, exc)
            self.client = None

    def _safe(self, fn: Callable[[], Any]) -> Any:
        if self.client is None:
            return None
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001
            logger.warning("MLflow call failed (%s: %s)", type(exc).__name__, exc)
            return None

    def start_run(self, name: str, parent: str | None = None, params: dict[str, Any] | None = None) -> str | None:
        def _start() -> str:
            tags = {"mlflow.runName": name}
            if parent:
                tags["mlflow.parentRunId"] = parent
            run = self.client.create_run(self.experiment_id, tags=tags)
            run_id = run.info.run_id
            if params:
                from mlflow.entities import Param

                self.client.log_batch(run_id, params=[Param(k, str(v)) for k, v in params.items()])
            return run_id

        return self._safe(_start)

    def log_metrics(self, run_id: str | None, metrics: dict[str, float], step: int = 0) -> None:
        if run_id is None:
            return
        from_ts = int(time.time() * 1000)

        def _log() -> None:
            from mlflow.entities import Metric

            batch = [Metric(k, float(v), from_ts, step) for k, v in metrics.items() if np.isfinite(v)]
            self.client.log_batch(run_id, metrics=batch)

        self._safe(_log)

    def log_series(self, run_id: str | None, series: dict[str, list[tuple[int, float]]]) -> None:
        """Log metric curves (``key -> [(step, value)]``) in chunks of <= 1000 entries."""
        if run_id is None:
            return

        def _log() -> None:
            from mlflow.entities import Metric

            ts = int(time.time() * 1000)
            metrics = [Metric(k, float(v), ts, int(s)) for k, pts in series.items() for s, v in pts if np.isfinite(v)]
            for i in range(0, len(metrics), 1000):
                self.client.log_batch(run_id, metrics=metrics[i : i + 1000])

        self._safe(_log)

    def log_artifacts(self, run_id: str | None, local_dir: Path) -> None:
        if run_id is not None:
            self._safe(lambda: self.client.log_artifacts(run_id, str(local_dir)))

    def end_run(self, run_id: str | None, status: str = "FINISHED") -> None:
        if run_id is not None:
            self._safe(lambda: self.client.set_terminated(run_id, status=status))


# ---------------------------------------------------------------------------------------------
# Outputs
# ---------------------------------------------------------------------------------------------
def write_curves(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_convergence(results: Sequence[RunResult], game: str, path: Path) -> None:
    """Three small multiples sharing the y scale: average strategy vs iterations, vs solve time,
    and the last iterate (current strategy) vs iterations. Log-log axes, mbb/hand."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = [r for r in results if r.game == game]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    panels = [
        ("iteration", "exploitability_mbb", "Average strategy", "Iterations"),
        ("solve_seconds", "exploitability_mbb", "Average strategy vs wall-clock", "Solve time [s]"),
        ("iteration", "current_exploitability", "Current strategy (last iterate)", "Iterations"),
    ]
    for ax, (xkey, ykey, title, xlabel) in zip(axes, panels):
        for res in runs:
            xs = np.array([getattr(p, xkey) for p in res.points], dtype=float)
            ys = np.array([getattr(p, ykey) for p in res.points], dtype=float)
            if ykey == "current_exploitability":
                ys = 1000.0 * ys
            ok = (xs > 0) & (ys > 0)
            ax.plot(xs[ok], ys[ok], color=VARIANT_COLORS[res.variant], lw=2, label=VARIANT_LABELS[res.variant])
            if ok.any():
                ax.annotate(
                    f"{ys[ok][-1]:.3g}",
                    (xs[ok][-1], ys[ok][-1]),
                    textcoords="offset points",
                    xytext=(4, 0),
                    fontsize=8,
                    color="#52514e",
                    va="center",
                )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(title, fontsize=11, color="#0b0b0b")
        ax.set_xlabel(xlabel, color="#52514e")
        ax.grid(True, which="major", color="#e1e0d9", lw=0.8)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        for spine in ("left", "bottom"):
            ax.spines[spine].set_color("#c3c2b7")
        ax.tick_params(colors="#52514e", labelsize=9)
    axes[0].set_ylabel("Exploitability [mbb/hand]", color="#52514e")
    axes[0].legend(frameon=False, fontsize=9)
    name = {"kuhn": "Kuhn poker", "leduc": "Leduc Hold'em"}[game]
    fig.suptitle(f"{name}: exploitability of CFR variants (lower is better)", fontsize=12, color="#0b0b0b")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, facecolor="#fcfcfb")
    plt.close(fig)


def print_summary(results: Sequence[RunResult], iso: dict[str, Any] | None, kuhn_eq: dict[str, Any]) -> None:
    """ASCII-only console summary (safe on cp1251 consoles)."""
    lines = [
        "",
        f"{'game':<7}{'variant':<9}{'iters':>8}{'expl [chips]':>14}{'expl [mbb/h]':>14}{'value P1':>11}{'time [s]':>10}",
        "-" * 73,
    ]
    for r in results:
        rep = r.report
        lines.append(
            f"{r.game:<7}{r.variant:<9}{r.iterations:>8}{rep.exploitability:>14.3e}{rep.mbb_per_hand:>14.4f}"
            f"{rep.game_value:>+11.5f}{r.solve_seconds:>10.2f}"
        )
    for variant, eq in kuhn_eq.items():
        lines.append(
            f"Kuhn {variant:<8} alpha=P(bet|J)={eq['alpha']:.4f}  P(bet|K)={eq['bet_K']:.4f}  "
            f"3*alpha={eq['three_alpha']:.4f}  P(bet|Q)={eq['bet_Q']:.4f}"
        )
    if iso:
        lines.append(
            f"Leduc isomorphism: deals {iso['unfolded_deals']} -> {iso['folded_deals']}; vectorised "
            f"{iso['vectorized_ms_unfolded']:.2f} -> {iso['vectorized_ms_folded']:.2f} ms/it (x{iso['vectorized_speedup']:.2f}); "
            f"scalar {iso['reference_ms_unfolded']:.1f} -> {iso['reference_ms_folded']:.1f} ms/it (x{iso['reference_speedup']:.2f}); "
            f"|value diff|={abs(iso['value_folded'] - iso['value_unfolded']):.1e}"
        )
    print("\n".join(lines))


# ---------------------------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------------------------
def run(config: TrainConfig) -> dict[str, Any]:
    out = config.out_dir
    (out / "strategies").mkdir(parents=True, exist_ok=True)
    (out / "plots").mkdir(parents=True, exist_ok=True)
    tracker = SafeMlflow(config.use_mlflow, ROOT, config.experiment)
    parent = tracker.start_run(
        f"cfr-{config.mode}",
        params={
            "mode": config.mode,
            "games": ",".join(config.games),
            "variants": ",".join(config.variants),
            **{f"iterations_{g}": n for g, n in config.iterations.items()},
            **{f"eval_every_{g}": n for g, n in config.eval_every.items()},
            "cfr_plus_delay": config.cfr_plus_delay,
        },
    )
    started = time.perf_counter()
    status = "FAILED"
    try:
        results: list[RunResult] = []
        for game in config.games:
            for variant in config.variants:
                child = tracker.start_run(
                    f"{game}-{variant}",
                    parent=parent,
                    params={
                        "game": game,
                        "variant": variant,
                        "iterations": config.iterations[game],
                        "eval_every": config.eval_every[game],
                        "averaging_delay": config.cfr_plus_delay if variant == "cfr+" else 0,
                    },
                )
                res = run_variant(game, variant, config.iterations[game], config.eval_every[game], config.cfr_plus_delay)
                results.append(res)
                strategy_path = res.policy.save(out / "strategies" / f"{game}_{variant_slug(variant)}.json")
                tracker.log_series(
                    child,
                    {
                        "exploitability_mbb": [(p.iteration, p.exploitability_mbb) for p in res.points],
                        "exploitability_chips": [(p.iteration, p.exploitability) for p in res.points],
                        "current_exploitability_mbb": [(p.iteration, 1000 * p.current_exploitability) for p in res.points],
                        "game_value_p0": [(p.iteration, p.game_value) for p in res.points],
                    },
                )
                tracker.log_metrics(
                    child,
                    {
                        "final_exploitability_mbb": res.report.mbb_per_hand,
                        "final_exploitability_chips": res.report.exploitability,
                        "final_game_value_p0": res.report.game_value,
                        "solve_seconds": res.solve_seconds,
                        "iterations_per_second": res.iterations_per_second,
                    },
                    step=res.iterations,
                )
                if child is not None:
                    tracker._safe(lambda: tracker.client.log_artifact(child, str(strategy_path)))
                tracker.end_run(child)

        rows = curves_rows(results)
        write_curves(rows, out / "curves.csv")
        for game in config.games:
            plot_convergence(results, game, out / "plots" / f"convergence_{game}.png")

        kuhn_eq: dict[str, Any] = {}
        for res in results:
            if res.game == "kuhn":
                eq = kuhn_equilibrium_summary(res.policy.strategy)
                kuhn_eq[res.variant] = {**eq, "bet_K_minus_3alpha": eq["bet_K"] - eq["three_alpha"]}

        iso: dict[str, Any] | None = None
        if config.run_isomorphism and "leduc" in config.games:
            iso = isomorphism_benchmark(
                vectorized_iterations=config.isomorphism_iterations["vectorized"],
                reference_iterations=config.isomorphism_iterations["reference"],
                equivalence_iterations=config.isomorphism_iterations["equivalence"],
            ).to_dict()

        summary = {
            "config": {**asdict(config), "out_dir": str(config.out_dir)},
            "results": [r.summary() for r in results],
            "kuhn_equilibrium": kuhn_eq,
            "kuhn_reference_game_value": KUHN_GAME_VALUE,
            "isomorphism": iso,
            "total_seconds": time.perf_counter() - started,
        }
        with open(out / "summary.json", "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)

        flat: dict[str, float] = {}
        for r in results:
            flat[f"{r.game}_{variant_slug(r.variant)}_exploitability_mbb"] = r.report.mbb_per_hand
            flat[f"{r.game}_{variant_slug(r.variant)}_game_value"] = r.report.game_value
        for variant, eq in kuhn_eq.items():
            flat[f"kuhn_{variant_slug(variant)}_alpha"] = eq["alpha"]
            flat[f"kuhn_{variant_slug(variant)}_bet_K_minus_3alpha"] = eq["bet_K_minus_3alpha"]
        if iso:
            for key in ("vectorized_speedup", "reference_speedup", "vectorized_ms_folded", "reference_ms_folded"):
                flat[f"isomorphism_{key}"] = float(iso[key])
        tracker.log_metrics(parent, flat)
        tracker.log_artifacts(parent, out)
        print_summary(results, iso, kuhn_eq)
        status = "FINISHED"
        logger.info("done in %.1fs; artifacts in %s", time.perf_counter() - started, out)
        return summary
    finally:
        tracker.end_run(parent, status=status)


def parse_args(argv: Sequence[str] | None = None) -> TrainConfig:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=sorted(MODES), default="quick", help="iteration budget preset")
    parser.add_argument("--quick", action="store_const", const="quick", dest="mode", help="alias of --mode quick")
    parser.add_argument("--full", action="store_const", const="full", dest="mode", help="alias of --mode full")
    parser.add_argument("--games", nargs="+", choices=GAME_NAMES, default=list(GAME_NAMES))
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument("--kuhn-iterations", type=int, default=None)
    parser.add_argument("--leduc-iterations", type=int, default=None)
    parser.add_argument("--eval-every", type=int, default=None, help="record exploitability every k iterations")
    parser.add_argument("--cfr-plus-delay", type=int, default=10, help="CFR+ averaging delay d")
    parser.add_argument("--out", type=Path, default=ROOT / "artifacts")
    parser.add_argument("--no-mlflow", action="store_true")
    parser.add_argument("--skip-isomorphism", action="store_true", help="skip the folded/unfolded benchmark")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args(argv)

    logging.basicConfig(level=args.log_level.upper(), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    preset = MODES[args.mode]
    iterations = {g: preset[g][0] for g in GAME_NAMES}
    every = {g: preset[g][1] for g in GAME_NAMES}
    if args.kuhn_iterations:
        iterations["kuhn"] = args.kuhn_iterations
    if args.leduc_iterations:
        iterations["leduc"] = args.leduc_iterations
    if args.eval_every:
        every = {g: args.eval_every for g in GAME_NAMES}
    return TrainConfig(
        mode=args.mode,
        games=tuple(args.games),
        variants=tuple(args.variants),
        iterations=iterations,
        eval_every=every,
        cfr_plus_delay=args.cfr_plus_delay,
        out_dir=args.out.resolve(),
        use_mlflow=not args.no_mlflow,
        run_isomorphism=not args.skip_isomorphism,
    )


def main(argv: Sequence[str] | None = None) -> int:
    config = parse_args(argv)
    run(config)
    return 0


if __name__ == "__main__":
    sys.exit(main())
