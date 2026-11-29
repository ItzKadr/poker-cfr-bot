"""Serialisable strategy (``{infoset key: {action: probability}}``) with sampling for the bot."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .infoset import InfosetLayout

__all__ = ["Policy"]


@dataclass
class Policy:
    """A behavioural strategy profile for both players of one game.

    Because information-set keys are rank-based, the same policy can be evaluated on the folded
    and the unfolded Leduc tree (see :meth:`to_table`).
    """

    game: str
    strategy: dict[str, dict[str, float]]
    meta: dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------ construction
    @classmethod
    def from_table(
        cls, game: str, layout: InfosetLayout, table: np.ndarray, meta: dict[str, Any] | None = None
    ) -> "Policy":
        """Build from an ``(N, A)`` strategy matrix aligned with ``layout``."""
        strategy: dict[str, dict[str, float]] = {}
        for i, key in enumerate(layout.keys):
            cols = layout.legal_columns(i)
            strategy[key] = {layout.alphabet[c]: float(table[i, c]) for c in cols}
        return cls(game=game, strategy=strategy, meta=dict(meta or {}))

    def to_table(self, layout: InfosetLayout) -> np.ndarray:
        """``(N, A)`` matrix aligned with ``layout``; infosets missing from the policy are uniform."""
        table = layout.uniform_strategy()
        col = {a: i for i, a in enumerate(layout.alphabet)}
        for i, key in enumerate(layout.keys):
            probs = self.strategy.get(key)
            if probs is None:
                continue
            row = np.zeros(layout.num_actions)
            for action, p in probs.items():
                row[col[action]] = p
            total = row.sum()
            if total > 0:
                table[i] = row / total
        return table

    # ------------------------------------------------------------------ queries
    def __contains__(self, key: object) -> bool:
        return key in self.strategy

    def __len__(self) -> int:
        return len(self.strategy)

    def action_probs(self, key: str, legal_actions: Sequence[str] | None = None) -> dict[str, float]:
        """Probabilities at ``key``; falls back to uniform over ``legal_actions`` if unknown."""
        probs = self.strategy.get(key)
        if probs is None:
            if not legal_actions:
                raise KeyError(f"unknown information set {key!r}")
            return {a: 1.0 / len(legal_actions) for a in legal_actions}
        if legal_actions is not None:
            probs = {a: probs.get(a, 0.0) for a in legal_actions}
        total = sum(probs.values())
        if total <= 0:
            return {a: 1.0 / len(probs) for a in probs}
        return {a: p / total for a, p in probs.items()}

    def sample(self, key: str, rng: np.random.Generator, legal_actions: Sequence[str] | None = None) -> str:
        """Draw an action at ``key`` according to the mixed strategy."""
        probs = self.action_probs(key, legal_actions)
        actions = list(probs)
        weights = np.array([probs[a] for a in actions], dtype=np.float64)
        return actions[int(rng.choice(len(actions), p=weights / weights.sum()))]

    # ------------------------------------------------------------------ io
    def to_dict(self) -> dict[str, Any]:
        return {"game": self.game, "meta": self.meta, "strategy": self.strategy}

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, indent=1, sort_keys=False)
        return path

    @classmethod
    def load(cls, path: str | Path) -> "Policy":
        with open(Path(path), "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return cls(game=data["game"], strategy=data["strategy"], meta=data.get("meta", {}))
