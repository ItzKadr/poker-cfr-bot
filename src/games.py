"""Game registry: build a game engine from its name."""

from __future__ import annotations

from .game import PokerGame
from .kuhn import KuhnPoker
from .leduc import LeducHoldem

__all__ = ["GAME_NAMES", "make_game"]

GAME_NAMES: tuple[str, ...] = ("kuhn", "leduc")


def make_game(name: str, fold_suits: bool = True) -> PokerGame:
    """Return a fresh engine for ``"kuhn"`` or ``"leduc"`` (``fold_suits`` only affects Leduc)."""
    key = name.lower()
    if key == "kuhn":
        return KuhnPoker()
    if key == "leduc":
        return LeducHoldem(fold_suits=fold_suits)
    raise ValueError(f"unknown game {name!r}; expected one of {GAME_NAMES}")
