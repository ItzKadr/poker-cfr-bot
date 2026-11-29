r"""Heads-up play against the CFR bot: dealing, bot moves, payoffs and Bayesian beliefs.

Bayesian belief over the opponent's hand
----------------------------------------
The bot assumes its opponent plays the equilibrium (average) strategy :math:`\bar\sigma`.
After observing the public history :math:`h`, the posterior over the opponent's rank ``r`` is::

    P(r | h, own card, board)  ∝  P(r | own card, board)  *  prod_{opponent moves (h', a) in h} sigma(I_r(h'), a)

The prior counts the remaining cards of rank ``r`` (card removal: our own card and the
visible board are not in the opponent's hand). The likelihood is the opponent's reach
probability - exactly the ``pi_{-i}`` that appears in counterfactual values.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .game import PokerGame
from .policy import Policy

__all__ = [
    "SUIT_SYMBOLS",
    "HandState",
    "Belief",
    "new_hand",
    "card_label",
    "is_bot_turn",
    "player_key",
    "apply_action",
    "bot_move",
    "advance_bot",
    "payoff_for",
    "belief_over_hand",
]

SUIT_SYMBOLS: tuple[str, ...] = ("♠", "♥")  # spade, heart (UI only)


@dataclass
class HandState:
    """One hand of the arena. ``cards`` are concrete card ids ``(seat 0, seat 1[, board])``."""

    cards: tuple[int, ...]
    human_seat: int
    history: str = ""
    bot_actions: list[str] = field(default_factory=list)

    @property
    def bot_seat(self) -> int:
        return 1 - self.human_seat

    def ranks(self, game: PokerGame) -> tuple[int, ...]:
        return tuple(game.card_rank(c) for c in self.cards)


@dataclass(frozen=True)
class Belief:
    """Posterior over the opponent's private rank."""

    probs: dict[str, float]
    prior: dict[str, float]
    consistent: bool  # False if the observed actions had zero probability under the model


def new_hand(game: PokerGame, rng: np.random.Generator, human_seat: int) -> HandState:
    return HandState(cards=game.deal_random(rng), human_seat=human_seat)


def card_label(game: PokerGame, card: int) -> str:
    """``"K"`` for Kuhn, ``"K♠"`` style labels for multi-suit games."""
    rank = game.rank_names[game.card_rank(card)]
    if game.suits_per_rank == 1:
        return rank
    return rank + SUIT_SYMBOLS[game.card_suit(card) % len(SUIT_SYMBOLS)]


def is_bot_turn(game: PokerGame, hand: HandState) -> bool:
    return not game.is_terminal(hand.history) and game.current_player(hand.history) == hand.bot_seat


def player_key(game: PokerGame, hand: HandState, seat: int) -> str:
    """Information-set key of ``seat`` at the current history."""
    return game.infoset_key(hand.history, hand.ranks(game), seat)


def apply_action(game: PokerGame, hand: HandState, action: str) -> None:
    hand.history = game.next_history(hand.history, action)


def bot_move(game: PokerGame, policy: Policy, hand: HandState, rng: np.random.Generator) -> str:
    """Sample and apply the bot's action from its mixed strategy at its information set."""
    key = player_key(game, hand, hand.bot_seat)
    action = policy.sample(key, rng, game.legal_actions(hand.history))
    hand.bot_actions.append(action)
    apply_action(game, hand, action)
    return action


def advance_bot(game: PokerGame, policy: Policy, hand: HandState, rng: np.random.Generator) -> list[str]:
    """Let the bot act until it is the human's turn or the hand is over."""
    taken: list[str] = []
    while is_bot_turn(game, hand):
        taken.append(bot_move(game, policy, hand, rng))
    return taken


def payoff_for(game: PokerGame, hand: HandState, seat: int) -> float:
    """Chips won by ``seat`` at the end of the hand."""
    if not game.is_terminal(hand.history):
        raise ValueError("hand is not finished")
    u0 = game.utility(hand.history, hand.ranks(game))
    return u0 if seat == 0 else -u0


def belief_over_hand(
    game: PokerGame,
    policy: Policy,
    history: str,
    observer: int,
    observer_rank: int,
    board_rank: int | None = None,
) -> Belief:
    """Posterior over the private rank of ``1 - observer`` given the public ``history``.

    ``board_rank`` must be given once the board is visible (Leduc round 2).
    """
    target = 1 - observer
    names = game.rank_names
    counts = np.full(game.num_ranks, float(game.suits_per_rank))
    counts[observer_rank] -= 1
    board_known = game.has_board and game.board_visible(history)
    if board_known:
        if board_rank is None:
            raise ValueError("board_rank is required once the board is visible")
        counts[board_rank] -= 1
    counts = np.maximum(counts, 0.0)
    prior = counts / counts.sum()

    likelihood = np.ones(game.num_ranks)
    for rank in range(game.num_ranks):
        if counts[rank] == 0:
            likelihood[rank] = 0.0
            continue
        ranks = [0, 0, board_rank if board_rank is not None else 0][: game.cards_dealt]
        ranks[observer] = observer_rank
        ranks[target] = rank
        prefix = ""
        for ch in history:
            if ch != "/" and game.current_player(prefix) == target:
                key = game.infoset_key(prefix, tuple(ranks), target)
                likelihood[rank] *= policy.action_probs(key, game.legal_actions(prefix)).get(ch, 0.0)
            prefix += ch

    posterior = prior * likelihood
    consistent = posterior.sum() > 0
    posterior = posterior / posterior.sum() if consistent else prior
    return Belief(
        probs={names[r]: float(posterior[r]) for r in range(game.num_ranks)},
        prior={names[r]: float(prior[r]) for r in range(game.num_ranks)},
        consistent=bool(consistent),
    )
