"""Imperfect-information poker solver: CFR, CFR+ and Linear CFR on Kuhn and Leduc poker.

Modules
-------
- :mod:`src.infoset`    information sets, Regret Matching / Regret Matching+ and accumulator tables
- :mod:`src.game`       shared two-player zero-sum poker game interface
- :mod:`src.kuhn`       Kuhn poker engine (3 cards, 12 information sets)
- :mod:`src.leduc`      Leduc Hold'em engine (6 cards, 288 information sets, suit isomorphism)
- :mod:`src.games`      game registry / factory
- :mod:`src.tree`       compiled game tree, vectorised over chance outcomes (deals)
- :mod:`src.cfr`        CFR / CFR+ / Linear CFR solver, best response, exploitability, game value
- :mod:`src.reference`  textbook scalar CFR (one recursion per deal) used for validation & benchmarks
- :mod:`src.policy`     serialisable average-strategy policy with action sampling for the bot
- :mod:`src.arena`      heads-up play helpers: dealing, bot moves, Bayesian belief over a hand
- :mod:`src.experiments` convergence / isomorphism benchmarks shared by ``train.py`` and ``app.py``
"""

__version__ = "1.0.0"
