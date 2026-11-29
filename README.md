# Imperfect-Information Poker Solver: CFR, CFR+, Linear CFR

A from-scratch solver for two classic imperfect-information benchmarks, **Kuhn poker** and **Leduc Hold'em**,
implementing **vanilla CFR**, **CFR+** and **Linear CFR** with **exact exploitability** (best response by dynamic
programming over information sets). The game tree is compiled once and every CFR traversal is vectorised over
chance outcomes with NumPy. Leduc's 120 card permutations are folded into **24 suit-isomorphic deals** with exact
weights, and a textbook scalar CFR is kept as a reference that the fast solver must match. A Streamlit **Arena**
lets you play heads-up against the bot, with an **X-Ray** mode that shows its mixed strategy and its Bayesian
belief over your hand. Runs are tracked in MLflow, the app ships with a Docker image, and pytest checks the math
(game value -1/18, the alpha / 3*alpha bluff ratio, best response vs brute force).

## Key results

Produced by `python train.py` (quick mode: **10,000 iterations** per game x variant, exploitability evaluated
every 100 iterations, CFR+ averaging delay d = 10). Quality metrics are deterministic. Wall-clock times come from an
i7-12700H shared with other jobs, so treat them as indicative only.

| Game | Variant | Exploitability [mbb/hand] | Exploitability [chips/hand] | Game value for P1 [chips] | Solve time [s] |
|---|---|---:|---:|---:|---:|
| Kuhn | Vanilla CFR | 2.318 | 2.318e-03 | -0.05555 | 1.8 |
| Kuhn | CFR+ | 0.009592 | 9.592e-06 | -0.05556 | 2.8 |
| Kuhn | Linear CFR | 0.008611 | 8.611e-06 | -0.05556 | 3.2 |
| Leduc | Vanilla CFR | 10.14 | 1.014e-02 | -0.08779 | 15.5 |
| Leduc | CFR+ | 0.00684 | 6.840e-06 | -0.08561 | 24.8 |
| Leduc | Linear CFR | 1.204 | 1.204e-03 | -0.08562 | 22.5 |

* **Kuhn equilibrium structure (CFR+):** alpha = P(bet | J) = 0.2226, P(bet | K) = 0.6678 vs 3*alpha = 0.6678,
  P(bet | Q) = 0.0000; player 2 bluffs J after a check with 0.3333 and calls Q vs a bet with 0.3334
  (theory: 1/3, 1/3). Game value -0.05556 vs theory -1/18 = -0.05556.
* **Leduc game value:** -0.08561 chips/hand for the first player (CFR+, exploitability 0.0068 mbb/hand).
* **Suit isomorphism (Leduc):** 120 -> 24 deals. Scalar textbook CFR: 238.7 -> 63.2 ms/iteration
  (**x3.78**; below the ideal 5x because the per-iteration update of all 288 infosets does not shrink with folding). Vectorised CFR: 2.43 -> 2.09 ms/iteration (x1.16): per-node Python overhead
  dominates, not vector length. Vectorised vs scalar on folded Leduc: **x30**. Equivalence: max strategy difference after
  50 iterations 5.8e-13; |value folded - unfolded| = 0.0e+00.
* **CFR+ and Linear CFR beat vanilla at equal iterations** on both games. On Leduc at 10k iterations CFR+ is
  1,483x and Linear CFR 8.4x less exploitable than vanilla.

![Leduc convergence](docs/convergence_leduc.png)
![Kuhn convergence](docs/convergence_kuhn.png)

## Architecture

```mermaid
flowchart LR
    K["kuhn.py<br/>3 cards, 12 infosets"] --> G["games.py<br/>make_game"]
    L["leduc.py<br/>24 canonical deals"] --> G
    G --> T["tree.py · GameTree<br/>per-deal infoset ids,<br/>aggregation matrices, payoffs"]
    I["infoset.py<br/>RM / RM+ tables"] --> S
    T --> S["cfr.py · CFRSolver<br/>vanilla / CFR+ / Linear"]
    S --> E["cfr.py · best_response<br/>exploitability, game value"]
    S --> P["policy.py · Policy JSON"]
    R["reference.py<br/>textbook scalar CFR"] -. "tests: identical strategies" .-> S
    E --> X["experiments.py"]
    P --> X
    X --> TR["train.py<br/>MLflow + artifacts/"]
    TR --> APP["app.py · Streamlit"]
    P --> AR["arena.py<br/>bot moves, Bayesian belief"]
    AR --> APP
```

## Method

**Information sets.** A history $h$ fixes all cards and actions. An information set $I$ groups the histories a
player cannot distinguish (same own card, same board, same betting). Strategies $\sigma(I,a)$ are defined per
information set.

**Counterfactual regret (Zinkevich et al., 2007).** With reach probabilities $\pi^\sigma(h)=\pi_1(h)\pi_2(h)\pi_c(h)$:

$$v_i(I)=\sum_{h\in I}\pi_{-i}(h)\,\pi_c(h)\,u_i(h),\qquad r^t(I,a)=v_i(I\to a)-v_i(I).$$

**Regret Matching** turns cumulative regret into the next strategy:
$\sigma^{T+1}(I,a)=R^{T,+}(I,a)/\sum_b R^{T,+}(I,b)$ (uniform if all $R\le 0$). For example, regrets $[10,-5,5]$ give $[2/3,0,1/3]$.
The **average strategy** $\bar\sigma^T(I,a)\propto\sum_t w_t\,\pi_i^{\sigma^t}(I)\,\sigma^t(I,a)$ converges to a Nash equilibrium.

| Variant | Cumulative regret | Average weight $w_t$ | Updates |
|---|---|---|---|
| Vanilla CFR | $R \mathrel{+}= r^t$ | $1$ | simultaneous |
| CFR+ (Tammelin 2014; Tammelin et al. 2015) | $R=\max(R+r^t,0)$ (RM+) | $\max(t-d,0)$ | alternating |
| Linear CFR (Brown & Sandholm 2019) | $R \mathrel{+}= t\,r^t$ | $t$ | alternating |

**Exact best response and exploitability.** For responder $i$ the solver walks the tree bottom-up, carrying the
weight $\pi_c\pi_{-i}$ per deal. At the responder's nodes it sums the weighted action values over all histories of each
information set and picks one arg-max action **per information set**, so the response cannot peek at hidden cards.
This is checked against brute force over all 64 pure strategies in Kuhn.

$$\mathrm{NashConv}(\sigma)=\max_{\sigma_1'}u_1(\sigma_1',\sigma_2)+\max_{\sigma_2'}u_2(\sigma_1,\sigma_2'),\qquad
\text{exploitability}=\tfrac12\mathrm{NashConv}\ \ [\text{chips/hand}],$$

and mbb/hand $=1000\cdot$ exploitability / big blind, with big blind = ante = 1 chip. Uniform play in Kuhn has
exploitability $11/24\approx 0.458$ chips/hand (asserted in the tests).

**Kuhn bluff ratio (indifference).** Player 2 holding Q facing a bet must be indifferent between calling and folding.
If player 1 bets J with probability $\alpha$ and K with probability $\beta$, then
$\frac{2\alpha-2\beta}{\alpha+\beta}=-1\Rightarrow\beta=3\alpha$, with $\alpha\in[0,1/3]$, and Q never bets.

**Suit isomorphism.** Payoffs depend only on ranks, so ordered deals with equal rank triples are merged:
$P(r_1,r_2,r_b)=\prod_r P(2,k_r)/120$, with $P(n,k)=n!/(n-k)!$ and $k_r$ the multiplicity of rank $r$. For example
$(J,Q,K)\mapsto 8/120$ and $(J,J,Q)\mapsto 4/120$. That gives 24 outcomes summing to 1. Infoset keys are rank based, so both
trees have the same 288 information sets and identical per-infoset regret sums.

**Vectorised traversal.** The betting tree does not depend on the cards. Each node therefore stores, per deal $d$,
the acting player's infoset id, plus a 0/1 matrix $M\in\{0,1\}^{U\times D}$ that sums per-deal quantities into
per-infoset totals: $r(I,\cdot)=M\,[\pi_c\pi_{-i}(v(ha)-v(h))]$. One CFR traversal visits the 85 Leduc betting nodes
once, instead of once per deal.

**Bayesian belief (X-Ray).** $P(r\mid h)\propto P(r\mid \text{own card, board})\prod_{(h',a)}\bar\sigma(I_r(h'),a)$:
the prior uses card removal, and the likelihood is the opponent's reach probability under the equilibrium.

## Repository layout

```
poker-cfr-bot/
  src/
    infoset.py      Regret Matching / RM+, InformationSet, InfosetLayout, InfosetTable
    game.py         PokerGame interface, Deal
    kuhn.py         Kuhn rules, kuhn_equilibrium_summary
    leduc.py        Leduc rules, canonical_deals (suit isomorphism), hand_strength
    games.py        make_game factory
    tree.py         GameTree compiled over deals (cached via get_tree)
    cfr.py          CFRSolver (vanilla / cfr+ / linear), best_response, exploitability, expected_value
    reference.py    textbook scalar CFR (validation + isomorphism benchmark)
    policy.py       Policy (JSON), action sampling for the bot
    arena.py        heads-up play helpers, belief_over_hand
    experiments.py  run_variant / run_benchmark / isomorphism_benchmark
  tests/            test_infoset, test_games, test_cfr, test_isomorphism, test_arena, test_app_smoke
  docs/             convergence plots copied from a train.py quick run
  train.py          CLI pipeline -> MLflow + artifacts/
  app.py            Streamlit dashboard
  Dockerfile  .dockerignore  requirements.txt  pytest.ini  TUTORIAL_RU.md
```

`train.py` writes `artifacts/strategies/<game>_<variant>.json`, `artifacts/curves.csv`, `artifacts/summary.json`
and `artifacts/plots/convergence_<game>.png`. It also logs to MLflow (`mlflow.db` + `mlruns/`).

## Quickstart

```bash
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

python train.py                   # quick mode, ~1-2 min on a laptop CPU
python train.py --mode full       # 100k iterations per game x variant (~10 min)
streamlit run app.py              # http://localhost:8501 (works before train.py too)
pytest                            # ~20-30 s, includes Streamlit smoke tests
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Useful flags: `--games leduc`, `--variants cfr+ linear`, `--leduc-iterations 50000`, `--eval-every 500`,
`--cfr-plus-delay 0`, `--no-mlflow`, `--skip-isomorphism`.

### Dashboard

* **Arena:** play Kuhn or Leduc against the bot. Seats can alternate. A chip tracker keeps the cumulative result
  and a 95% confidence interval in `st.session_state`.
* **X-Ray mode:** reveals the bot's card, the mixed strategy it sampled from at its last information set, how it
  would answer each of your options, its Bayesian belief over your card (prior vs posterior), and the equilibrium
  ("coach") action frequencies in your spot.
* **Strategy explorer:** a filterable table of all information sets. For Kuhn there is a heatmap and a
  solver-vs-theory table (alpha, 3*alpha, alpha + 1/3, 1/3). For Leduc there is a per-spot heatmap by private card x board.
* **Convergence benchmark:** log-log exploitability against iterations or solve time, for the average or the current
  strategy. It reads `artifacts/curves.csv`, or computes small runs on the fly, and can rerun live.

## Docker

```bash
docker build -t poker-cfr-bot .
docker run --rm -p 8501:8501 poker-cfr-bot          # http://localhost:8501

# optional: bake train.py --quick artifacts into the image
docker build -t poker-cfr-bot --build-arg PRETRAIN=true .
```

The image is based on `python:3.12-slim` and runs as a non-root user. It exposes 8501 and has a `HEALTHCHECK` on
Streamlit's `/_stcore/health` endpoint. Generated outputs are excluded from the build context (`.dockerignore`).

## Design decisions & trade-offs

* **Vectorise over deals, not over private hands.** Because the betting tree is card-independent, one traversal per
  iteration handles all deals as NumPy vectors. A public-tree / range-vector formulation (as in DeepStack) would scale
  better, but it is more complex. Here Leduc already runs at about 1-3 ms per iteration.
* **Structure-of-arrays storage.** Regrets and strategy sums are `(N, A)` matrices, so regret matching for all 288
  infosets is a single operation. `InformationSet` is a thin view onto one row and gives a readable per-infoset API.
* **Flat indices + `np.take`.** The tiny arrays make NumPy call overhead dominant. Precomputed flat indices are about 5x
  faster than 2-D fancy indexing.
* **Buffered per-infoset updates.** Instantaneous regret is summed over all histories of $I$ before RM+ clipping,
  which is exactly CFR's definition. The scalar reference does the same and must match to 1e-10.
* **Exact evaluation.** Best response is a full DP, about 1 ms on Leduc, so there is no sampling noise in the curves.
* **Fail-safe MLflow.** Logging goes through `MlflowClient` with nested runs via parent tags. Every call is guarded,
  so `artifacts/` is always written.
* **Robust timings.** Benchmarks take the best of interleaved blocks, because the machine is shared.
* **CFR+ delay d = 10.** It was slightly better than d = 0 at every checkpoint in our runs. The cost is that the
  average strategy stays uniform for t <= d, which shows as a flat start of the CFR+ curve.

## Limitations

* Only Kuhn and Leduc are supported. This is full-width tabular CFR with no sampling (MCCFR) and no abstraction or
  function approximation (Deep CFR), so it would not scale to Texas Hold'em as is.
* The bot plays the equilibrium and does not exploit weak opponents. Against an equilibrium you can at best break
  even over both seats.
* Regret matching is discontinuous at zero regret. As a result, folded and unfolded runs agree to about 1e-12 only for
  roughly the first 50-100 iterations, after which float round-off makes the iterates drift apart. Both still converge,
  and the same policy evaluates identically on both trees.
* Wall-clock numbers depend on machine load. The isomorphism speed-up of the vectorised solver is small by design
  (overhead-bound).

## References

* H. W. Kuhn. *A simplified two-person poker.* Contributions to the Theory of Games I, 1950.
* F. Southey et al. *Bayes' Bluff: Opponent Modelling in Poker.* UAI 2005 (introduces Leduc Hold'em).
* S. Hart, A. Mas-Colell. *A simple adaptive procedure leading to correlated equilibrium.* Econometrica, 2000.
* M. Zinkevich, M. Johanson, M. Bowling, C. Piccione. *Regret Minimization in Games with Incomplete Information.* NeurIPS 2007.
* O. Tammelin. *Solving Large Imperfect Information Games Using CFR+.* arXiv:1407.5042, 2014.
* O. Tammelin, N. Burch, M. Johanson, M. Bowling. *Solving Heads-up Limit Texas Hold'em.* IJCAI 2015.
* N. Brown, T. Sandholm. *Solving Imperfect-Information Games via Discounted Regret Minimization.* AAAI 2019.
* T. Neller, M. Lanctot. *An Introduction to Counterfactual Regret Minimization.* 2013.
