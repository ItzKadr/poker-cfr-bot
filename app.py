"""Poker CFR Arena - play heads-up against a CFR bot, X-ray its reasoning, explore strategies
and compare the convergence of vanilla CFR, CFR+ and Linear CFR.

Run with ``streamlit run app.py``. Works before ``train.py`` was ever run: missing strategies
and curves are computed in memory (small iteration counts) and cached.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.arena import (
    HandState,
    advance_bot,
    apply_action,
    belief_over_hand,
    card_label,
    new_hand,
    payoff_for,
)
from src.cfr import VARIANTS, CFRConfig, CFRSolver, evaluate_policy
from src.experiments import curves_rows, run_benchmark, variant_slug
from src.game import PokerGame
from src.games import GAME_NAMES, make_game
from src.kuhn import KUHN_GAME_VALUE, kuhn_equilibrium_summary
from src.policy import Policy
from src.tree import get_tree

ROOT = Path(__file__).resolve().parent
ARTIFACTS = Path(os.environ.get("POKER_CFR_ARTIFACTS", str(ROOT / "artifacts")))

GAME_TITLES = {"kuhn": "Kuhn poker", "leduc": "Leduc Hold'em"}
VARIANT_LABELS = {"vanilla": "Vanilla CFR", "cfr+": "CFR+", "linear": "Linear CFR"}
VARIANT_COLORS = {"vanilla": "#2a78d6", "cfr+": "#eb6834", "linear": "#1baf7a"}  # fixed per entity
PRIOR_COLOR = "#898781"
BLUE_SCALE = [[0.0, "#cde2fb"], [0.25, "#86b6ef"], [0.5, "#3987e5"], [0.75, "#1c5cab"], [1.0, "#0d366b"]]
DEMO_ITERATIONS = {"kuhn": 3000, "leduc": 800}  # cold-start bot when no artifacts exist
LIVE_BENCH_ITERATIONS = {"kuhn": 1000, "leduc": 300}  # cold-start convergence demo
SEAT_MODES = ("Alternate seats", "Always P1 (acts first)", "Always P2")

st.set_page_config(page_title="Poker CFR Arena", page_icon=":spades:", layout="wide")

CARD_CSS = """
<style>
.pk-row {display:flex; gap:28px; align-items:flex-end; flex-wrap:wrap; margin:6px 0 10px 0;}
.pk-slot {display:flex; flex-direction:column; align-items:center; gap:4px; font-size:0.85rem; opacity:0.9;}
.pk-card {display:inline-flex; align-items:center; justify-content:center; width:58px; height:82px;
  border-radius:8px; background:#fcfcfb; color:#0b0b0b; border:1px solid rgba(11,11,11,0.18);
  font-size:1.6rem; font-weight:600; box-shadow:0 1px 2px rgba(0,0,0,0.12);}
.pk-card.red {color:#d03b3b;}
.pk-card.back {background:repeating-linear-gradient(45deg,#2a78d6,#2a78d6 6px,#256abf 6px,#256abf 12px);
  color:transparent;}
.pk-card.none {background:transparent; border:1px dashed rgba(127,127,127,0.5); box-shadow:none; color:transparent;}
</style>
"""


# ---------------------------------------------------------------------------------------------
# Cached data
# ---------------------------------------------------------------------------------------------
@st.cache_resource(show_spinner="Solving the game with CFR (first load only)...")
def load_policy(game: str, variant: str, artifacts_dir: str) -> tuple[Policy, str]:
    """Trained strategy from artifacts/ if present, otherwise a small in-memory solve."""
    path = Path(artifacts_dir) / "strategies" / f"{game}_{variant_slug(variant)}.json"
    if path.exists():
        try:
            policy = Policy.load(path)
            return policy, f"artifacts/strategies/{path.name} ({policy.meta.get('iterations', '?')} iterations)"
        except (OSError, ValueError, KeyError):
            pass
    solver = CFRSolver(get_tree(game), CFRConfig(variant))
    solver.solve(DEMO_ITERATIONS[game])
    return solver.average_policy(), f"in-memory demo solve ({DEMO_ITERATIONS[game]} iterations - run train.py for more)"


@st.cache_data(show_spinner=False)
def policy_quality(game: str, variant: str, source: str, artifacts_dir: str) -> dict[str, float]:
    policy, _ = load_policy(game, variant, artifacts_dir)
    report = evaluate_policy(get_tree(game), policy)
    return {"mbb": report.mbb_per_hand, "chips": report.exploitability, "value": report.game_value}


@st.cache_data(show_spinner=False)
def load_artifact_curves(artifacts_dir: str) -> pd.DataFrame | None:
    path = Path(artifacts_dir) / "curves.csv"
    if not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except (OSError, ValueError):
        return None


@st.cache_data(show_spinner=False)
def load_summary(artifacts_dir: str) -> dict | None:
    path = Path(artifacts_dir) / "summary.json"
    if not path.exists():
        return None
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


@st.cache_data(show_spinner="Running a small live benchmark...")
def live_curves(game: str, iterations: int) -> pd.DataFrame:
    every = max(1, iterations // 25)
    return pd.DataFrame(curves_rows(run_benchmark(game, iterations, every)))


# ---------------------------------------------------------------------------------------------
# Session state & callbacks
# ---------------------------------------------------------------------------------------------
@dataclass
class TableState:
    """Per-game arena state kept in ``st.session_state``."""

    hand: HandState | None = None
    hand_no: int = 0
    settled: bool = True
    results: list[float] = field(default_factory=list)  # human net chips per finished hand
    seats: list[int] = field(default_factory=list)


def table_state(game: str) -> TableState:
    tables = st.session_state.setdefault("tables", {})
    if game not in tables:
        tables[game] = TableState()
    return tables[game]


def rng() -> np.random.Generator:
    return st.session_state.setdefault("rng", np.random.default_rng(2024))


def _settle(game: PokerGame, table: TableState) -> None:
    hand = table.hand
    if hand is not None and not table.settled and game.is_terminal(hand.history):
        table.results.append(payoff_for(game, hand, hand.human_seat))
        table.seats.append(hand.human_seat)
        table.settled = True


def deal_hand(game_name: str, variant: str, seat_mode: str) -> None:
    game = make_game(game_name)
    table = table_state(game_name)
    policy, _ = load_policy(game_name, variant, str(ARTIFACTS))
    seat = {SEAT_MODES[0]: table.hand_no % 2, SEAT_MODES[1]: 0, SEAT_MODES[2]: 1}[seat_mode]
    table.hand = new_hand(game, rng(), seat)
    table.hand_no += 1
    table.settled = False
    advance_bot(game, policy, table.hand, rng())  # the bot opens when it is P1
    _settle(game, table)


def human_act(game_name: str, variant: str, action: str) -> None:
    game = make_game(game_name)
    table = table_state(game_name)
    hand = table.hand
    if hand is None or game.is_terminal(hand.history) or action not in game.legal_actions(hand.history):
        return
    policy, _ = load_policy(game_name, variant, str(ARTIFACTS))
    apply_action(game, hand, action)
    advance_bot(game, policy, hand, rng())
    _settle(game, table)


def reset_chips(game_name: str) -> None:
    st.session_state.setdefault("tables", {})[game_name] = TableState()


# ---------------------------------------------------------------------------------------------
# Rendering helpers
# ---------------------------------------------------------------------------------------------
def card_html(label: str | None, caption: str, hidden: bool = False) -> str:
    if label is None:
        cls, text = "pk-card none", "&nbsp;"
    elif hidden:
        cls, text = "pk-card back", "?"
    else:
        cls, text = "pk-card red" if "♥" in label else "pk-card", label
    return f'<div class="pk-slot"><div class="{cls}">{text}</div><div>{caption}</div></div>'


def pretty_history(game: PokerGame, history: str, human_seat: int | None = None) -> str:
    if not history:
        return "(start of hand)"
    parts: list[str] = []
    current_round = 0
    for move in game.replay(history):
        if move.round != current_round:
            parts.append("| board |")
            current_round = move.round
        who = f"P{move.player + 1}" if human_seat is None else ("You" if move.player == human_seat else "Bot")
        parts.append(f"{who} {move.label}")
    if history.endswith("/"):
        parts.append("| board |")
    return " → ".join(parts)


def action_name(game: PokerGame, history: str, action: str) -> str:
    return game.action_label(history, action)


def probs_bar(probs: dict[str, float], labels: dict[str, str], title: str, color: str = "#2a78d6") -> go.Figure:
    names = [labels[a] for a in probs]
    fig = go.Figure(
        go.Bar(
            x=list(probs.values()),
            y=names,
            orientation="h",
            marker_color=color,
            text=[f"{p:.0%}" for p in probs.values()],
            textposition="outside",
            hovertemplate="%{y}: %{x:.3f}<extra></extra>",
        )
    )
    fig.update_layout(
        title=dict(text=title, font=dict(size=14)),
        height=80 + 42 * len(names),
        margin=dict(l=10, r=40, t=40, b=10),
        xaxis=dict(range=[0, 1.15], tickformat=".0%", showgrid=True, gridcolor="rgba(137,135,129,0.25)"),
        yaxis=dict(autorange="reversed"),
        showlegend=False,
    )
    return fig


# ---------------------------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------------------------
def render_arena(game_name: str, variant: str, seat_mode: str, xray: bool) -> None:
    game = make_game(game_name)
    policy, _ = load_policy(game_name, variant, str(ARTIFACTS))
    table = table_state(game_name)
    hand = table.hand
    left, right = st.columns([3, 2], gap="large")

    with left:
        if hand is None:
            st.subheader(f"{GAME_TITLES[game_name]} vs the {VARIANT_LABELS[variant]} bot")
            st.info("Press **Deal** to start. Each player antes 1 chip; your result is tracked on the right.")
            st.button("Deal", key="deal_btn", type="primary", on_click=deal_hand, args=(game_name, variant, seat_mode))
        else:
            ranks = hand.ranks(game)
            terminal = game.is_terminal(hand.history)
            st.subheader(f"Hand #{table.hand_no} - you are P{hand.human_seat + 1}" + (" (act first)" if hand.human_seat == 0 else ""))
            show_bot = terminal or xray
            slots = [card_html(card_label(game, hand.cards[hand.bot_seat]), "Bot", hidden=not show_bot)]
            if game.has_board:
                board_up = game.board_visible(hand.history) or (terminal and not hand.history.endswith("f"))
                board_label = card_label(game, hand.cards[2]) if board_up else None
                slots.append(card_html(board_label, "Board" if board_up else "Board (round 2)"))
            slots.append(card_html(card_label(game, hand.cards[hand.human_seat]), "You"))
            st.markdown(CARD_CSS + '<div class="pk-row">' + "".join(slots) + "</div>", unsafe_allow_html=True)

            contrib = game.contributions(hand.history)
            st.markdown(
                f"**Pot:** {sum(contrib):g} chips (you {contrib[hand.human_seat]:g}, bot {contrib[hand.bot_seat]:g})  \n"
                f"**Action:** {pretty_history(game, hand.history, hand.human_seat)}"
            )
            if terminal:
                won = payoff_for(game, hand, hand.human_seat)
                how = "fold" if hand.history.endswith("f") else "showdown"
                msg = f"Hand over by {how}: you {'won' if won > 0 else 'lost' if won < 0 else 'split'} {abs(won):g} chips."
                (st.success if won > 0 else st.error if won < 0 else st.info)(msg)
                st.button("Deal next hand", key="deal_btn", type="primary", on_click=deal_hand, args=(game_name, variant, seat_mode))
            else:
                legal = game.legal_actions(hand.history)
                cols = st.columns(len(legal))
                for col, action in zip(cols, legal):
                    col.button(
                        action_name(game, hand.history, action),
                        key=f"act_{action}",
                        width="stretch",
                        on_click=human_act,
                        args=(game_name, variant, action),
                    )

        if xray and hand is not None:
            render_xray(game, policy, hand)

    with right:
        render_chip_tracker(game_name, table)


def render_xray(game: PokerGame, policy: Policy, hand: HandState) -> None:
    st.markdown("---")
    st.markdown("#### X-Ray: inside the bot's head")
    ranks = hand.ranks(game)
    bot = hand.bot_seat
    labels_at = lambda h: {a: game.action_label(h, a) for a in game.legal_actions(h)}  # noqa: E731
    c1, c2 = st.columns(2)

    with c1:
        # strategy the bot used at its most recent decision
        prefix, last = "", None
        for ch in hand.history:
            if ch != "/" and game.current_player(prefix) == bot:
                last = (prefix, ch)
            prefix += ch
        if last is None:
            st.caption("The bot has not acted yet in this hand.")
        else:
            h, taken = last
            key = game.infoset_key(h, ranks, bot)
            probs = policy.action_probs(key, game.legal_actions(h))
            st.plotly_chart(
                probs_bar(probs, labels_at(h), f"Bot's mixed strategy at {key} (played: {game.action_label(h, taken)})"),
                width="stretch",
                key="xray_last",
            )
        # what the bot would do after each of your options
        if not game.is_terminal(hand.history):
            rows = []
            for action in game.legal_actions(hand.history):
                nxt = game.next_history(hand.history, action)
                label = game.action_label(hand.history, action)
                if game.is_terminal(nxt):
                    rows.append({"If you...": label, "Bot's response": "hand ends"})
                elif game.current_player(nxt) != bot:
                    rows.append({"If you...": label, "Bot's response": "your turn again (new round)"})
                else:
                    probs = policy.action_probs(game.infoset_key(nxt, ranks, bot), game.legal_actions(nxt))
                    text = ", ".join(f"{game.action_label(nxt, a)} {p:.0%}" for a, p in probs.items())
                    rows.append({"If you...": label, "Bot's response": text})
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    with c2:
        board = ranks[2] if game.has_board and game.board_visible(hand.history) else None
        belief = belief_over_hand(game, policy, hand.history, observer=bot, observer_rank=ranks[bot], board_rank=board)
        fig = go.Figure()
        names = list(belief.probs)
        fig.add_bar(name="Prior (card removal)", x=names, y=[belief.prior[n] for n in names], marker_color=PRIOR_COLOR)
        fig.add_bar(name="Posterior", x=names, y=[belief.probs[n] for n in names], marker_color="#2a78d6")
        fig.update_layout(
            title=dict(text="Bot's Bayesian belief over YOUR card", font=dict(size=14)),
            barmode="group",
            bargap=0.3,
            bargroupgap=0.08,
            height=300,
            margin=dict(l=10, r=10, t=40, b=10),
            yaxis=dict(range=[0, 1], tickformat=".0%", gridcolor="rgba(137,135,129,0.25)"),
            legend=dict(orientation="h", y=-0.15),
        )
        st.plotly_chart(fig, width="stretch", key="xray_belief")
        if not belief.consistent:
            st.caption("Your actions had zero probability under the equilibrium model - the bot falls back to the prior.")
        else:
            st.caption("Posterior ∝ prior × probability that an equilibrium player with that card made your moves.")
        if not game.is_terminal(hand.history):
            key = game.infoset_key(hand.history, ranks, hand.human_seat)
            coach = policy.action_probs(key, game.legal_actions(hand.history))
            text = ", ".join(f"{game.action_label(hand.history, a)} {p:.0%}" for a, p in coach.items())
            st.markdown(f"**Coach** - equilibrium play in your spot `{key}`: {text}")


def render_chip_tracker(game_name: str, table: TableState) -> None:
    st.markdown("#### Chip tracker")
    results = np.array(table.results, dtype=float)
    n = len(results)
    m1, m2, m3 = st.columns(3)
    m1.metric("Hands", n)
    m2.metric("Net chips", f"{results.sum():+g}" if n else "0")
    m3.metric("Chips / hand", f"{results.mean():+.3f}" if n else "-")
    if n:
        cumulative = np.cumsum(results)
        fig = go.Figure(
            go.Scatter(
                x=np.arange(1, n + 1),
                y=cumulative,
                mode="lines+markers" if n <= 40 else "lines",
                line=dict(color="#2a78d6", width=2),
                marker=dict(size=8),
                hovertemplate="hand %{x}: %{y:+g} chips<extra></extra>",
            )
        )
        fig.add_hline(y=0, line_color="rgba(137,135,129,0.6)", line_width=1)
        fig.update_layout(
            title=dict(text="Your cumulative result", font=dict(size=14)),
            height=280,
            margin=dict(l=10, r=10, t=40, b=10),
            xaxis_title="hand",
            yaxis_title="chips",
            showlegend=False,
        )
        st.plotly_chart(fig, width="stretch", key="bankroll")
        if n >= 2:
            stderr = results.std(ddof=1) / np.sqrt(n)
            st.caption(f"Mean {results.mean():+.3f} ± {1.96 * stderr:.3f} chips/hand (95% CI): poker is noisy - play many hands.")
    if game_name == "kuhn":
        st.caption(
            f"Theory: vs an exact equilibrium you can at best get the game value - P1 {KUHN_GAME_VALUE:+.4f}, "
            f"P2 {-KUHN_GAME_VALUE:+.4f} chips/hand (0 when alternating seats). Mistakes cost more."
        )
    else:
        st.caption("Theory: Leduc's value is about -0.086 chips/hand for P1 (+0.086 for P2); alternating seats averages to 0.")
    st.button("Reset chips", key="reset_btn", on_click=reset_chips, args=(game_name,))


def strategy_frame(game: PokerGame, policy: Policy) -> pd.DataFrame:
    rows = []
    for key, probs in policy.strategy.items():
        private, board, history = game.parse_key(key)
        player = game.current_player(history)
        row = {
            "infoset": key,
            "player": f"P{player + 1}",
            "card": private,
            "board": board or "-",
            "round": game.round_index(history) + 1,
            "history": history or "(root)",
            "line": pretty_history(game, history),
        }
        for action in game.alphabet:
            row[action] = probs.get(action, np.nan)
        rows.append(row)
    return pd.DataFrame(rows)


def render_strategy_explorer(game_name: str, variant: str) -> None:
    game = make_game(game_name)
    policy, source = load_policy(game_name, variant, str(ARTIFACTS))
    st.markdown(f"#### Average strategy of {VARIANT_LABELS[variant]} on {GAME_TITLES[game_name]}")
    st.caption(f"Source: {source}. Action codes: " + (
        "`p` = check/fold, `b` = bet/call." if game_name == "kuhn" else "`f` = fold, `c` = check/call, `r` = bet/raise."
    ))
    df = strategy_frame(game, policy)

    f1, f2, f3, f4 = st.columns(4)
    player = f1.selectbox("Player", ["All", "P1", "P2"], key=f"se_player_{game_name}")
    cards = f2.multiselect("Private card", list(game.rank_names), default=list(game.rank_names), key=f"se_cards_{game_name}")
    rounds = f3.multiselect("Round", sorted(df["round"].unique()), default=sorted(df["round"].unique()), key=f"se_rounds_{game_name}")
    text = f4.text_input("History contains", "", key=f"se_text_{game_name}")
    view = df[df["card"].isin(cards) & df["round"].isin(rounds)]
    if player != "All":
        view = view[view["player"] == player]
    if text:
        view = view[view["history"].str.contains(text, regex=False)]
    progress = {a: st.column_config.ProgressColumn(a, min_value=0.0, max_value=1.0, format="%.3f") for a in game.alphabet}
    st.dataframe(view, hide_index=True, width="stretch", column_config=progress, height=360)
    st.caption(f"{len(view)} of {len(df)} information sets shown.")

    if game_name == "kuhn":
        c1, c2 = st.columns([3, 2])
        with c1:
            pivot = df.set_index("infoset")[["b"]].T
            fig = go.Figure(
                go.Heatmap(
                    z=pivot.values,
                    x=[f"{k} ({pretty_history(game, game.parse_key(k)[2])})" for k in pivot.columns],
                    y=["P(bet / call)"],
                    colorscale=BLUE_SCALE,
                    zmin=0,
                    zmax=1,
                    text=np.round(pivot.values, 2),
                    texttemplate="%{text}",
                    hovertemplate="%{x}: %{z:.3f}<extra></extra>",
                )
            )
            fig.update_layout(height=260, margin=dict(l=10, r=10, t=30, b=10), title="Probability of b at each infoset")
            st.plotly_chart(fig, width="stretch", key="kuhn_heat")
        with c2:
            eq = kuhn_equilibrium_summary(policy.strategy)
            a = eq["alpha"]
            st.markdown("**Equilibrium check (P1's opening)**")
            st.dataframe(
                pd.DataFrame(
                    [
                        {"quantity": "alpha = P(bet | J)", "solver": a, "theory": "free in [0, 1/3]"},
                        {"quantity": "P(bet | K)", "solver": eq["bet_K"], "theory": f"3 alpha = {3 * a:.3f}"},
                        {"quantity": "P(bet | Q)", "solver": eq["bet_Q"], "theory": "0"},
                        {"quantity": "P(call | Q, after pb)", "solver": eq["p0_call_Q_after_pb"], "theory": f"alpha + 1/3 = {a + 1 / 3:.3f}"},
                        {"quantity": "P2 bluff J after check", "solver": eq["p1_bluff_J_after_p"], "theory": "1/3"},
                        {"quantity": "P2 call Q vs bet", "solver": eq["p1_call_Q_vs_b"], "theory": "1/3"},
                    ]
                ),
                hide_index=True,
                width="stretch",
                column_config={"solver": st.column_config.NumberColumn(format="%.4f")},
            )
    else:
        tree = get_tree(game_name)
        histories = sorted({n.history for n in tree.nodes if not n.is_terminal}, key=lambda h: (h.count("/"), len(h), h))
        c1, c2 = st.columns([1, 2])
        with c1:
            spot = st.selectbox(
                "Betting spot", histories, index=histories.index("rc/") if "rc/" in histories else 0,
                format_func=lambda h: f"{h or '(root)'}  -  {pretty_history(game, h)}", key="se_spot",
            )
            legal = game.legal_actions(spot)
            act = st.radio("Action", legal, format_func=lambda a: game.action_label(spot, a), horizontal=True, key="se_act")
        with c2:
            names = list(game.rank_names)
            if game.board_visible(spot):
                z = [[policy.action_probs(f"{p}{b}:{spot}", legal)[act] for b in names] for p in names]
                x_labels = [f"board {b}" for b in names]
            else:
                z = [[policy.action_probs(f"{p}:{spot}", legal)[act]] for p in names]
                x_labels = ["round 1"]
            fig = go.Figure(
                go.Heatmap(
                    z=z, x=x_labels, y=[f"holding {p}" for p in names], colorscale=BLUE_SCALE, zmin=0, zmax=1,
                    text=np.round(np.array(z), 2), texttemplate="%{text}",
                    hovertemplate="%{y}, %{x}: %{z:.3f}<extra></extra>",
                )
            )
            who = f"P{game.current_player(spot) + 1}"
            fig.update_layout(
                height=300, margin=dict(l=10, r=10, t=40, b=10),
                title=f"{who}: P({game.action_label(spot, act)}) at '{spot or 'root'}' by card",
            )
            st.plotly_chart(fig, width="stretch", key="leduc_heat")


def render_convergence(default_game: str) -> None:
    st.markdown("#### Convergence benchmark: exploitability vs iterations (log-log)")
    artifact_df = load_artifact_curves(str(ARTIFACTS))
    c1, c2, c3 = st.columns(3)
    game = c1.radio(
        "Game", GAME_NAMES, index=GAME_NAMES.index(default_game), format_func=GAME_TITLES.get,
        horizontal=True, key="cv_game",
    )
    metric = c2.radio("Strategy", ["average", "current"], horizontal=True, key="cv_metric",
                      help="CFR guarantees convergence of the AVERAGE strategy; the current iterate may oscillate.")
    xaxis = c3.radio("x-axis", ["iterations", "solve seconds"], horizontal=True, key="cv_x")

    live = st.session_state.setdefault("live_curves", {})
    if game in live:
        df, source = live[game]
    elif artifact_df is not None and (artifact_df["game"] == game).any():
        df, source = artifact_df[artifact_df["game"] == game], "artifacts/curves.csv (train.py)"
    else:
        df = live_curves(game, LIVE_BENCH_ITERATIONS[game])
        source = f"live demo, {LIVE_BENCH_ITERATIONS[game]} iterations (run train.py for long runs)"
    st.caption(f"Source: {source}")

    ycol = "exploitability" if metric == "average" else "current_exploitability"
    xcol = "iteration" if xaxis == "iterations" else "solve_seconds"
    fig = go.Figure()
    for variant in VARIANTS:
        sub = df[(df["variant"] == variant) & (df[ycol] > 0)].sort_values("iteration")
        if sub.empty:
            continue
        fig.add_trace(
            go.Scatter(
                x=sub[xcol], y=1000 * sub[ycol], mode="lines", name=VARIANT_LABELS[variant],
                line=dict(color=VARIANT_COLORS[variant], width=2),
                hovertemplate=f"{VARIANT_LABELS[variant]}<br>%{{x:,.4g}} {xaxis}<br>%{{y:.4g}} mbb/hand<extra></extra>",
            )
        )
    fig.update_layout(
        height=430, margin=dict(l=10, r=10, t=30, b=10), hovermode="x unified",
        xaxis=dict(type="log", title=xaxis, gridcolor="rgba(137,135,129,0.25)"),
        yaxis=dict(type="log", title=f"exploitability of {metric} strategy [mbb/hand]", gridcolor="rgba(137,135,129,0.25)"),
        legend=dict(orientation="h", y=1.08),
    )
    st.plotly_chart(fig, width="stretch", key="conv_plot")

    last = df.sort_values("iteration").groupby("variant").tail(1).set_index("variant")
    table = pd.DataFrame(
        {
            "variant": [VARIANT_LABELS[v] for v in last.index],
            "iterations": last["iteration"].astype(int).values,
            "exploitability [mbb/hand]": (1000 * last["exploitability"]).values,
            "current-strategy expl. [mbb/hand]": (1000 * last["current_exploitability"]).values,
            "game value P1 [chips]": last["game_value"].values,
            "solve time [s]": last["solve_seconds"].values,
        }
    )
    st.dataframe(table, hide_index=True, width="stretch",
                 column_config={c: st.column_config.NumberColumn(format="%.4g") for c in table.columns[2:]})

    with st.expander("Run a fresh live benchmark"):
        max_it = 5000 if game == "kuhn" else 2000
        iters = st.slider("Iterations", 50, max_it, min(LIVE_BENCH_ITERATIONS[game] * 2, max_it), step=50, key="cv_iters")
        if st.button("Run", key="cv_run"):
            with st.spinner("Solving..."):
                live[game] = (live_curves(game, int(iters)), f"live run, {iters} iterations")
            st.rerun()

    summary = load_summary(str(ARTIFACTS))
    iso = (summary or {}).get("isomorphism")
    if iso:
        st.markdown("#### Leduc suit isomorphism (from train.py)")
        i1, i2, i3, i4 = st.columns(4)
        i1.metric("Deals", f"{iso['unfolded_deals']} → {iso['folded_deals']}")
        i2.metric("Scalar CFR speed-up", f"x{iso['reference_speedup']:.2f}")
        i3.metric("Vectorised CFR speed-up", f"x{iso['vectorized_speedup']:.2f}")
        i4.metric("|value folded - unfolded|", f"{abs(iso['value_folded'] - iso['value_unfolded']):.1e}")


def render_about() -> None:
    st.markdown(
        r"""
#### How the bot works
* **Information set** $I$: everything a player knows (own card, board, betting) - the bot's strategy
  $\sigma(I, a)$ is defined per information set, never per hidden card of the opponent.
* **Counterfactual regret** $r^t(I,a) = \sum_{h \in I} \pi_{-i}(h)\,\pi_c(h)\,[u_i(h a) - u_i(h)]$, accumulated
  into $R^T(I,a)$. **Regret Matching** plays $\sigma^{T+1}(I,a) \propto \max(R^T(I,a), 0)$.
* **CFR+** clips cumulative regrets at 0 (RM+), alternates players and averages with weights $\max(t-d,0)$.
  **Linear CFR** weights iteration $t$'s regret and strategy by $t$.
* The **average strategy** converges to a Nash equilibrium; **exploitability**
  $\tfrac12[\max_{\sigma_1'} u_1(\sigma_1', \sigma_2) + \max_{\sigma_2'} u_2(\sigma_1, \sigma_2')]$ measures the distance
  (computed exactly by a best-response dynamic programme over information sets).
* Leduc's 120 card permutations are folded into **24 rank outcomes** with exact weights (suits are irrelevant).

See `README.md` and `TUTORIAL_RU.md` for the full derivations.
"""
    )


# ---------------------------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------------------------
def main() -> None:
    with st.sidebar:
        st.title("Poker CFR Arena")
        game_name = st.selectbox("Game", GAME_NAMES, format_func=GAME_TITLES.get, key="game")
        variant = st.selectbox("Bot strategy", VARIANTS, index=1, format_func=VARIANT_LABELS.get, key="variant")
        seat_mode = st.selectbox("Seats", SEAT_MODES, key="seat_mode")
        xray = st.toggle("X-Ray mode", value=False, key="xray", help="Reveal the bot's card, strategy and beliefs.")
        policy, source = load_policy(game_name, variant, str(ARTIFACTS))
        quality = policy_quality(game_name, variant, source, str(ARTIFACTS))
        st.metric("Bot exploitability", f"{quality['mbb']:.3g} mbb/hand")
        st.caption(f"Strategy: {source}")
        st.caption(f"Game value of the bot's profile for P1: {quality['value']:+.4f} chips/hand")

    tab_arena, tab_strategy, tab_conv, tab_about = st.tabs(
        ["Arena", "Strategy explorer", "Convergence benchmark", "How it works"]
    )
    with tab_arena:
        render_arena(game_name, variant, seat_mode, xray)
    with tab_strategy:
        render_strategy_explorer(game_name, variant)
    with tab_conv:
        render_convergence(game_name)
    with tab_about:
        render_about()


main()
