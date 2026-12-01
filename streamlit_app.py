"""Module 6 - Streamlit web UI.

Run with:  streamlit run streamlit_app.py
Player names are used only to look up each player's latest ranking and
points; the model itself only ever sees rankings, points and match context.
"""
import json
import sys
from pathlib import Path

# Make sibling modules importable however Streamlit is launched.
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd
import streamlit as st

import config
from prediction import load_model, predict_match

st.set_page_config(page_title="ATP Match Predictor", page_icon="🎾", layout="wide")


@st.cache_data
def load_players() -> pd.DataFrame:
    return pd.read_csv(config.PLAYERS_CSV, parse_dates=["LastMatch"])


@st.cache_resource
def get_model():
    return load_model()


def read_json(path):
    return json.loads(path.read_text()) if path.exists() else None


missing = [p for p in (config.MODEL_PATH, config.PLAYERS_CSV) if not p.exists()]
if missing:
    st.error("Model artifacts not found. Run `python run_pipeline.py` first.\n\n"
             + "\n".join(f"- {p.relative_to(config.ROOT)}" for p in missing))
    st.stop()

players = load_players()
model = get_model()
names = players["Player"].tolist()

st.title("🎾 ATP Match Predictor")
st.caption("Random Forest trained on ATP matches 2000–2022 using rankings, ranking points "
           "and match context only. No betting odds, no player names.")

# ------------------------------------------------------------ match context
with st.sidebar:
    st.header("Match context")
    surface = st.selectbox("Surface", config.SURFACES, index=0)
    court = st.radio("Court", config.COURTS, horizontal=True)
    series = st.selectbox("Tournament tier", config.SERIES_LEVELS[::-1], index=4)
    round_name = st.selectbox("Round", list(config.ROUND_ORDER), index=0)
    default_bo = 1 if series == "Grand Slam" else 0
    best_of = st.radio("Best of", [3, 5], index=default_bo, horizontal=True)
    st.divider()
    st.caption(f"{len(names)} players active in the last "
               f"{config.ACTIVE_PLAYER_WINDOW_DAYS} days of data. "
               f"Rankings as of each player's last match.")

# ------------------------------------------------------------ players
col1, col_vs, col2 = st.columns([5, 1, 5])


def player_panel(col, label, default_idx, key):
    with col:
        name = st.selectbox(label, names, index=default_idx, key=f"name_{key}")
        info = players.loc[players["Player"] == name].iloc[0]
        rank = st.number_input("ATP ranking", 1, 3000, int(info["Rank"]), key=f"rank_{key}")
        pts_default = 0 if pd.isna(info["Pts"]) else int(info["Pts"])
        pts = st.number_input("Ranking points", 0, 20000, pts_default, step=10, key=f"pts_{key}")
        st.caption(f"Last match in data: {info['LastMatch']:%d %b %Y} · "
                   f"{int(info['Matches'])} matches since 2000")
        return name, rank, pts


name_1, rank_1, pts_1 = player_panel(col1, "Player 1", 0, "a")
with col_vs:
    st.markdown("<h2 style='text-align:center;margin-top:2.2rem'>vs</h2>",
                unsafe_allow_html=True)
name_2, rank_2, pts_2 = player_panel(col2, "Player 2", min(1, len(names) - 1), "b")

if name_1 == name_2:
    st.warning("Pick two different players.")
    st.stop()

# ------------------------------------------------------------ prediction
try:
    p1 = predict_match(rank_1, rank_2, pts_1, pts_2, model=model, surface=surface,
                       series=series, round_name=round_name, best_of=best_of,
                       court=court, player_1=name_1, player_2=name_2)
except Exception as exc:  # surface errors in the UI instead of a blank page
    st.error(f"Error making prediction: {exc}")
    st.stop()

p2 = 1 - p1
st.divider()
m1, m2 = st.columns(2)
m1.metric(f"{name_1} win probability", f"{p1:.1%}")
m2.metric(f"{name_2} win probability", f"{p2:.1%}")
st.progress(p1, text=f"{name_1} {p1:.0%} — {p2:.0%} {name_2}")

fav, fav_p = (name_1, p1) if p1 >= 0.5 else (name_2, p2)
strength = ("only just ahead — close to a coin flip" if fav_p < 0.55
            else "a slight favourite" if fav_p < 0.65
            else "a clear favourite" if fav_p < 0.8 else "a heavy favourite")
st.info(f"**{fav}** is {strength} on {surface.lower()} "
        f"({series}, {round_name}, best of {best_of}).")

# ------------------------------------------------------------ model card
st.divider()
tab_perf, tab_imp, tab_hold = st.tabs(["Model performance", "What drives predictions",
                                       "2025–26 holdout challenge"])

with tab_perf:
    metrics = read_json(config.METRICS_PATH)
    if metrics:
        t = metrics["test"]
        a, b, c, d = st.columns(4)
        a.metric("Test accuracy (2023–24)", f"{t['accuracy']:.1%}")
        b.metric("ROC AUC", f"{t['roc_auc']:.3f}")
        c.metric("Brier score", f"{t['brier']:.3f}")
        d.metric("'Higher rank wins' baseline", f"{t['baseline_rank_accuracy']:.1%}")
        st.caption("Accuracy is close to the simple ranking baseline — the model's value "
                   "is in calibrated probabilities (how *likely*), not just who wins.")

with tab_imp:
    if config.IMPORTANCE_PNG.exists():
        st.image(str(config.IMPORTANCE_PNG))
    if config.IMPORTANCE_CSV.exists():
        st.dataframe(pd.read_csv(config.IMPORTANCE_CSV).round(4), hide_index=True)

with tab_hold:
    summary = read_json(config.HOLDOUT_SUMMARY_PATH)
    if summary:
        a, b, c = st.columns(3)
        a.metric("Model accuracy", f"{summary['model_accuracy']:.1%}",
                 help=f"{summary['matches']} matches never seen in training")
        b.metric("Higher-rank baseline", f"{summary['rank_baseline_accuracy']:.1%}")
        c.metric("Bookmaker favourite (benchmark only)",
                 f"{summary['bookmaker_favourite_accuracy']:.1%}")
        conf = pd.DataFrame(summary["accuracy_by_confidence"]).T
        conf.index.name = "Model confidence"
        st.write("Accuracy rises with confidence — a sign of reasonable calibration:")
        st.dataframe(conf)
    if config.HOLDOUT_RESULTS_CSV.exists():
        res = pd.read_csv(config.HOLDOUT_RESULTS_CSV)
        st.dataframe(res.sort_values("Date", ascending=False)
                     [["Date", "Tournament", "Round", "Player_1", "Player_2",
                       "p1_win_prob", "predicted_winner", "actual_winner", "correct"]]
                     .head(200), hide_index=True)
