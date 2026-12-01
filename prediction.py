"""Module 5 - Live prediction challenge + reusable prediction API.

* `predict_match(...)` predicts any two players for a given match context
  (used by the Streamlit app).
* `run()` replays the held-out 2025-2026 matches the model has never seen,
  predicts each one *before* looking at the result, and compares.
  Bookmaker odds are shown only as a benchmark - they are never a feature.
"""
from __future__ import annotations

import json
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score

import config
from feature_engineering import load_split
from model_training import rank_baseline, symmetric_proba


@lru_cache(maxsize=1)
def load_model():
    return joblib.load(config.MODEL_PATH)


def make_match_row(rank_1, rank_2, pts_1=None, pts_2=None, surface="Hard",
                   series="ATP250", round_name="1st Round", best_of=3,
                   court="Outdoor", player_1="Player 1", player_2="Player 2") -> pd.DataFrame:
    """One-row DataFrame in the cleaned-data schema."""
    return pd.DataFrame([{
        "Player_1": player_1, "Player_2": player_2,
        "Rank_1": float(rank_1), "Rank_2": float(rank_2),
        "Pts_1": np.nan if pts_1 in (None, 0) else float(pts_1),
        "Pts_2": np.nan if pts_2 in (None, 0) else float(pts_2),
        "Surface": surface, "Series": series, "Round": round_name,
        "Best of": int(best_of), "Court": court,
    }])


def predict_match(rank_1, rank_2, pts_1=None, pts_2=None, model=None, **context) -> float:
    """Probability that player 1 beats player 2."""
    model = model or load_model()
    row = make_match_row(rank_1, rank_2, pts_1, pts_2, **context)
    return float(symmetric_proba(model, row)[0])


def run() -> dict:
    holdout = load_split(config.HOLDOUT_CSV)
    proba = symmetric_proba(load_model(), holdout)

    results = holdout[["Date", "Tournament", "Surface", "Round", "Player_1", "Player_2",
                       "Rank_1", "Rank_2", "Odd_1", "Odd_2", "p1_wins"]].copy()
    results["p1_win_prob"] = proba.round(4)
    results["predicted_winner"] = np.where(proba >= 0.5, results["Player_1"], results["Player_2"])
    results["actual_winner"] = np.where(results["p1_wins"] == 1, results["Player_1"], results["Player_2"])
    results["correct"] = results["predicted_winner"] == results["actual_winner"]
    results["confidence"] = np.maximum(proba, 1 - proba).round(4)

    y = holdout["p1_wins"].values
    has_odds = holdout["Odd_1"].notna() & holdout["Odd_2"].notna()
    odds_pick = (holdout.loc[has_odds, "Odd_1"] < holdout.loc[has_odds, "Odd_2"]).astype(int)

    bins = pd.cut(results["confidence"], [0.5, 0.6, 0.7, 0.8, 1.0], include_lowest=True)
    by_conf = results.groupby(bins, observed=True)["correct"].agg(["size", "mean"])

    summary = {
        "matches": int(len(results)),
        "model_accuracy": round(float(results["correct"].mean()), 4),
        "model_roc_auc": round(float(roc_auc_score(y, proba)), 4),
        "rank_baseline_accuracy": round(float(accuracy_score(y, rank_baseline(holdout))), 4),
        "bookmaker_favourite_accuracy": round(float(accuracy_score(y[has_odds.values], odds_pick)), 4),
        "accuracy_by_confidence": {str(k): {"matches": int(r["size"]), "accuracy": round(float(r["mean"]), 4)}
                                   for k, r in by_conf.iterrows()},
    }

    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(config.HOLDOUT_RESULTS_CSV, index=False)
    config.HOLDOUT_SUMMARY_PATH.write_text(json.dumps(summary, indent=2))

    print(json.dumps(summary, indent=2))
    print("\nMost recent 10 held-out matches:")
    print(results.tail(10)[["Date", "Tournament", "Player_1", "Player_2", "p1_win_prob",
                            "actual_winner", "correct"]].to_string(index=False))
    return summary


if __name__ == "__main__":
    run()
