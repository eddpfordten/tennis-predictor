"""Module 2 - Feature engineering.

Turns a cleaned match table into a numeric feature matrix using only
information known before the first serve: rankings, ranking points and
match context. Player names, betting odds, the score and the winner are
never used.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config

FEATURE_COLUMNS = [
    # ranking-based
    "rank_1_log", "rank_2_log", "rank_diff", "log_rank_ratio",
    "pts_1_log", "pts_2_log", "pts_diff", "log_pts_ratio", "pts_missing",
    # match context
    "best_of", "round_num", "series_level", "indoor",
    *[f"surface_{s.lower()}" for s in config.SURFACES],
]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return the feature matrix (same row order as `df`)."""
    r1 = df["Rank_1"].astype(float)
    r2 = df["Rank_2"].astype(float)
    p1 = df["Pts_1"].astype(float)
    p2 = df["Pts_2"].astype(float)
    pts_missing = (p1.isna() | p2.isna()).astype(int)

    X = pd.DataFrame(index=df.index)
    X["rank_1_log"] = np.log(r1)
    X["rank_2_log"] = np.log(r2)
    X["rank_diff"] = r1 - r2                       # negative -> P1 ranked higher
    X["log_rank_ratio"] = np.log(r2 / r1)          # positive -> P1 ranked higher

    X["pts_1_log"] = np.log1p(p1).where(pts_missing == 0, 0.0)
    X["pts_2_log"] = np.log1p(p2).where(pts_missing == 0, 0.0)
    X["pts_diff"] = (p1 - p2).where(pts_missing == 0, 0.0)
    X["log_pts_ratio"] = np.log((p1 + 1) / (p2 + 1)).where(pts_missing == 0, 0.0)
    X["pts_missing"] = pts_missing

    X["best_of"] = df["Best of"].astype(int)
    X["round_num"] = df["Round"].map(config.ROUND_ORDER).fillna(1).astype(int)
    X["series_level"] = (df["Series"].map(
        {s: i for i, s in enumerate(config.SERIES_LEVELS)}).fillna(0).astype(int))
    X["indoor"] = (df["Court"] == "Indoor").astype(int)
    for s in config.SURFACES:
        X[f"surface_{s.lower()}"] = (df["Surface"] == s).astype(int)

    return X[FEATURE_COLUMNS]


def swap_players(df: pd.DataFrame) -> pd.DataFrame:
    """Mirror each match (Player_1 <-> Player_2) and flip the target.

    Training on both orientations makes the model symmetric, so the
    probability does not depend on which side of the form a player is on.
    """
    out = df.copy()
    for a, b in [("Player_1", "Player_2"), ("Rank_1", "Rank_2"),
                 ("Pts_1", "Pts_2"), ("Odd_1", "Odd_2")]:
        if a in out and b in out:
            out[a], out[b] = df[b].values, df[a].values
    if "p1_wins" in out:
        out["p1_wins"] = 1 - df["p1_wins"].values
    return out


def load_split(path) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["Date"])


def run() -> None:
    for name, path in [("train", config.TRAIN_CSV), ("test", config.TEST_CSV),
                       ("holdout", config.HOLDOUT_CSV)]:
        df = load_split(path)
        X = build_features(df)
        assert not X.isna().any().any(), f"NaNs in {name} features"
        out = path.with_name(f"{name}_features.csv")
        X.assign(p1_wins=df["p1_wins"].values).to_csv(out, index=False)
        print(f"{name:>8}: {X.shape[0]:>6} rows x {X.shape[1]} features -> {out.name}")
    print("Features:", ", ".join(FEATURE_COLUMNS))


if __name__ == "__main__":
    run()
