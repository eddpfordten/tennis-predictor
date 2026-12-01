"""Module 1 - Data preparation.

Loads the raw ATP CSV, cleans it, derives the target, and writes a
chronological train / test / holdout split. A time-based split is used so
the model is always evaluated on matches that happen *after* the ones it
learned from - exactly the situation it faces in real use.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config


def load_raw(path=config.RAW_DATA) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Put atp_tennis.csv in data/raw/ "
            "or in the project root."
        )
    return pd.read_csv(path)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Return a cleaned copy with a binary target `p1_wins`."""
    df = df.copy()
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date", "Player_1", "Player_2", "Winner"])

    # The winner must be one of the two players, otherwise the row is broken.
    df = df[(df["Winner"] == df["Player_1"]) | (df["Winner"] == df["Player_2"])]

    # Target: 1 if Player_1 won. Derived from Winner, which is then never a feature.
    df["p1_wins"] = (df["Winner"] == df["Player_1"]).astype(int)

    # -1 means "unknown" in this dataset -> proper missing values.
    num_cols = ["Rank_1", "Rank_2", "Pts_1", "Pts_2", "Odd_1", "Odd_2"]
    for col in num_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df.loc[df[col] <= 0, col] = np.nan

    # Ranking is the backbone of the model; drop the handful of rows without it.
    df = df.dropna(subset=["Rank_1", "Rank_2"])

    df["Surface"] = df["Surface"].where(df["Surface"].isin(config.SURFACES), "Hard")
    df["Court"] = df["Court"].where(df["Court"].isin(config.COURTS), "Outdoor")
    df["Series"] = df["Series"].map(config.SERIES_MAP).fillna("ATP250")
    df = df[df["Round"].isin(config.ROUND_ORDER)]

    df = df.drop(columns=config.LEAKAGE_COLUMNS[1:])   # Score: post-match only
    return df.sort_values("Date", kind="stable").reset_index(drop=True)


def time_split(df: pd.DataFrame):
    train = df[df["Date"] <= config.TRAIN_END]
    test = df[(df["Date"] > config.TRAIN_END) & (df["Date"] <= config.TEST_END)]
    holdout = df[df["Date"] > config.TEST_END]
    return train, test, holdout


def latest_player_snapshot(df: pd.DataFrame) -> pd.DataFrame:
    """Most recent rank/points per player - used only by the UI to fill in
    the numbers for a chosen player. Names never become model features."""
    p1 = df[["Date", "Player_1", "Rank_1", "Pts_1"]].set_axis(
        ["Date", "Player", "Rank", "Pts"], axis=1)
    p2 = df[["Date", "Player_2", "Rank_2", "Pts_2"]].set_axis(
        ["Date", "Player", "Rank", "Pts"], axis=1)
    both = pd.concat([p1, p2]).sort_values("Date", kind="stable")
    snap = both.groupby("Player").tail(1).set_index("Player")
    snap["Matches"] = both.groupby("Player").size()

    cutoff = df["Date"].max() - pd.Timedelta(days=config.ACTIVE_PLAYER_WINDOW_DAYS)
    snap = snap[snap["Date"] >= cutoff].sort_values("Rank")
    return snap.rename(columns={"Date": "LastMatch"}).reset_index()


def run() -> dict:
    raw = load_raw()
    df = clean(raw)
    train, test, holdout = time_split(df)

    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    train.to_csv(config.TRAIN_CSV, index=False)
    test.to_csv(config.TEST_CSV, index=False)
    holdout.to_csv(config.HOLDOUT_CSV, index=False)
    players = latest_player_snapshot(df)
    players.to_csv(config.PLAYERS_CSV, index=False)

    summary = {
        "raw_rows": len(raw),
        "clean_rows": len(df),
        "train_rows": len(train),
        "test_rows": len(test),
        "holdout_rows": len(holdout),
        "train_range": f"{train.Date.min():%Y-%m-%d} .. {train.Date.max():%Y-%m-%d}",
        "test_range": f"{test.Date.min():%Y-%m-%d} .. {test.Date.max():%Y-%m-%d}",
        "holdout_range": f"{holdout.Date.min():%Y-%m-%d} .. {holdout.Date.max():%Y-%m-%d}",
        "p1_win_rate": round(df["p1_wins"].mean(), 4),
        "active_players": len(players),
    }
    for k, v in summary.items():
        print(f"{k:>15}: {v}")
    return summary


if __name__ == "__main__":
    run()
