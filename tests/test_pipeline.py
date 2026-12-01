"""Unit + integration tests. Run from the project root:  pytest -v"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
from data_preparation import clean, latest_player_snapshot, time_split  # noqa: E402
from feature_engineering import FEATURE_COLUMNS, build_features, swap_players  # noqa: E402

FORBIDDEN = {"winner", "score", "odd", "player", "tournament", "p1_wins"}


@pytest.fixture
def raw_sample():
    return pd.DataFrame({
        "Tournament": ["A", "B", "C", "D"],
        "Date": ["2010-01-05", "2023-03-01", "2025-06-01", "2025-06-02"],
        "Series": ["International", "Masters 1000", "Grand Slam", "ATP250"],
        "Court": ["Outdoor", "Indoor", "Outdoor", "Outdoor"],
        "Surface": ["Hard", "Clay", "Grass", "Hard"],
        "Round": ["1st Round", "Quarterfinals", "The Final", "2nd Round"],
        "Best of": [3, 3, 5, 3],
        "Player_1": ["X", "Y", "Z", "X"],
        "Player_2": ["Y", "Z", "X", "Q"],
        "Winner": ["X", "Z", "Z", "Not a player"],
        "Rank_1": [10, 5, 1, 3],
        "Rank_2": [20, -1, 7, 40],
        "Pts_1": [-1, 3000, 9000, 4000],
        "Pts_2": [-1, 4000, 2500, 800],
        "Odd_1": [1.5, -1, 1.2, 1.1],
        "Odd_2": [2.5, -1, 4.0, 6.0],
        "Score": ["6-1 6-1", "3-6 2-6", "6-4 6-4 6-4", "6-0 6-0"],
    })


# ------------------------------------------------------------ data prep
def test_clean_derives_target_and_drops_bad_rows(raw_sample):
    df = clean(raw_sample)
    # row 2 has Rank_2 == -1, row 4 has a winner who isn't playing
    assert len(df) == 2
    assert df["p1_wins"].tolist() == [1, 1]
    assert "Score" not in df.columns


def test_clean_turns_sentinels_into_nan(raw_sample):
    df = clean(raw_sample)
    assert df.loc[0, "Pts_1"] != df.loc[0, "Pts_1"]  # NaN
    assert (df[["Rank_1", "Rank_2"]] > 0).all().all()


def test_series_names_are_harmonised(raw_sample):
    df = clean(raw_sample)
    assert set(df["Series"]) <= set(config.SERIES_LEVELS)


def test_time_split_is_chronological_and_disjoint(raw_sample):
    df = clean(raw_sample)
    train, test, holdout = time_split(df)
    assert len(train) + len(test) + len(holdout) == len(df)
    if len(train) and len(holdout):
        assert train["Date"].max() < holdout["Date"].min()


# ------------------------------------------------------------ features
def test_feature_set_has_no_leakage_columns():
    for col in FEATURE_COLUMNS:
        assert not any(bad in col.lower() for bad in FORBIDDEN), col


def test_features_shape_and_no_nans(raw_sample):
    X = build_features(clean(raw_sample))
    assert list(X.columns) == FEATURE_COLUMNS
    assert not X.isna().any().any()


def test_swap_mirrors_rank_features(raw_sample):
    df = clean(raw_sample)
    X, Xs = build_features(df), build_features(swap_players(df))
    np.testing.assert_allclose(X["log_rank_ratio"], -Xs["log_rank_ratio"])
    assert (swap_players(df)["p1_wins"] == 1 - df["p1_wins"]).all()


def test_player_snapshot_uses_latest_match(raw_sample):
    snap = latest_player_snapshot(clean(raw_sample)).set_index("Player")
    assert snap.loc["X", "Rank"] == 7          # X's latest match (2025) rank


# ------------------------------------------------------------ integration
needs_artifacts = pytest.mark.skipif(
    not config.MODEL_PATH.exists(), reason="run `python run_pipeline.py` first")


@needs_artifacts
def test_split_files_respect_cutoffs():
    for path, lo, hi in [(config.TRAIN_CSV, None, config.TRAIN_END),
                         (config.TEST_CSV, config.TRAIN_END, config.TEST_END),
                         (config.HOLDOUT_CSV, config.TEST_END, None)]:
        d = pd.read_csv(path, usecols=["Date"], parse_dates=["Date"])["Date"]
        assert len(d) > 0
        if lo:
            assert d.min() > pd.Timestamp(lo)
        if hi:
            assert d.max() <= pd.Timestamp(hi)


@needs_artifacts
def test_model_beats_coin_flip_on_holdout():
    import json
    s = json.loads(config.HOLDOUT_SUMMARY_PATH.read_text())
    assert s["model_accuracy"] > 0.6
    assert s["model_roc_auc"] > 0.65


@needs_artifacts
def test_predict_match_behaves_sensibly():
    from prediction import predict_match
    p = predict_match(1, 150, 11000, 500, surface="Hard", series="Grand Slam",
                      round_name="2nd Round", best_of=5)
    assert 0.75 < p < 1.0
    # Symmetry: swapping the players gives the complementary probability.
    q = predict_match(150, 1, 500, 11000, surface="Hard", series="Grand Slam",
                      round_name="2nd Round", best_of=5)
    assert abs(p + q - 1) < 1e-9
    # Equal players -> close to 50/50.
    assert abs(predict_match(20, 20, 2000, 2000) - 0.5) < 1e-9


@needs_artifacts
def test_predict_match_handles_missing_points():
    from prediction import predict_match
    assert 0 < predict_match(5, 50) < 1
