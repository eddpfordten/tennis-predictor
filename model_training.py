"""Module 3 - Model training.

Trains a Random Forest on the training years, evaluates it on the test
years against a simple "higher-ranked player wins" baseline, and saves the
model with joblib.
"""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score

import config
from feature_engineering import FEATURE_COLUMNS, build_features, load_split, swap_players


def symmetric_proba(model, df: pd.DataFrame) -> np.ndarray:
    """P(Player_1 wins), averaged over both player orderings."""
    p_forward = model.predict_proba(build_features(df))[:, 1]
    p_swapped = model.predict_proba(build_features(swap_players(df)))[:, 1]
    return (p_forward + (1 - p_swapped)) / 2


def rank_baseline(df: pd.DataFrame) -> np.ndarray:
    """Predict the better-ranked (lower number) player."""
    return (df["Rank_1"] < df["Rank_2"]).astype(int).values


def evaluate(y_true, proba, df) -> dict:
    pred = (proba >= 0.5).astype(int)
    return {
        "rows": int(len(y_true)),
        "accuracy": round(accuracy_score(y_true, pred), 4),
        "roc_auc": round(roc_auc_score(y_true, proba), 4),
        "log_loss": round(log_loss(y_true, proba), 4),
        "brier": round(brier_score_loss(y_true, proba), 4),
        "baseline_rank_accuracy": round(accuracy_score(y_true, rank_baseline(df)), 4),
    }


def train(train_df: pd.DataFrame) -> RandomForestClassifier:
    both = pd.concat([train_df, swap_players(train_df)], ignore_index=True)
    model = RandomForestClassifier(**config.RF_PARAMS)
    model.fit(build_features(both), both["p1_wins"])
    return model


def run() -> dict:
    train_df = load_split(config.TRAIN_CSV)
    test_df = load_split(config.TEST_CSV)

    model = train(train_df)
    metrics = {
        "train": evaluate(train_df["p1_wins"], symmetric_proba(model, train_df), train_df),
        "test": evaluate(test_df["p1_wins"], symmetric_proba(model, test_df), test_df),
        "params": {k: v for k, v in config.RF_PARAMS.items() if k != "n_jobs"},
    }

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, config.MODEL_PATH, compress=3)
    config.FEATURE_META_PATH.write_text(json.dumps(FEATURE_COLUMNS, indent=2))
    config.METRICS_PATH.write_text(json.dumps(metrics, indent=2))

    for split in ("train", "test"):
        m = metrics[split]
        print(f"{split:>5}: acc={m['accuracy']:.3f}  auc={m['roc_auc']:.3f}  "
              f"logloss={m['log_loss']:.3f}  brier={m['brier']:.3f}  "
              f"| rank-baseline acc={m['baseline_rank_accuracy']:.3f}")
    print(f"Model saved -> {config.MODEL_PATH}")
    return metrics


if __name__ == "__main__":
    run()
