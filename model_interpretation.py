"""Module 4 - Model interpretation.

Compares two views of feature importance:
* built-in (mean decrease in impurity) - fast, computed on training data,
  but biased towards continuous / high-cardinality features;
* permutation importance on the *test* set - slower, but measures how much
  test ROC AUC drops when a feature's values are shuffled.
"""
from __future__ import annotations

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.inspection import permutation_importance

import config
from feature_engineering import FEATURE_COLUMNS, build_features, load_split


def load_model():
    return joblib.load(config.MODEL_PATH)


def importance_table(model, test_df: pd.DataFrame) -> pd.DataFrame:
    X_test = build_features(test_df)
    perm = permutation_importance(
        model, X_test, test_df["p1_wins"], scoring="roc_auc",
        n_repeats=config.PERMUTATION_REPEATS, random_state=config.RANDOM_STATE, n_jobs=-1,
    )
    table = pd.DataFrame({
        "feature": FEATURE_COLUMNS,
        "builtin_importance": model.feature_importances_,
        "permutation_importance": perm.importances_mean,
        "permutation_std": perm.importances_std,
    })
    table["builtin_rank"] = table["builtin_importance"].rank(ascending=False).astype(int)
    table["permutation_rank"] = table["permutation_importance"].rank(ascending=False).astype(int)
    return table.sort_values("permutation_importance", ascending=False).reset_index(drop=True)


def plot(table: pd.DataFrame, path=config.IMPORTANCE_PNG) -> None:
    t = table.sort_values("builtin_importance")
    fig, axes = plt.subplots(1, 2, figsize=(12, 6), sharey=True)
    axes[0].barh(t["feature"], t["builtin_importance"], color="#3b6ea5")
    axes[0].set_title("Built-in (impurity) importance")
    axes[1].barh(t["feature"], t["permutation_importance"],
                 xerr=t["permutation_std"], color="#c0603a")
    axes[1].set_title("Permutation importance (drop in test ROC AUC)")
    for ax in axes:
        ax.grid(axis="x", alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def run() -> pd.DataFrame:
    model = load_model()
    table = importance_table(model, load_split(config.TEST_CSV))
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(config.IMPORTANCE_CSV, index=False)
    plot(table)
    print(table[["feature", "builtin_importance", "permutation_importance",
                 "builtin_rank", "permutation_rank"]].round(4).to_string(index=False))
    print(f"Saved -> {config.IMPORTANCE_CSV.name}, {config.IMPORTANCE_PNG.name}")
    return table


if __name__ == "__main__":
    run()
