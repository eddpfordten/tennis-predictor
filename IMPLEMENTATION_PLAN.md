# ATP Tennis Match Predictor — Implementation Plan

Source of truth for the project (persistent artifacts pattern). Each phase ends with tests and a `logs/phase_x_implementation_log.md`.

## Dataset summary (`atp_tennis.csv`)

69,100 matches, 2000-01-03 → 2026-11-01, 17 columns. One row = one match.

| Column | Type | Meaning | Use |
|---|---|---|---|
| Tournament | str | Event name | **Excluded** – high cardinality (~200 names) |
| Date | date | Match date | Split only |
| Series | str | Tier (old + new names) | Feature (harmonised to 5 levels) |
| Court | str | Indoor / Outdoor | Feature |
| Surface | str | Hard / Clay / Grass / Carpet | Feature (one-hot) |
| Round | str | Draw round | Feature (ordinal 1–7) |
| Best of | int | 3 or 5 sets | Feature |
| Player_1 / Player_2 | str | Names | **Excluded** (project rule) – UI only |
| Winner | str | Match winner | **Target source, leakage** |
| Rank_1 / Rank_2 | int | ATP rank at match time | Feature |
| Pts_1 / Pts_2 | int | Ranking points | Feature |
| Odd_1 / Odd_2 | float | Betting odds | **Excluded** (market info / leakage risk) – benchmark only |
| Score | str | Final score | **Leakage** – only known after the match |

**Target:** `p1_wins = (Winner == Player_1)`. Balanced (50.0%).

**Data quality:** `-1` is used as a missing sentinel (Pts missing for ~15.6k rows, mostly pre-2009; Rank missing in 26 rows; Odds missing in ~3.8k rows). Series names changed in 2009 (International → ATP250, etc.). Tournament and player names are high-cardinality.

## Tech stack
Python 3.10+, pandas, numpy, scikit-learn (RandomForestClassifier, permutation_importance), matplotlib, joblib, **Streamlit** (chosen over Gradio: richer dashboard layout — tabs, metrics, tables — with plain Python), pytest, venv + `requirements.txt`.

## Project structure
```
tennis-predictor/
├── config.py               paths, split dates, mappings, model params
├── data_preparation.py     Module 1
├── feature_engineering.py  Module 2
├── model_training.py       Module 3
├── model_interpretation.py Module 4
├── prediction.py           Module 5 + predict_match() API
├── streamlit_app.py        Module 6
├── run_pipeline.py         runs modules 1–5 in order
├── tests/test_pipeline.py
├── data/raw/atp_tennis.csv
├── data/processed/         train/test/holdout + feature CSVs, player snapshot
├── models/                 random_forest.joblib, metrics.json
├── reports/                importance CSV/PNG, holdout predictions
└── logs/                   phase_1 … phase_8 implementation logs
```

## Phases
1. **Project setup** – folders, config, requirements, README, .gitignore.
2. **Module 1 – Data preparation** – parse dates, sentinels → NaN, drop invalid rows, derive target, drop Score, harmonise Series. **Time-based split:** train ≤ 2022, test 2023–24, holdout 2025–26. Player snapshot (latest rank/points) for the UI.
3. **Module 2 – Feature engineering** – log ranks, rank difference, log rank ratio, points equivalents + missing flag, round ordinal, tier level, indoor flag, surface one-hot. `swap_players()` to mirror matches.
4. **Module 3 – Model training** – Random Forest trained on both orientations of every match (order-invariant); predictions averaged over both orientations. Evaluate accuracy, ROC AUC, log loss, Brier vs "higher rank wins" baseline.
5. **Module 4 – Interpretation** – built-in (impurity) vs permutation importance (test ROC AUC); chart + table.
6. **Module 5 – Live prediction challenge** – predict every unseen 2025–26 match, compare to results, accuracy by confidence band, bookmaker favourite as an external benchmark.
7. **Module 6 – Streamlit UI** – pick two players + context → win probabilities; tabs for performance, importance, holdout results.
8. **Testing** – unit tests (cleaning, leakage guard, symmetry, split) + integration tests (artifacts, sensible predictions).

## Assumptions & decisions
- Betting odds are **not** features (approved); used only as a benchmark.
- Player names are **not** features (approved); UI uses them to look up rank/points.
- The dataset is historical, so the "live" challenge replays 2025–26 matches the model never saw, chronologically after training data.
- App rankings are each player's most recent rank in the data (may lag the real live ranking); users can override them.

## Risks & mitigations
1. **Data leakage** – Score/Winner/Odds excluded; automated test asserts no forbidden columns in features.
2. **Random vs time split** – random split leaks future form into training; a chronological split is used.
3. **High-cardinality categoricals** – Tournament and player names dropped instead of one-hot encoding hundreds of levels; Series collapsed to 5 ordered tiers.
