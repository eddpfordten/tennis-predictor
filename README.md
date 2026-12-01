[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://eddpfordten-tennis-predictor-streamlit-app-PLACEHOLDER.streamlit.app)

# ðŸŽ¾ ATP Tennis Match Predictor

Predicts the win probability of an ATP match between two players using a Random Forest trained on ATP results 2000â€“2022. Built for the *Build a Tennis Match Predictor with IBM Bob* lab. See `IMPLEMENTATION_PLAN.md` for the full design and `logs/` for each phase.

## Quick start

```bash
cd tennis-predictor
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# put atp_tennis.csv in data/raw/ (or the project root), then:
python run_pipeline.py             # modules 1â€“5: data â†’ features â†’ model â†’ reports
pytest -v                          # 12 tests
streamlit run streamlit_app.py     # opens http://localhost:8501
```

Each module also runs on its own, e.g. `python model_training.py`.

## How it works

| Module | File | Output |
|---|---|---|
| 1 Data preparation | `data_preparation.py` | `data/processed/train.csv`, `test.csv`, `holdout.csv`, `players_latest.csv` |
| 2 Feature engineering | `feature_engineering.py` | `*_features.csv` (17 features) |
| 3 Model training | `model_training.py` | `models/random_forest.joblib`, `metrics.json` |
| 4 Interpretation | `model_interpretation.py` | `reports/feature_importance.png/.csv` |
| 5 Prediction challenge | `prediction.py` | `reports/holdout_predictions.csv`, `holdout_summary.json` |
| 6 Web UI | `streamlit_app.py` | Streamlit dashboard |

**Leakage rules:** no betting odds, no player names, no score, no winner in the features. Split is chronological: train â‰¤ 2022, test 2023â€“24, holdout 2025â€“26.

## Results

| Split | Accuracy | ROC AUC | "Higher rank wins" |
|---|---|---|---|
| Test 2023â€“24 (5,238 matches) | 63.9% | 0.699 | 63.9% |
| Holdout 2025â€“26 (4,907 matches) | 64.6% | 0.703 | 64.6% |

The bookmaker favourite (benchmark only) wins 68.3% of holdout matches. The model's accuracy matches the ranking baseline because rankings are its strongest signal; its added value is **calibrated probabilities** â€” when it is >80% confident it is right 82% of the time, and at 50â€“60% only 54%.

Top features (permutation importance): log rank ratio, rank difference, log points ratio, points difference.

## Ideas to extend
- Recent form, surface-specific win rates and head-to-head, computed only from matches *before* each match date.
- Elo ratings per surface.
- Calibration plot and gradient boosting comparison.
