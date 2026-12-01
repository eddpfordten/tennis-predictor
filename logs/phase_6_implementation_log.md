# Phase 6 – Module 5: Live prediction challenge

**Status:** ✅ Complete · `python prediction.py`

## Implemented
- `predict_match()` API used by the app.
- Replays all 4,907 held-out 2025–26 matches (never seen in training or tuning), predicts, then compares with the real winner → `reports/holdout_predictions.csv`, `holdout_summary.json`.

## Results
| | Accuracy |
|---|---|
| Model | **64.6%** (ROC AUC 0.703) |
| Higher-rank baseline | 64.6% |
| Bookmaker favourite (benchmark, not a feature) | 68.3% |

| Model confidence | Matches | Accuracy |
|---|---|---|
| 50–60% | 1,869 | 54.3% |
| 60–70% | 1,287 | 63.1% |
| 70–80% | 996 | 72.7% |
| 80–100% | 755 | 82.1% |

Accuracy tracks confidence closely → probabilities are well calibrated.

Example: 2026 Vienna final, De Minaur vs Alcaraz → model gave Alcaraz 63%; Alcaraz won.
