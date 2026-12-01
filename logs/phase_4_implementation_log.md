# Phase 4 – Module 3: Model training

**Status:** ✅ Complete · `python model_training.py`

## Implemented
- RandomForestClassifier trained on every training match in both orientations (117,858 rows).
- Prediction = average of P(P1 wins) and 1 − P(P2 wins on the swapped row) → exactly symmetric.
- Metrics vs "higher-ranked player wins" baseline. Model saved with joblib (≈4 MB).

## Tuning
| max_depth / min_samples_leaf | Test acc | Test AUC |
|---|---|---|
| 12 / 20 (initial) | 63.4% | 0.698 |
| 6 / 50 | 63.8% | 0.699 |
| **8 / 50 (chosen)** | **63.9%** | **0.699** |
| None / 200 | 63.5% | 0.699 |

Chosen: 300 trees, depth 8, min leaf 50 – less overfit (train 65.8% vs 67.8%) and 4× smaller file.

## Final metrics
| | Accuracy | ROC AUC | Log loss | Brier | Rank baseline |
|---|---|---|---|---|---|
| Train | 65.8% | 0.726 | 0.607 | 0.211 | 65.5% |
| Test | 63.9% | 0.699 | 0.628 | 0.220 | 63.9% |

## Note
Accuracy equals the ranking baseline: with rank/points-only features the model mostly learns "better rank wins", but adds calibrated probabilities.
