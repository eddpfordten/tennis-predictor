# Phase 5 – Module 4: Model interpretation

**Status:** ✅ Complete · `python model_interpretation.py`

## Implemented
Built-in impurity importance vs permutation importance (5 repeats, scored by test ROC AUC). Outputs `reports/feature_importance.csv` and `.png`.

## Results (top 6)
| Feature | Built-in | Permutation | Rank (built-in / perm.) |
|---|---|---|---|
| log_rank_ratio | 0.308 | 0.0180 | 1 / 1 |
| rank_diff | 0.235 | 0.0065 | 2 / 2 |
| log_pts_ratio | 0.141 | 0.0030 | 3 / 3 |
| pts_diff | 0.115 | 0.0017 | 4 / 4 |
| rank_2_log | 0.060 | 0.0015 | 6 / 5 |
| rank_1_log | 0.062 | 0.0011 | 5 / 6 |

## Takeaways
- Relative strength (ratio/difference of rank and points) dominates.
- Context features (surface, round, indoor) matter little on their own – they barely change who is favoured.
- `pts_2_log` is 7th by built-in importance but last by permutation: impurity importance overrates continuous features, which is why both views are worth comparing.
