# Phase 8 – Testing

**Status:** ✅ Complete · `pytest -v` → **12 passed**

## Unit tests
- Cleaning derives the target, drops invalid rows and the Score column.
- `-1` sentinels become NaN; Series names harmonised.
- Time split is chronological and disjoint.
- **Leakage guard:** no feature name contains winner/score/odd/player/tournament.
- Features have the expected columns and no NaNs.
- `swap_players` mirrors rank features and flips the target.
- Player snapshot uses each player's latest match.

## Integration tests (need `python run_pipeline.py` first)
- Split files respect the date cut-offs.
- Holdout accuracy > 60% and ROC AUC > 0.65.
- `predict_match`: #1 vs #150 at a Slam is > 75%; swapping players gives the complement; equal players → exactly 50%; works without ranking points.

## Final validation
Full pipeline rerun from raw CSV, all tests green, app smoke-run passes.
