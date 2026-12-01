# Phase 3 – Module 2: Feature engineering

**Status:** ✅ Complete · `python feature_engineering.py`

## 17 features (all known before the match)
- Ranking: `rank_1_log`, `rank_2_log`, `rank_diff`, `log_rank_ratio`
- Points: `pts_1_log`, `pts_2_log`, `pts_diff`, `log_pts_ratio`, `pts_missing` (points absent before ~2009 → filled with 0 + flag)
- Context: `best_of`, `round_num` (1–7), `series_level` (0–4), `indoor`, `surface_hard/clay/grass/carpet`

## Excluded
Odds, player names, tournament name, score, winner.

## Also added
`swap_players()` mirrors a match (P1 ↔ P2, flips target) so the model can be trained and queried symmetrically.

## Results
No NaNs in any split; train 58,929 × 17, test 5,238 × 17, holdout 4,907 × 17.
