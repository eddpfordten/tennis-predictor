# Phase 2 – Module 1: Data preparation

**Status:** ✅ Complete · `python data_preparation.py`

## Implemented
- Parse dates; convert `-1` sentinels in rank/points/odds to NaN.
- Drop rows without a valid rank (26) or where Winner is neither player.
- Target `p1_wins = Winner == Player_1`; drop `Score` (post-match information).
- Harmonise Series names (International → ATP250, International Gold → ATP500, Masters → Masters 1000, Masters Cup → Tour Finals).
- Chronological split and a latest-rank snapshot of players active in the last 400 days (UI only).

## Results
| Split | Rows | Dates |
|---|---|---|
| Raw | 69,100 | |
| Clean | 69,074 | |
| Train | 58,929 | 2000-01-03 → 2022-11-20 |
| Test | 5,238 | 2023-01-01 → 2024-12-31 |
| Holdout | 4,907 | 2025-01-01 → 2026-11-01 |

Target balance: 50.0% Player_1 wins. Active players in snapshot: 305.

## Deviation from plan
None.
