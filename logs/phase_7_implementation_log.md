# Phase 7 – Module 6: Streamlit web UI

**Status:** ✅ Complete · `streamlit run streamlit_app.py` → http://localhost:8501

## Features
- Sidebar: surface, court, tournament tier, round, best of (auto 5 for Grand Slams).
- Two player pickers (305 active players, ordered by rank) with their latest rank/points pre-filled and editable.
- Win probability metrics, a probability bar and a plain-English verdict.
- Tabs: model performance, feature importance chart/table, 2025–26 holdout results.
- Friendly errors if artifacts are missing or the same player is chosen twice.

## Decisions
- `sys.path` is set inside the app so `No module named 'feature_engineering'` (the error shown in the lab) cannot happen when launched from another folder.
- Names are only used to look up numbers; the model receives ranks, points and context.

## Testing
Smoke-run against a stub of the Streamlit API: page renders end to end (e.g. Sinner vs Zverev, hard court → 52.2% / 47.8%).
