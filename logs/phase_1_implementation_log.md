# Phase 1 – Project setup

**Status:** ✅ Complete

## Implemented
- Folder layout: `data/raw`, `data/processed`, `models`, `reports`, `tests`, `logs`.
- `config.py` – paths, chronological split dates, missing sentinel, Series/Round mappings, Random Forest parameters, active-player window.
- `requirements.txt` – pandas, numpy, scikit-learn, matplotlib, joblib, streamlit, pytest.
- `README.md`, `.gitignore`, `IMPLEMENTATION_PLAN.md`.

## Decisions
- `config.RAW_DATA` falls back to `./atp_tennis.csv` because the lab puts the CSV in the project root.
- Seaborn dropped from requirements (matplotlib is enough) to keep the stack minimal.

## Tests
- Imports of all modules succeed.
