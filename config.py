"""Central configuration for the ATP tennis match predictor."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# ---------------------------------------------------------------- paths
RAW_DATA = ROOT / "data" / "raw" / "atp_tennis.csv"
# Fall back to the project root, where the lab tells you to drop the CSV.
if not RAW_DATA.exists() and (ROOT / "atp_tennis.csv").exists():
    RAW_DATA = ROOT / "atp_tennis.csv"

PROCESSED_DIR = ROOT / "data" / "processed"
TRAIN_CSV = PROCESSED_DIR / "train.csv"
TEST_CSV = PROCESSED_DIR / "test.csv"
HOLDOUT_CSV = PROCESSED_DIR / "holdout.csv"
PLAYERS_CSV = PROCESSED_DIR / "players_latest.csv"

MODELS_DIR = ROOT / "models"
MODEL_PATH = MODELS_DIR / "random_forest.joblib"
FEATURE_META_PATH = MODELS_DIR / "feature_columns.json"
METRICS_PATH = MODELS_DIR / "metrics.json"

REPORTS_DIR = ROOT / "reports"
IMPORTANCE_CSV = REPORTS_DIR / "feature_importance.csv"
IMPORTANCE_PNG = REPORTS_DIR / "feature_importance.png"
HOLDOUT_RESULTS_CSV = REPORTS_DIR / "holdout_predictions.csv"
HOLDOUT_SUMMARY_PATH = REPORTS_DIR / "holdout_summary.json"

# ------------------------------------------------- time-based split
# Train on the past, test on the near future, hold out the most recent seasons.
TRAIN_END = "2022-12-31"      # train: 2000-01-01 .. 2022-12-31
TEST_END = "2024-12-31"       # test:  2023-01-01 .. 2024-12-31
                              # holdout: 2025-01-01 .. latest

# ---------------------------------------------------------- columns
# Columns that are only known AFTER the match, or that encode market
# information / player identity. None of these may enter the feature set.
LEAKAGE_COLUMNS = ["Winner", "Score"]
EXCLUDED_COLUMNS = ["Odd_1", "Odd_2",            # betting odds (project rule)
                    "Player_1", "Player_2",      # identity (project rule)
                    "Tournament"]                # high-cardinality name

MISSING_SENTINEL = -1   # the dataset uses -1 for "unknown"

SURFACES = ["Hard", "Clay", "Grass", "Carpet"]
COURTS = ["Outdoor", "Indoor"]

# Old and new ATP tier names mapped to one consistent tier scale.
SERIES_MAP = {
    "Grand Slam": "Grand Slam",
    "Masters Cup": "Tour Finals",
    "Masters": "Masters 1000",
    "Masters 1000": "Masters 1000",
    "International Gold": "ATP500",
    "ATP500": "ATP500",
    "International": "ATP250",
    "ATP250": "ATP250",
}
SERIES_LEVELS = ["ATP250", "ATP500", "Masters 1000", "Tour Finals", "Grand Slam"]

# Rounds as an ordinal "how deep into the draw" number.
ROUND_ORDER = {
    "1st Round": 1, "2nd Round": 2, "3rd Round": 3, "4th Round": 4,
    "Round Robin": 4, "Quarterfinals": 5, "Semifinals": 6, "The Final": 7,
}

# ----------------------------------------------------------- model
RANDOM_STATE = 42
RF_PARAMS = dict(
    n_estimators=300,
    max_depth=8,
    min_samples_leaf=50,
    max_features="sqrt",
    n_jobs=-1,
    random_state=RANDOM_STATE,
)
PERMUTATION_REPEATS = 5

# Players shown in the app must have played within this many days of the
# last date in the data, so the list is current rather than 25 years deep.
ACTIVE_PLAYER_WINDOW_DAYS = 400
