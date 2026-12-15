"""Shared configuration constants and column definitions for Online News Popularity."""

from pathlib import Path

# Repository paths
REPO_ROOT: Path = Path(__file__).resolve().parent.parent
RAW_DATA_PATH: Path = REPO_ROOT / "data" / "raw" / "OnlineNewsPopularity.csv"
RESULTS_DIR: Path = REPO_ROOT / "results"
FIGURES_DIR: Path = RESULTS_DIR / "figures"
METRICS_CSV_PATH: Path = RESULTS_DIR / "metrics.csv"

# Experimental protocol locks
RANDOM_STATE: int = 42
TEST_SIZE: float = 0.20
CV_FOLDS: int = 5
STRATIFY_QUANTILES: int | None = 10

# Schema definitions
TARGET_COLUMN: str = "shares"
NON_PREDICTIVE_COLUMNS: tuple[str, ...] = ("url", "timedelta")

# Rate columns strictly bounded in [0, 1] (used to filter corrupted records)
BOUNDED_RATE_COLUMNS: tuple[str, ...] = (
    "n_unique_tokens",
    "n_non_stop_words",
    "n_non_stop_unique_tokens",
)

# Pre-encoded binary (0/1) indicator columns in the dataset
BINARY_COLUMNS: tuple[str, ...] = (
    "data_channel_is_lifestyle",
    "data_channel_is_entertainment",
    "data_channel_is_bus",
    "data_channel_is_socmed",
    "data_channel_is_tech",
    "data_channel_is_world",
    "weekday_is_monday",
    "weekday_is_tuesday",
    "weekday_is_wednesday",
    "weekday_is_thursday",
    "weekday_is_friday",
    "weekday_is_saturday",
    "weekday_is_sunday",
    "is_weekend",
)

# Reference columns triggering exact/near-exact structural collinearity in unregularized OLS:
# - is_weekend == weekday_is_saturday + weekday_is_sunday
# - sum(weekday_is_*) == 1
# - sum(LDA_00..LDA_04) ~= 1
STRUCTURAL_COLLINEAR_COLUMNS: tuple[str, ...] = (
    "is_weekend",
    "weekday_is_sunday",
    "LDA_04",
)
