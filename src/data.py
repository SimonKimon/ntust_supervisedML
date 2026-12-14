"""Canonical data loading, cleaning, train/test splitting, and cross-validation."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import (
    BaseCrossValidator,
    KFold,
    StratifiedKFold,
    train_test_split,
)

from .config import (
    BOUNDED_RATE_COLUMNS,
    CV_FOLDS,
    NON_PREDICTIVE_COLUMNS,
    RANDOM_STATE,
    RAW_DATA_PATH,
    STRATIFY_QUANTILES,
    TARGET_COLUMN,
    TEST_SIZE,
)


def make_quantile_bins(
    y: pd.Series | np.ndarray,
    n_bins: int = 10,
) -> np.ndarray:
    """Discretize a continuous target into quantile bins for stratified splitting.

    Note: Because ``qcut`` depends only on rank order, any strictly monotonic
    transform of ``y`` (such as ``np.log1p``) yields identical bin assignments.
    """
    if n_bins < 2:
        raise ValueError(f"n_bins must be >= 2, got {n_bins}.")
    bins = pd.qcut(pd.Series(y), q=n_bins, labels=False, duplicates="drop")
    return bins.to_numpy(dtype=int)


class QuantileStratifiedKFold(BaseCrossValidator):
    """K-Fold cross-validator stratified on quantiles of a continuous regression target.

    Compatible out-of-the-box with ``GridSearchCV`` and ``cross_validate`` on
    continuous targets without requiring callers to pre-bin ``y``.
    """

    def __init__(
        self,
        n_splits: int = CV_FOLDS,
        n_bins: int = 10,
        shuffle: bool = True,
        random_state: int | None = RANDOM_STATE,
    ) -> None:
        self.n_splits = n_splits
        self.n_bins = n_bins
        self.shuffle = shuffle
        self.random_state = random_state

    def get_n_splits(
        self,
        X: object = None,
        y: object = None,
        groups: object = None,
    ) -> int:
        return self.n_splits

    def _iter_test_indices(
        self,
        X: pd.DataFrame | np.ndarray,
        y: pd.Series | np.ndarray | None = None,
        groups: object = None,
    ) -> Iterator[np.ndarray]:
        if y is None:
            raise ValueError(
                "QuantileStratifiedKFold requires target 'y' to compute quantile strata."
            )
        y_bins = make_quantile_bins(y, n_bins=self.n_bins)
        skf = StratifiedKFold(
            n_splits=self.n_splits,
            shuffle=self.shuffle,
            random_state=self.random_state if self.shuffle else None,
        )
        for _, test_idx in skf.split(X, y_bins):
            yield test_idx


def load_raw_data(path: str | Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load OnlineNewsPopularity.csv with whitespace-stripped column headers."""
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at '{csv_path}'. "
            f"Expected OnlineNewsPopularity.csv at '{RAW_DATA_PATH}'."
        )
    df = pd.read_csv(csv_path, skipinitialspace=True)
    df.columns = df.columns.str.strip()
    return df


def clean_data(
    df: pd.DataFrame,
    *,
    drop_corrupted: bool = True,
) -> tuple[pd.DataFrame, pd.Series]:
    """Apply baseline cleaning and separate predictive features ``X`` and target ``y``.

    Parameters
    ----------
    df:
        Raw DataFrame returned by :func:`load_raw_data`.
    drop_corrupted:
        If ``True`` (default), drop records where word-rate columns strictly
        bounded in ``[0, 1]`` exceed ``1.0`` (removes 1 corrupted record with
        ``n_unique_tokens == 701``). Sentinel ``-1`` values in ``kw_*`` and
        zero-length articles (``n_tokens_content == 0``) are preserved.
    """
    cleaned = df.copy()

    cols_to_drop = [c for c in NON_PREDICTIVE_COLUMNS if c in cleaned.columns]
    if cols_to_drop:
        cleaned = cleaned.drop(columns=cols_to_drop)

    if drop_corrupted:
        rate_cols = [c for c in BOUNDED_RATE_COLUMNS if c in cleaned.columns]
        if rate_cols:
            valid_mask = (cleaned[rate_cols] <= 1.0 + 1e-9).all(axis=1)
            cleaned = cleaned.loc[valid_mask]

    if TARGET_COLUMN not in cleaned.columns:
        raise KeyError(f"Target column '{TARGET_COLUMN}' is missing from DataFrame.")

    cleaned = cleaned.reset_index(drop=True)
    y = cleaned[TARGET_COLUMN].copy()
    X = cleaned.drop(columns=[TARGET_COLUMN])
    return X, y


def get_train_test_split(
    X: pd.DataFrame,
    y: pd.Series,
    *,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
    stratify_quantiles: int | None = STRATIFY_QUANTILES,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Return the canonical holdout split (stratified by target quantiles by default)."""
    stratify = (
        make_quantile_bins(y, n_bins=stratify_quantiles)
        if stratify_quantiles is not None
        else None
    )
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify,
    )
    return X_train, X_test, y_train, y_test


def get_cv_splitter(
    *,
    n_splits: int = CV_FOLDS,
    random_state: int = RANDOM_STATE,
    stratify_quantiles: int | None = STRATIFY_QUANTILES,
) -> BaseCrossValidator:
    """Return the canonical CV splitter for ``GridSearchCV`` and ``cross_validate``."""
    if stratify_quantiles is not None:
        return QuantileStratifiedKFold(
            n_splits=n_splits,
            n_bins=stratify_quantiles,
            shuffle=True,
            random_state=random_state,
        )
    return KFold(n_splits=n_splits, shuffle=True, random_state=random_state)


def load_splits(
    path: str | Path = RAW_DATA_PATH,
    *,
    drop_corrupted: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Convenience helper: load raw CSV, apply baseline cleaning, and split train/test."""
    df = load_raw_data(path)
    X, y = clean_data(df, drop_corrupted=drop_corrupted)
    return get_train_test_split(X, y)
