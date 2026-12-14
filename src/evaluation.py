"""Standardized regression evaluation (original & log1p scales) and CSV result logging."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.compose import TransformedTargetRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline

from .config import METRICS_CSV_PATH

METRICS_COLUMNS: tuple[str, ...] = (
    "model_name",
    "target_transform",
    "n_features",
    "cv_scoring",
    "cv_best_score",
    "cv_score_std",
    "test_mae",
    "test_rmse",
    "test_r2",
    "test_adj_r2",
    "test_log_mae",
    "test_log_rmse",
    "test_log_r2",
    "test_log_adj_r2",
    "best_params",
    "explainability_method",
    "notes",
)


def adjusted_r2_score(r2: float, n_samples: int, n_features: int) -> float:
    """Compute Adjusted R² = 1 - (1 - R²) * (n - 1) / (n - p - 1)."""
    if n_features < 1:
        raise ValueError(f"n_features must be >= 1, got {n_features}.")
    if n_samples <= n_features + 1:
        raise ValueError(
            f"Adjusted R² requires n_samples > n_features + 1 "
            f"(got n_samples={n_samples}, n_features={n_features})."
        )
    return float(1.0 - (1.0 - r2) * (n_samples - 1) / (n_samples - n_features - 1))


def compute_regression_metrics(
    y_true: pd.Series | np.ndarray,
    y_pred: pd.Series | np.ndarray,
    n_features: int,
) -> dict[str, float]:
    """Compute MAE, RMSE, R², and Adjusted R² on a single target scale."""
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)

    mae = float(mean_absolute_error(y_true_arr, y_pred_arr))
    rmse = float(np.sqrt(mean_squared_error(y_true_arr, y_pred_arr)))
    r2 = float(r2_score(y_true_arr, y_pred_arr))
    adj_r2 = adjusted_r2_score(r2=r2, n_samples=len(y_true_arr), n_features=n_features)

    return {
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "adj_r2": adj_r2,
    }


def compute_dual_scale_metrics(
    y_true_raw: pd.Series | np.ndarray,
    y_pred_raw: pd.Series | np.ndarray,
    n_features: int,
) -> dict[str, float]:
    """Compute MAE, RMSE, R², and Adjusted R² on both raw ``shares`` and ``log1p(shares)``.

    Negative raw predictions (possible with unconstrained linear/kernel models)
    are clipped at ``0.0`` prior to ``np.log1p`` since share counts are non-negative.
    """
    y_true_arr = np.asarray(y_true_raw, dtype=float)
    y_pred_arr = np.asarray(y_pred_raw, dtype=float)

    raw_metrics = compute_regression_metrics(y_true_arr, y_pred_arr, n_features=n_features)

    y_true_log = np.log1p(np.maximum(y_true_arr, 0.0))
    y_pred_log = np.log1p(np.maximum(y_pred_arr, 0.0))
    log_metrics = compute_regression_metrics(y_true_log, y_pred_log, n_features=n_features)

    return {
        "test_mae": raw_metrics["mae"],
        "test_rmse": raw_metrics["rmse"],
        "test_r2": raw_metrics["r2"],
        "test_adj_r2": raw_metrics["adj_r2"],
        "test_log_mae": log_metrics["mae"],
        "test_log_rmse": log_metrics["rmse"],
        "test_log_r2": log_metrics["r2"],
        "test_log_adj_r2": log_metrics["adj_r2"],
    }


def infer_n_features(estimator: BaseEstimator, X: pd.DataFrame) -> int:
    """Infer the effective number of features entering the final regressor."""
    est: Any = estimator.best_estimator_ if isinstance(estimator, GridSearchCV) else estimator
    if isinstance(est, TransformedTargetRegressor):
        est = getattr(est, "regressor_", est.regressor)

    if isinstance(est, Pipeline) and len(est.steps) > 1:
        transformed = est[:-1].transform(X.iloc[:1])
        return int(transformed.shape[1])

    return int(X.shape[1])


def log_metrics(
    record: dict[str, Any],
    csv_path: str | Path = METRICS_CSV_PATH,
) -> pd.DataFrame:
    """Upsert a model evaluation record into ``results/metrics.csv``.

    Rows are uniquely keyed by ``(model_name, target_transform)`` so re-running
    an experiment updates its row in place without creating duplicates.
    """
    missing = [col for col in ("model_name", "target_transform") if col not in record]
    if missing:
        raise KeyError(f"Record is missing required key column(s): {missing}")

    row = {col: record.get(col, np.nan) for col in METRICS_COLUMNS}
    if isinstance(row["best_params"], dict):
        row["best_params"] = json.dumps(row["best_params"], sort_keys=True, default=str)

    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    new_df = pd.DataFrame([row], columns=list(METRICS_COLUMNS))
    if path.exists() and path.stat().st_size > 0:
        existing = pd.read_csv(path)
        for col in METRICS_COLUMNS:
            if col not in existing.columns:
                existing[col] = np.nan
        existing = existing[list(METRICS_COLUMNS)]
        mask = (
            (existing["model_name"].astype(str) == str(row["model_name"]))
            & (existing["target_transform"].astype(str) == str(row["target_transform"]))
        )
        combined = pd.concat([existing.loc[~mask], new_df], ignore_index=True)
    else:
        combined = new_df

    combined.to_csv(path, index=False)
    return combined


def evaluate_and_log(
    estimator: BaseEstimator,
    X_test: pd.DataFrame,
    y_test: pd.Series | np.ndarray,
    *,
    model_name: str,
    n_features: int | None = None,
    target_transform: str | None = None,
    best_params: dict[str, Any] | str | None = None,
    cv_scoring: str | None = None,
    cv_best_score: float | None = None,
    cv_score_std: float | None = None,
    explainability_method: str = "",
    notes: str = "",
    csv_path: str | Path = METRICS_CSV_PATH,
    save: bool = True,
) -> dict[str, Any]:
    """Evaluate a fitted estimator (or ``GridSearchCV``) on ``X_test`` and log to CSV.

    Assumes ``estimator.predict(X_test)`` outputs predictions on the original
    ``shares`` scale (which holds automatically for both untransformed models
    and models wrapped via :func:`src.preprocessing.wrap_target_log1p`).
    """
    fitted_est: Any = estimator
    if isinstance(estimator, GridSearchCV):
        fitted_est = estimator.best_estimator_
        if best_params is None:
            best_params = estimator.best_params_
        if cv_scoring is None:
            cv_scoring = str(estimator.scoring or "estimator_default")
        if cv_best_score is None:
            cv_best_score = float(estimator.best_score_)
        if cv_score_std is None and hasattr(estimator, "cv_results_"):
            cv_score_std = float(
                estimator.cv_results_["std_test_score"][estimator.best_index_]
            )

    if target_transform is None:
        target_transform = (
            "log1p" if isinstance(fitted_est, TransformedTargetRegressor) else "none"
        )

    effective_features = (
        n_features if n_features is not None else infer_n_features(estimator, X_test)
    )
    y_pred_raw = estimator.predict(X_test)
    dual_metrics = compute_dual_scale_metrics(
        y_true_raw=y_test,
        y_pred_raw=y_pred_raw,
        n_features=effective_features,
    )

    record: dict[str, Any] = {
        "model_name": model_name,
        "target_transform": target_transform,
        "n_features": effective_features,
        "cv_scoring": cv_scoring or "",
        "cv_best_score": cv_best_score if cv_best_score is not None else np.nan,
        "cv_score_std": cv_score_std if cv_score_std is not None else np.nan,
        **dual_metrics,
        "best_params": (
            json.dumps(best_params, sort_keys=True, default=str)
            if isinstance(best_params, dict)
            else (best_params or "")
        ),
        "explainability_method": explainability_method,
        "notes": notes,
    }

    if save:
        log_metrics(record, csv_path=csv_path)

    return record
