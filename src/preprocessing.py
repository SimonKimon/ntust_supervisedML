"""Composable, leakage-free preprocessing and pipeline builders.

Scaling is intentionally disabled by default while the team finalizes per-model
scaling policies; an optional ``scaler`` hook is provided so scaling can be
plugged into any model's ``Pipeline`` later without changing call sites.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.pipeline import Pipeline

from .config import BINARY_COLUMNS


def build_preprocessor(
    *,
    drop_columns: Sequence[str] | None = None,
    scaler: BaseEstimator | None = None,
    scale_binary: bool = False,
    binary_columns: Sequence[str] = BINARY_COLUMNS,
) -> ColumnTransformer:
    """Build a DataFrame-preserving ``ColumnTransformer`` for inside a ``Pipeline``.

    Parameters
    ----------
    drop_columns:
        Optional feature names to drop inside CV folds (e.g., structurally
        collinear columns for unregularized linear regression).
    scaler:
        Optional scikit-learn scaler instance (e.g., ``StandardScaler()``).
        Defaults to ``None`` (no scaling applied).
    scale_binary:
        Only used when ``scaler`` is not ``None``. If ``False`` (default),
        pre-encoded 0/1 indicator columns in ``binary_columns`` are passed
        through unscaled while remaining numeric columns are scaled.
    binary_columns:
        Names of 0/1 indicator columns in the dataset.
    """
    dropped = list(drop_columns) if drop_columns else []
    transformers: list[tuple[str, object, object]] = []

    if dropped:
        transformers.append(("drop_cols", "drop", dropped))

    if scaler is None:
        remainder: object = "passthrough"
    elif scale_binary:
        remainder = scaler
    else:
        kept_binary = [c for c in binary_columns if c not in set(dropped)]
        if kept_binary:
            transformers.append(("binary_passthrough", "passthrough", kept_binary))
        remainder = scaler

    ct = ColumnTransformer(
        transformers=transformers,
        remainder=remainder,
        verbose_feature_names_out=False,
    )
    ct.set_output(transform="pandas")
    return ct


def wrap_target_log1p(estimator: BaseEstimator) -> TransformedTargetRegressor:
    """Wrap an estimator or ``Pipeline`` to train on ``log1p(shares)`` and predict on ``shares``."""
    return TransformedTargetRegressor(
        regressor=estimator,
        func=np.log1p,
        inverse_func=np.expm1,
    )


def build_model_pipeline(
    model: BaseEstimator,
    *,
    drop_columns: Sequence[str] | None = None,
    scaler: BaseEstimator | None = None,
    scale_binary: bool = False,
    log_target: bool = False,
) -> BaseEstimator:
    """Assemble a leakage-free ``Pipeline`` (optionally wrapped with ``log1p`` target transform).

    When ``log_target=True``, hyperparameter names in ``GridSearchCV`` take the
    prefix ``regressor__model__<param>``; otherwise ``model__<param>``.
    """
    preprocessor = build_preprocessor(
        drop_columns=drop_columns,
        scaler=scaler,
        scale_binary=scale_binary,
    )
    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )
    if log_target:
        return wrap_target_log1p(pipeline)
    return pipeline
