"""Predictor comparison: after controlling for attention mass and position, does ShortConv-
derived local-coverage information have incremental predictive value for causal KV-eviction
regret? Three variants (attention-only, ShortConv-only, combined) are compared by held-out AUC
for predicting a "high regret" label, split by example id (never by token — tokens within one
example are correlated).

Deliberately simple models (logistic regression over standardized features), per the plan: start
cheap and interpretable, and only reach for something heavier once there's evidence the signal
itself is real.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

ATTENTION_FEATURES = ["attn_sum", "attn_max", "attn_topk_count", "position_frac"]
SHORTCONV_FEATURES = ["novelty", "deviation", "rms_b", "rms_c", "mean_abs_bc", "past_ratio"]


@dataclass
class PredictorResult:
    name: str
    features: list[str]
    auc: float
    n_train: int
    n_test: int


def make_high_regret_label(df: pd.DataFrame, regret_col: str = "kl", quantile: float = 0.75) -> pd.Series:
    """Binary label: is this (token, layer) pair's causal regret in the top `quantile` of the
    whole table? Framing as classification (rather than regressing the raw, heavy-tailed regret
    value) keeps the held-out metric (AUC) simple to interpret and robust to outliers."""
    threshold = df[regret_col].quantile(quantile)
    return (df[regret_col] >= threshold).astype(int)


def _fit_and_score(
    df: pd.DataFrame, feature_cols: list[str], label_col: str, group_col: str, seed: int
) -> tuple[float, int, int]:
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=seed)
    train_idx, test_idx = next(splitter.split(df, groups=df[group_col]))
    train, test = df.iloc[train_idx], df.iloc[test_idx]

    if train[label_col].nunique() < 2 or test[label_col].nunique() < 2:
        return float("nan"), len(train), len(test)

    scaler = StandardScaler()
    x_train = scaler.fit_transform(train[feature_cols].values)
    x_test = scaler.transform(test[feature_cols].values)

    model = LogisticRegression(max_iter=1000)
    model.fit(x_train, train[label_col].values)
    scores = model.predict_proba(x_test)[:, 1]
    auc = roc_auc_score(test[label_col].values, scores)
    return auc, len(train), len(test)


def compare_predictors(
    df: pd.DataFrame,
    label_col: str = "high_regret",
    group_col: str = "example_id",
    seed: int = 0,
) -> list[PredictorResult]:
    """Trains and held-out-evaluates the 3 feature-set variants; returns one PredictorResult per
    variant, in the order attention_only, shortconv_only, combined."""
    variants = {
        "attention_only": ATTENTION_FEATURES,
        "shortconv_only": SHORTCONV_FEATURES,
        "combined": ATTENTION_FEATURES + SHORTCONV_FEATURES,
    }
    results = []
    for name, cols in variants.items():
        auc, n_train, n_test = _fit_and_score(df, cols, label_col, group_col, seed)
        results.append(PredictorResult(name=name, features=cols, auc=auc, n_train=n_train, n_test=n_test))
    return results


def fit_combined_scorer(
    df: pd.DataFrame, label_col: str = "high_regret"
) -> tuple[LogisticRegression, StandardScaler]:
    """Fits the combined-feature model on the *entire* table (no held-out split) — used to then
    score every token position in an example for the layer-sweep Pareto comparison (figure 6),
    not to report a generalization metric (that's what compare_predictors is for)."""
    scaler = StandardScaler()
    x = scaler.fit_transform(df[ATTENTION_FEATURES + SHORTCONV_FEATURES].values)
    model = LogisticRegression(max_iter=1000)
    model.fit(x, df[label_col].values)
    return model, scaler
