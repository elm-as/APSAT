"""Satisfaction classifiers and out-of-fold predictions for every feature set."""

from __future__ import annotations

from itertools import product

import lightgbm as lgb
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.core.apsat_config import FEATURE_SETS, MODEL_NAMES, ApsatModelConfig
from src.core.apsat_contracts import ModelPredictions
from src.features.survey_features import select_feature_set

RUNS = tuple(f"{feature_set} | {model}" for feature_set, model in product(FEATURE_SETS, MODEL_NAMES))


def build_logistic_model(config: ApsatModelConfig):
    """Median imputation with missing-value flags, scaling, and L2 logistic regression."""
    return make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True),
        StandardScaler(),
        LogisticRegression(C=config.logit_c, max_iter=2000),
    )


def build_lgbm_model(config: ApsatModelConfig) -> lgb.LGBMClassifier:
    """Gradient-boosted trees; missing ratings are handled natively."""
    return lgb.LGBMClassifier(
        n_estimators=config.lgbm_rounds,
        learning_rate=config.lgbm_learning_rate,
        num_leaves=config.lgbm_num_leaves,
        min_child_samples=config.lgbm_min_child_samples,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        random_state=config.seed,
        verbose=-1,
    )


def build_model(model_name: str, config: ApsatModelConfig):
    """Unfitted model by name."""
    return build_logistic_model(config) if model_name == MODEL_NAMES[0] else build_lgbm_model(config)


def run_cross_validation(frame: pd.DataFrame, config: ApsatModelConfig) -> ModelPredictions:
    """Stratified out-of-fold probabilities for every (feature set, model) run, and mean LightGBM gains."""
    folds = StratifiedKFold(n_splits=config.n_folds, shuffle=True, random_state=config.seed)
    out = pd.DataFrame(index=frame.index, columns=list(RUNS), dtype=float)
    gains = []
    for train_idx, test_idx in folds.split(frame, frame["satisfied"]):
        train, test = frame.iloc[train_idx], frame.iloc[test_idx]
        for run in RUNS:
            feature_set, model_name = run.split(" | ")
            model = build_model(model_name, config).fit(select_feature_set(train, feature_set), train["satisfied"])
            out.loc[test.index, run] = model.predict_proba(select_feature_set(test, feature_set))[:, 1]
            if run == RUNS[1]:
                gains.append(pd.Series(model.booster_.feature_importance("gain"), index=FEATURE_SETS[feature_set]))
    mean_gain = pd.concat(gains, axis=1).mean(axis=1)
    return ModelPredictions(probabilities=out, lgbm_gain=(100 * mean_gain / mean_gain.sum()).round(2).sort_values(ascending=False))
