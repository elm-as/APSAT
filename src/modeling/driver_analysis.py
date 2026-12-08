"""Key-driver analysis per segment: rating effects, mean ratings, and simulated one-point improvements."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.core.apsat_config import FEATURE_SETS, RATINGS, SEGMENTS, ApsatModelConfig
from src.core.apsat_contracts import DriverResults
from src.modeling.satisfaction_models import build_lgbm_model, build_logistic_model

FULL_SET = "Survey ratings + profile"


def estimate_rating_effects(segment: pd.DataFrame, config: ApsatModelConfig) -> pd.Series:
    """Log-odds change per rating point, from a logistic regression on all ratings and log delays."""
    columns = [*RATINGS, "log_arrival_delay"]
    model = build_logistic_model(config).fit(segment[columns], segment["satisfied"])
    scale = model.named_steps["standardscaler"].scale_[: len(columns)]
    coefficients = model.named_steps["logisticregression"].coef_[0][: len(columns)] / scale
    return pd.Series(coefficients, index=columns)


def simulate_rating_uplift(model, segment: pd.DataFrame, max_rating: int) -> pd.Series:
    """Change in mean predicted satisfaction (points of %) if each rating rose by one point, capped at the top."""
    features = segment[list(FEATURE_SETS[FULL_SET])]
    base = model.predict_proba(features)[:, 1].mean()
    uplift = {}
    for rating in RATINGS:
        shifted = features.copy()
        shifted[rating] = (shifted[rating] + 1).clip(upper=max_rating)
        uplift[rating] = 100 * (model.predict_proba(shifted)[:, 1].mean() - base)
    return pd.Series(uplift)


def analyze_drivers(frame: pd.DataFrame, config: ApsatModelConfig) -> DriverResults:
    """Effects, mean ratings, and uplifts per segment; the uplift model is one LightGBM fitted on all passengers."""
    model = build_lgbm_model(config).fit(frame[list(FEATURE_SETS[FULL_SET])], frame["satisfied"])
    drivers, uplifts = [], []
    for name in SEGMENTS:
        segment = frame[frame["segment"] == name]
        effects = estimate_rating_effects(segment, config)
        drivers.append(pd.DataFrame({
            "segment": name, "driver": effects.index, "log_odds_per_point": effects.to_numpy(),
            "mean_rating": [segment[c].mean() if c in RATINGS else np.nan for c in effects.index],
            "not_applicable_pct": [100 * segment[c].isna().mean() if c in RATINGS else np.nan for c in effects.index],
        }))
        uplifts.append(simulate_rating_uplift(model, segment, config.max_rating).rename(name))
    uplift = pd.concat(uplifts, axis=1).rename_axis("driver").reset_index()
    return DriverResults(drivers_df=pd.concat(drivers, ignore_index=True).round(4), uplift_df=uplift.round(3))
