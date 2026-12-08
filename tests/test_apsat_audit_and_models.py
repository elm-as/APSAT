"""Unit tests for APSAT anomaly audit, feature building, feature sets, rating cells, and uplift simulation."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src.core.apsat_config import FEATURE_SETS, RATINGS, ApsatModelConfig
from src.core.apsat_contracts import ApsatDataError
from src.evaluation.satisfaction_evaluation import summarize_rating_cells
from src.features.survey_features import build_survey_features, select_feature_set
from src.ingestion.survey_loader import audit_and_clean, flag_impossible_values
from src.modeling.driver_analysis import FULL_SET, simulate_rating_uplift
from src.modeling.satisfaction_models import build_lgbm_model

CONFIG = ApsatModelConfig()


def _answers(n: int = 300) -> pd.DataFrame:
    """Synthetic renamed answers with every column the pipeline reads."""
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({r: rng.integers(0, 6, n).astype(float) for r in RATINGS})
    frame = frame.assign(
        row_number=np.arange(n, dtype=float), passenger_id=np.arange(n, dtype=float) + 1000,
        gender=rng.choice(["Female", "Male"], n), customer_type=rng.choice(["Loyal Customer", "disloyal Customer"], n),
        age=rng.integers(7, 86, n).astype(float), travel_type=rng.choice(["Business travel", "Personal Travel"], n),
        travel_class=rng.choice(["Business", "Eco", "Eco Plus"], n), flight_distance=rng.integers(31, 4983, n).astype(float),
        departure_delay=rng.integers(0, 200, n).astype(float), arrival_delay=rng.integers(0, 200, n).astype(float),
    )
    frame["satisfaction"] = np.where(frame["wifi"] >= 4, "satisfied", "neutral or dissatisfied")
    return frame


def test_impossible_values_are_flagged() -> None:
    frame = _answers()
    frame.loc[0, "wifi"] = 1e8
    frame.loc[1, "travel_class"] = "XXXXXXXX"
    frame.loc[2, "flight_distance"] = 1e11
    frame.loc[3, "gender"] = "MMMMM"
    flags = flag_impossible_values(frame, CONFIG)
    assert flags.iloc[:4].all() and not flags.iloc[4:].any()


def test_audit_removes_rows_and_fills_arrival_delay() -> None:
    frame = _answers()
    frame.loc[0, "wifi"] = 1e8
    frame.loc[1, "satisfaction"] = np.nan
    frame.loc[2, "arrival_delay"] = np.nan
    clean, audit = audit_and_clean(frame, CONFIG)
    assert len(clean) == len(frame) - 2
    assert clean["arrival_delay"].notna().all()
    assert audit["count"].tolist()[:3] == [1, 1, 1]


def test_zero_rating_becomes_missing_and_flags_are_binary() -> None:
    features = build_survey_features(_answers())
    assert (features[list(RATINGS)] == 0).sum().sum() == 0
    assert features[list(RATINGS)].isna().any().any()
    for column in ("is_male", "is_loyal", "is_business_trip", "is_business_class", "is_eco_plus", "satisfied"):
        assert set(features[column].unique()) <= {0, 1}


def test_booking_set_excludes_survey_ratings() -> None:
    assert not set(FEATURE_SETS["Booking and flight data only"]) & set(RATINGS)
    with pytest.raises(ApsatDataError):
        select_feature_set(build_survey_features(_answers()), "Everything")


def test_rating_cells_flag_deterministic_levels() -> None:
    features = build_survey_features(_answers())
    cells = summarize_rating_cells(features)
    wifi = cells[cells["rating"] == "wifi"]
    assert wifi.loc[wifi["level"] >= 4, "near_deterministic"].all()
    assert wifi["passengers"].sum() == len(features)


def test_uplift_is_capped_and_positive_for_the_rule() -> None:
    features = build_survey_features(_answers(600))
    model = build_lgbm_model(replace(CONFIG, lgbm_rounds=30, lgbm_min_child_samples=5))
    model.fit(features[list(FEATURE_SETS[FULL_SET])], features["satisfied"])
    uplift = simulate_rating_uplift(model, features, CONFIG.max_rating)
    assert uplift["wifi"] > 0
    assert set(uplift.index) == set(RATINGS)
