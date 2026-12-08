"""Model features: ratings with 'not applicable' as missing, binary profile flags, log delays, and segments."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.core.apsat_config import FEATURE_SETS, RATINGS, SEGMENTS
from src.core.apsat_contracts import ApsatDataError


def assign_segment(frame: pd.DataFrame) -> pd.Series:
    """Three customer segments from the trip purpose and the cabin."""
    business_trip = frame["travel_type"] == "Business travel"
    business_class = frame["travel_class"] == "Business"
    segment = np.where(~business_trip, SEGMENTS[2], np.where(business_class, SEGMENTS[0], SEGMENTS[1]))
    return pd.Series(segment, index=frame.index)


def build_survey_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Add model features, the 0/1 target, and the segment to the cleaned answers."""
    out = frame.copy()
    out[list(RATINGS)] = out[list(RATINGS)].replace(0, np.nan)
    out["is_male"] = (out["gender"] == "Male").astype(int)
    out["is_loyal"] = (out["customer_type"] == "Loyal Customer").astype(int)
    out["is_business_trip"] = (out["travel_type"] == "Business travel").astype(int)
    out["is_business_class"] = (out["travel_class"] == "Business").astype(int)
    out["is_eco_plus"] = (out["travel_class"] == "Eco Plus").astype(int)
    out["log_flight_distance"] = np.log(out["flight_distance"])
    out["log_departure_delay"] = np.log1p(out["departure_delay"])
    out["log_arrival_delay"] = np.log1p(out["arrival_delay"])
    out["satisfied"] = (out["satisfaction"] == "satisfied").astype(int)
    out["segment"] = assign_segment(out)
    return out


def select_feature_set(frame: pd.DataFrame, name: str) -> pd.DataFrame:
    """Columns of one named feature set."""
    if name not in FEATURE_SETS:
        raise ApsatDataError(f"Unknown feature set: {name}")
    return frame[list(FEATURE_SETS[name])]
