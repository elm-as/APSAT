"""Airline passenger survey ingestion: schema checks, anomaly audit, row removal, and arrival-delay repair."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.core.apsat_config import CATEGORIES, COLUMN_NAMES, RATINGS, ApsatModelConfig
from src.core.apsat_contracts import ApsatDataError, SurveyRecords

SHEET = "Data"
SOURCE_HINT = "Kaggle 'Airline Passenger Satisfaction' (train split); see the README for the source."


def read_survey_workbook(path: Path) -> pd.DataFrame:
    """Read the Data sheet and rename columns to snake_case."""
    if not path.exists():
        raise ApsatDataError(f"Missing {path.name}. Source: {SOURCE_HINT}")
    frame = pd.read_excel(path, sheet_name=SHEET)
    if tuple(frame.columns) != tuple(COLUMN_NAMES):
        raise ApsatDataError(f"Unexpected columns: {list(frame.columns)}")
    return frame.rename(columns=COLUMN_NAMES)


def flag_impossible_values(frame: pd.DataFrame, config: ApsatModelConfig) -> pd.Series:
    """True where a row holds a value outside its valid range or an unknown category label."""
    ratings = frame[list(RATINGS)]
    bad = ((ratings < 0) | (ratings > config.max_rating) | (ratings % 1 != 0)).any(axis=1)
    bad |= (frame["flight_distance"] <= 0) | (frame["flight_distance"] > config.max_flight_distance)
    for column in ("departure_delay", "arrival_delay"):
        bad |= (frame[column] < 0) | (frame[column] > config.max_delay_minutes)
    for column, labels in CATEGORIES.items():
        bad |= frame[column].notna() & ~frame[column].isin(labels)
    return bad


def audit_and_clean(raw: pd.DataFrame, config: ApsatModelConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Drop impossible and incomplete rows, fill missing arrival delays, and record every step."""
    impossible = flag_impossible_values(raw, config)
    required = raw.columns.drop("arrival_delay")
    incomplete = ~impossible & raw[required].isna().any(axis=1)
    clean = raw[~impossible & ~incomplete].copy()
    missing_arrival = clean["arrival_delay"].isna()
    # Arrival and departure delays correlate at 0.96; the departure delay is the closest known proxy.
    clean.loc[missing_arrival, "arrival_delay"] = clean.loc[missing_arrival, "departure_delay"]
    not_applicable = int((clean[list(RATINGS)] == 0).sum().sum())
    audit = pd.DataFrame([
        {"check": "Impossible value or unknown label (sentinel 1e8, 'MMMMM', 'XXXXXXXX')", "count": int(impossible.sum()), "action": "row removed"},
        {"check": "Missing target, category, rating, age, distance or departure delay", "count": int(incomplete.sum()), "action": "row removed"},
        {"check": "Missing arrival delay", "count": int(missing_arrival.sum()), "action": "filled with departure delay"},
        {"check": "Rating 0 ('not applicable' in the questionnaire)", "count": not_applicable, "action": "kept as missing, not as a low score"},
    ])
    return clean.reset_index(drop=True), audit


def load_survey_records(path: Path, config: ApsatModelConfig) -> SurveyRecords:
    """Raw renamed answers, cleaned answers, and the audit table."""
    raw = read_survey_workbook(path)
    clean, audit = audit_and_clean(raw, config)
    return SurveyRecords(raw=raw, clean=clean, audit_df=audit)
