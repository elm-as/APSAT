"""Immutable domain contracts and custom exception for APSAT."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


class ApsatDataError(ValueError):
    """Raised when the survey workbook is missing or fails schema checks."""


@dataclass(frozen=True)
class SurveyRecords:
    """Raw answers (renamed, untouched), cleaned answers, and the audit of every row removed or value repaired."""

    raw: pd.DataFrame
    clean: pd.DataFrame
    audit_df: pd.DataFrame


@dataclass(frozen=True)
class ModelPredictions:
    """Out-of-fold satisfaction probabilities, one column per feature set and model."""

    probabilities: pd.DataFrame
    lgbm_gain: pd.Series


@dataclass(frozen=True)
class DriverResults:
    """Per-segment rating effects (log-odds per point), mean ratings, and simulated one-point improvements."""

    drivers_df: pd.DataFrame
    uplift_df: pd.DataFrame


@dataclass(frozen=True)
class ApsatEvaluationReport:
    """Correlation audit, discrimination by feature set, delay bands, segment summary, and rating-level cells."""

    correlation_df: pd.DataFrame
    discrimination_df: pd.DataFrame
    delay_df: pd.DataFrame
    segment_df: pd.DataFrame
    rating_cells_df: pd.DataFrame


@dataclass(frozen=True)
class ApsatVisualizationPayload:
    """Read-only bundle consumed by static PNG figures and the Plotly dashboard."""

    records: SurveyRecords
    predictions: ModelPredictions
    drivers: DriverResults
    evaluation: ApsatEvaluationReport
