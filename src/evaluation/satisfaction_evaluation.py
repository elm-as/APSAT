"""Correlation audit, discrimination by feature set, satisfaction by delay band, and segment summary."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, average_precision_score, brier_score_loss, roc_auc_score

from src.core.apsat_config import DELAY_BANDS, RATINGS, SEGMENTS
from src.core.apsat_contracts import ApsatEvaluationReport, ModelPredictions, SurveyRecords


def compare_rating_correlations(records: SurveyRecords) -> pd.DataFrame:
    """Every pairwise Pearson correlation between ratings on the raw file and on the cleaned file."""
    raw = records.raw[list(RATINGS)].apply(pd.to_numeric, errors="coerce").corr()
    clean = records.clean[list(RATINGS)].replace(0, np.nan).corr()
    upper = np.triu(np.ones(raw.shape, dtype=bool), k=1)
    pairs = raw.where(upper).stack().rename("raw_file").to_frame().join(clean.where(upper).stack().rename("cleaned"))
    return pairs.rename_axis(["rating_a", "rating_b"]).reset_index().round(4)


def summarize_discrimination(frame: pd.DataFrame, predictions: ModelPredictions) -> pd.DataFrame:
    """AUC, average precision, Brier score, and accuracy at 0.5 for every run."""
    target = frame["satisfied"]
    rows = []
    for run in predictions.probabilities.columns:
        probability = predictions.probabilities[run]
        feature_set, model = run.split(" | ")
        rows.append({
            "feature_set": feature_set, "model": model,
            "auc": float(roc_auc_score(target, probability)),
            "pr_auc": float(average_precision_score(target, probability)),
            "brier": float(brier_score_loss(target, probability)),
            "accuracy_pct": float(100 * accuracy_score(target, probability >= 0.5)),
        })
    return pd.DataFrame(rows).round(4)


def summarize_delays(frame: pd.DataFrame) -> pd.DataFrame:
    """Satisfaction rate by arrival-delay band, overall and per segment."""
    edges = [low for low, _, _ in DELAY_BANDS] + [DELAY_BANDS[-1][1]]
    bands = pd.cut(frame["arrival_delay"], bins=edges, labels=[label for _, _, label in DELAY_BANDS])
    rows = []
    for name, part in (("All passengers", frame), *((s, frame[frame["segment"] == s]) for s in SEGMENTS)):
        grouped = part.groupby(bands.loc[part.index], observed=False)["satisfied"]
        rows += [{"segment": name, "delay_band": band, "passengers": int(n), "satisfied_pct": float(100 * rate)}
                 for band, n, rate in zip(grouped.size().index, grouped.size(), grouped.mean())]
    return pd.DataFrame(rows).round(2)


def summarize_segments(frame: pd.DataFrame) -> pd.DataFrame:
    """Passengers, satisfaction rate, and profile of each segment."""
    grouped = frame.groupby("segment")
    table = pd.DataFrame({
        "passengers": grouped.size(),
        "satisfied_pct": 100 * grouped["satisfied"].mean(),
        "loyal_pct": 100 * grouped["is_loyal"].mean(),
        "mean_age": grouped["age"].mean(),
        "median_distance": grouped["flight_distance"].median(),
    }).loc[list(SEGMENTS)]
    return table.rename_axis("segment").reset_index().round(2)


def summarize_rating_cells(frame: pd.DataFrame) -> pd.DataFrame:
    """Satisfaction rate in every (segment, rating, level) cell; level 0 is 'not applicable'.

    A cell whose rate is at most 1% or at least 99% is flagged as near-deterministic.
    """
    rows = []
    for rating in RATINGS:
        levels = frame[rating].fillna(0).astype(int)
        grouped = frame.groupby(["segment", levels])["satisfied"].agg(["size", "mean"])
        rows += [{"rating": rating, "segment": seg, "level": int(level), "passengers": int(n), "satisfied_pct": float(100 * rate)}
                 for (seg, level), n, rate in zip(grouped.index, grouped["size"], grouped["mean"])]
    table = pd.DataFrame(rows)
    table["near_deterministic"] = (table["satisfied_pct"] <= 1) | (table["satisfied_pct"] >= 99)
    return table.round(2)


def build_apsat_evaluation_report(records: SurveyRecords, frame: pd.DataFrame, predictions: ModelPredictions) -> ApsatEvaluationReport:
    """Assemble every evaluation table."""
    return ApsatEvaluationReport(
        correlation_df=compare_rating_correlations(records),
        discrimination_df=summarize_discrimination(frame, predictions),
        delay_df=summarize_delays(frame),
        segment_df=summarize_segments(frame),
        rating_cells_df=summarize_rating_cells(frame),
    )
