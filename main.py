"""End-to-end CLI orchestrator for APSAT: survey audit, satisfaction prediction, drivers, and delay effects."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path

from src.core.apsat_config import FEATURE_SETS, ApsatPipelineConfig
from src.core.apsat_contracts import ApsatVisualizationPayload
from src.evaluation.satisfaction_evaluation import build_apsat_evaluation_report
from src.features.survey_features import build_survey_features
from src.ingestion.survey_loader import load_survey_records
from src.modeling.driver_analysis import analyze_drivers
from src.modeling.satisfaction_models import run_cross_validation
from src.visualization.apsat_plotly_dashboard import generate_apsat_dashboard
from src.visualization.apsat_static_figures import FIGURE_FILES, render_apsat_figures


def _auc(table, key: tuple[str, str]) -> float:
    """AUC of one (feature set, model) pair."""
    feature_set, model = key
    return float(table[(table["feature_set"] == feature_set) & (table["model"] == model)]["auc"].iloc[0])


def _primary_kpis(payload: ApsatVisualizationPayload) -> dict[str, float]:
    """Headline numbers quoted in the README and the hub."""
    evaluation, frame = payload.evaluation, payload.records.clean
    table, cells, delays = evaluation.discrimination_df, evaluation.rating_cells_df, evaluation.delay_df
    wifi_cells = cells[(cells["rating"] == "wifi") & cells["near_deterministic"]]
    overall = delays[delays["segment"] == "All passengers"].set_index("delay_band")["satisfied_pct"]
    return {
        "raw_mean_rating_correlation": float(evaluation.correlation_df["raw_file"].mean()),
        "clean_mean_rating_correlation": float(evaluation.correlation_df["cleaned"].mean()),
        "lgbm_auc_survey": _auc(table, ("Survey ratings + profile", "LightGBM")),
        "logit_auc_survey": _auc(table, ("Survey ratings + profile", "Logistic regression")),
        "lgbm_auc_booking_only": _auc(table, ("Booking and flight data only", "LightGBM")),
        "wifi_near_deterministic_share_pct": float(100 * wifi_cells["passengers"].sum() / len(frame)),
        "satisfied_on_time_pct": float(overall["On time"]),
        "satisfied_16_60_min_pct": float(overall["16-60 min"]),
    }


def _serialize_results(payload: ApsatVisualizationPayload, config: ApsatPipelineConfig) -> dict:
    """Serialize the audit, discrimination, drivers, delays, and segment tables."""
    records, evaluation, drivers = payload.records, payload.evaluation, payload.drivers
    return {
        "project": "APSAT",
        "dataset": {
            "source": "Airline Passenger Satisfaction survey (Kaggle, train split), Data sheet of the course workbook",
            "raw_rows": len(records.raw),
            "clean_rows": len(records.clean),
            "satisfied_pct": round(float(100 * (records.clean["satisfaction"] == "satisfied").mean()), 2),
            "feature_sets": {name: list(cols) for name, cols in FEATURE_SETS.items()},
        },
        "primary_kpis": {k: round(v, 4) for k, v in _primary_kpis(payload).items()},
        "audit": records.audit_df.to_dict(orient="records"),
        "discrimination": evaluation.discrimination_df.to_dict(orient="records"),
        "segments": evaluation.segment_df.to_dict(orient="records"),
        "delays": evaluation.delay_df.to_dict(orient="records"),
        "drivers": drivers.drivers_df.to_dict(orient="records"),
        "uplift_points": drivers.uplift_df.to_dict(orient="records"),
        "rating_cells": evaluation.rating_cells_df.to_dict(orient="records"),
        "rating_correlations": evaluation.correlation_df.to_dict(orient="records"),
        "lightgbm_gain_pct": payload.predictions.lgbm_gain.to_dict(),
        "hyperparameters": asdict(config.model),
        "figures": list(FIGURE_FILES),
    }


def execute_apsat_pipeline(config: ApsatPipelineConfig) -> dict:
    """Run all five APSAT stages and export JSON, PNG, and HTML artifacts."""
    print("[1/5] Loading the survey workbook (Data sheet) and auditing anomalies...")
    records = load_survey_records(config.paths.raw_workbook_path, config.model)

    print("[2/5] Building features: 'not applicable' ratings, profile flags, log delays, segments...")
    frame = build_survey_features(records.clean)

    print("[3/5] Stratified 5-fold CV: three feature sets x logistic regression and LightGBM (about 1 minute)...")
    predictions = run_cross_validation(frame, config.model)

    print("[4/5] Key drivers per segment, delay bands, rating cells, figures and dashboard...")
    drivers = analyze_drivers(frame, config.model)
    evaluation = build_apsat_evaluation_report(records, frame, predictions)
    payload = ApsatVisualizationPayload(records=records, predictions=predictions, drivers=drivers, evaluation=evaluation)
    render_apsat_figures(payload, config.theme, config.paths.images_dir)
    generate_apsat_dashboard(payload, config.theme, config.paths.dashboard_html_path)

    print("[5/5] Serializing artifacts/results.json...")
    output = _serialize_results(payload, config)
    config.paths.artifacts_dir.mkdir(parents=True, exist_ok=True)
    config.paths.results_json_path.write_text(json.dumps(output, indent=2, default=str), encoding="utf-8")
    return output


def main() -> None:
    """CLI entrypoint for APSAT."""
    config = ApsatPipelineConfig.create_default(Path(__file__).resolve().parent)
    kpis = execute_apsat_pipeline(config)["primary_kpis"]
    print(
        f"Completed APSAT | rating corr raw={kpis['raw_mean_rating_correlation']:.2f} clean={kpis['clean_mean_rating_correlation']:.2f} | "
        f"AUC survey={kpis['lgbm_auc_survey']:.3f} booking-only={kpis['lgbm_auc_booking_only']:.3f} | "
        f"wifi near-deterministic={kpis['wifi_near_deterministic_share_pct']:.1f}%"
    )


if __name__ == "__main__":
    main()
