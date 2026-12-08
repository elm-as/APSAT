"""Standalone HTML5 Plotly passenger-satisfaction dashboard for APSAT."""

from __future__ import annotations

from pathlib import Path

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.core.apsat_config import RATINGS, SEGMENTS, PlotThemeConfig
from src.core.apsat_contracts import ApsatVisualizationPayload


def generate_apsat_dashboard(payload: ApsatVisualizationPayload, theme: PlotThemeConfig, output_path: Path) -> Path:
    """Build a self-contained dashboard: AUC by feature set, driver uplift heatmap, satisfaction by delay."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    table = payload.evaluation.discrimination_df
    uplift = payload.drivers.uplift_df.set_index("driver").loc[list(RATINGS), list(SEGMENTS)]
    delays = payload.evaluation.delay_df
    fig = make_subplots(rows=1, cols=3, subplot_titles=("ROC AUC by feature set", "Gain of one more rating point (pts %)", "Satisfied (%) by arrival delay"))
    for model in table["model"].unique():
        part = table[table["model"] == model]
        fig.add_trace(go.Bar(x=part["feature_set"], y=part["auc"], name=model), row=1, col=1)
    fig.add_trace(go.Heatmap(z=uplift.to_numpy(), x=list(SEGMENTS), y=list(RATINGS), colorscale="BrBG", zmid=0, name="Uplift"), row=1, col=2)
    for segment in delays["segment"].unique():
        part = delays[delays["segment"] == segment]
        fig.add_trace(go.Scatter(x=part["delay_band"], y=part["satisfied_pct"], name=segment, mode="lines+markers"), row=1, col=3)
    fig.update_layout(
        title="APSAT: Airline Passenger Satisfaction, Data Audit, Predictability and Service Priorities (103,893 passengers)",
        paper_bgcolor=theme.page_bg,
        plot_bgcolor=theme.surface_bg,
        height=720,
        barmode="group",
        font={"family": "Inter, Segoe UI, sans-serif", "color": theme.navy},
    )
    fig.write_html(output_path, include_plotlyjs="cdn")
    return output_path
