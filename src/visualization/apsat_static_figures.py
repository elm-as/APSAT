"""300 DPI static Matplotlib figures for APSAT data audit, predictability, drivers, and the wifi pattern."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.core.apsat_config import DELAY_BANDS, FEATURE_SETS, MODEL_NAMES, RATINGS, SEGMENTS, PlotThemeConfig
from src.core.apsat_contracts import ApsatVisualizationPayload

FIGURE_FILES: tuple[str, ...] = (
    "apsat_audit_predictability.png",
    "apsat_driver_priorities.png",
    "apsat_wifi_rule_delays.png",
)
LABELS: dict[str, str] = {r: r.replace("_", " ").capitalize() for r in RATINGS}


def _style_axis(ax: plt.Axes, theme: PlotThemeConfig) -> None:
    """Apply clean service-analytics styling."""
    ax.set_facecolor(theme.surface_bg)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.45, color="#CBD5E1")


def _save(fig: plt.Figure, theme: PlotThemeConfig, out_path: Path) -> None:
    """Tight-layout, save at report DPI, and release memory."""
    fig.tight_layout()
    fig.savefig(out_path, dpi=theme.dpi, bbox_inches="tight")
    plt.close(fig)


def _segment_colors(theme: PlotThemeConfig) -> dict[str, str]:
    """One color per segment."""
    return dict(zip(SEGMENTS, (theme.navy, theme.teal, theme.amber)))


def _plot_audit(payload: ApsatVisualizationPayload, theme: PlotThemeConfig, out_path: Path) -> None:
    """Pairwise rating correlations on the raw vs cleaned file, and AUC by feature set and model."""
    pairs = payload.evaluation.correlation_df
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.5), facecolor=theme.page_bg)
    axes[0].scatter(pairs["cleaned"], pairs["raw_file"], color=theme.crimson, s=22, label="Raw file (one sentinel row)")
    axes[0].scatter(pairs["cleaned"], pairs["cleaned"], color=theme.teal, s=22, label="Cleaned file")
    axes[0].plot([-0.1, 1.05], [-0.1, 1.05], color="black", linewidth=0.7, linestyle=":")
    axes[0].set_xlabel("Correlation between two ratings, cleaned file")
    axes[0].set_ylabel("Same correlation, as computed")
    axes[0].set_title("One Planted Row Sets All 91 Rating Correlations to 1.00", fontweight="bold", color=theme.navy)
    axes[0].legend(frameon=False, fontsize=8, loc="center right")
    table = payload.evaluation.discrimination_df
    pos = np.arange(len(FEATURE_SETS))
    for k, (model, color) in enumerate(zip(MODEL_NAMES, (theme.slate, theme.teal))):
        values = table[table["model"] == model].set_index("feature_set").loc[list(FEATURE_SETS), "auc"]
        bars = axes[1].bar(pos + (k - 0.5) * 0.36, values, width=0.36, color=color, label=model)
        axes[1].bar_label(bars, fmt="%.3f", fontsize=8, padding=2)
    axes[1].set_xticks(pos)
    axes[1].set_xticklabels(list(FEATURE_SETS))
    axes[1].set_ylim(0.75, 1.02)
    axes[1].set_ylabel("ROC AUC (stratified 5-fold CV)")
    axes[1].set_title("Ratings From the Same Survey Predict Almost Perfectly", fontweight="bold", color=theme.navy)
    axes[1].legend(frameon=False, fontsize=8, loc="upper right")
    for ax in axes:
        _style_axis(ax, theme)
    _save(fig, theme, out_path)


def _plot_drivers(payload: ApsatVisualizationPayload, theme: PlotThemeConfig, out_path: Path) -> None:
    """Simulated satisfaction gain of one more rating point, by segment, and gain against the current mean rating."""
    uplift = payload.drivers.uplift_df.set_index("driver").loc[list(RATINGS), list(SEGMENTS)]
    drivers = payload.drivers.drivers_df
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.4), facecolor=theme.page_bg, gridspec_kw={"width_ratios": [1, 1.1]})
    image = axes[0].imshow(uplift.to_numpy(), cmap="BrBG", vmin=-20, vmax=20, aspect="auto")
    for (i, j), value in np.ndenumerate(uplift.to_numpy()):
        axes[0].text(j, i, f"{value:+.1f}", ha="center", va="center", fontsize=8, color="white" if abs(value) > 10 else "black")
    axes[0].set_xticks(range(len(SEGMENTS)))
    axes[0].set_xticklabels([s.replace(", ", ",\n") for s in SEGMENTS], fontsize=8)
    axes[0].set_yticks(range(len(RATINGS)))
    axes[0].set_yticklabels([LABELS[r] for r in RATINGS], fontsize=8)
    fig.colorbar(image, ax=axes[0], label="Change in satisfied share (points of %)")
    axes[0].set_title("If Every Passenger Gave One More Point", fontweight="bold", color=theme.navy)
    colors = _segment_colors(theme)
    for segment in SEGMENTS:
        part = drivers[(drivers["segment"] == segment) & drivers["driver"].isin(RATINGS)].set_index("driver").loc[list(RATINGS)]
        gains = uplift[segment]
        axes[1].scatter(part["mean_rating"], gains, color=colors[segment], s=40, label=segment)
        for k, rating in enumerate(gains[gains > 2.5].sort_values().index):
            axes[1].annotate(LABELS[rating], (part.loc[rating, "mean_rating"], gains[rating]), fontsize=7.5,
                             xytext=(4, 3 if k % 2 else -10), textcoords="offset points")
    axes[1].axhline(0, color="black", linewidth=0.7)
    axes[1].set_xlabel("Mean rating today (1 to 5, 'not applicable' excluded)")
    axes[1].set_ylabel("Simulated gain (points of %)")
    axes[1].set_title("Priorities: Low Scores With a Large Gain", fontweight="bold", color=theme.navy)
    axes[1].legend(frameon=False, fontsize=8, loc="upper right")
    _style_axis(axes[1], theme)
    _save(fig, theme, out_path)


def _plot_wifi_and_delays(payload: ApsatVisualizationPayload, theme: PlotThemeConfig, out_path: Path) -> None:
    """Satisfaction by wifi rating per segment, and by arrival-delay band per segment."""
    cells = payload.evaluation.rating_cells_df
    wifi = cells[cells["rating"] == "wifi"]
    colors = _segment_colors(theme)
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.5), facecolor=theme.page_bg)
    levels = np.arange(6)
    for k, segment in enumerate(SEGMENTS):
        part = wifi[wifi["segment"] == segment].set_index("level").reindex(levels)
        axes[0].bar(levels + (k - 1) * 0.27, part["satisfied_pct"], width=0.27, color=colors[segment], label=segment)
    axes[0].set_xticks(levels)
    axes[0].set_xticklabels(["0 (n/a)", "1", "2", "3", "4", "5"])
    axes[0].set_xlabel("Inflight wifi rating")
    axes[0].set_ylabel("Satisfied passengers (%)")
    axes[0].set_title("Too Clean for a Real Survey: Satisfaction by Wifi Rating", fontweight="bold", color=theme.navy)
    axes[0].legend(frameon=False, fontsize=8, loc="upper center")
    axes[0].set_ylim(0, 115)
    delays = payload.evaluation.delay_df
    bands = [label for _, _, label in DELAY_BANDS]
    for segment in ("All passengers", *SEGMENTS):
        part = delays[delays["segment"] == segment].set_index("delay_band").loc[bands]
        axes[1].plot(bands, part["satisfied_pct"], marker="o", color=colors.get(segment, "black"),
                     linewidth=2.2 if segment == "All passengers" else 1.4, label=segment)
    axes[1].set_xlabel("Arrival delay")
    axes[1].set_ylabel("Satisfied passengers (%)")
    axes[1].set_title("Delays Cost Most in the First Hour", fontweight="bold", color=theme.navy)
    axes[1].legend(frameon=False, fontsize=8, loc="upper right")
    for ax in axes:
        _style_axis(ax, theme)
    _save(fig, theme, out_path)


def render_apsat_figures(payload: ApsatVisualizationPayload, theme: PlotThemeConfig, images_dir: Path) -> tuple[Path, ...]:
    """Render all APSAT static figures at 300 DPI and return their paths."""
    images_dir.mkdir(parents=True, exist_ok=True)
    renderers = (_plot_audit, _plot_drivers, _plot_wifi_and_delays)
    paths = tuple(images_dir / name for name in FIGURE_FILES)
    for renderer, path in zip(renderers, paths):
        renderer(payload, theme, path)
    return paths
