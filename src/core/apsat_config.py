"""Frozen configuration dataclasses, column registry, feature sets, and segments for APSAT."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

# Source column -> snake_case name.
COLUMN_NAMES: dict[str, str] = {
    "Numero": "row_number", "id": "passenger_id", "Gender": "gender", "Customer Type": "customer_type", "Age": "age",
    "Type of Travel": "travel_type", "Class": "travel_class", "Flight Distance": "flight_distance",
    "Inflight wifi service": "wifi", "Departure/Arrival time convenient": "time_convenience",
    "Ease of Online booking": "online_booking", "Gate location": "gate_location", "Food and drink": "food_drink",
    "Online boarding": "online_boarding", "Seat comfort": "seat_comfort", "Inflight entertainment": "entertainment",
    "On-board service": "onboard_service", "Leg room service": "leg_room", "Baggage handling": "baggage",
    "Checkin service": "checkin", "Inflight service": "inflight_service", "Cleanliness": "cleanliness",
    "Departure Delay in Minutes": "departure_delay", "Arrival Delay in Minutes": "arrival_delay", "satisfaction": "satisfaction",
}
RATINGS: tuple[str, ...] = (
    "wifi", "time_convenience", "online_booking", "gate_location", "food_drink", "online_boarding", "seat_comfort",
    "entertainment", "onboard_service", "leg_room", "baggage", "checkin", "inflight_service", "cleanliness",
)
CATEGORIES: dict[str, tuple[str, ...]] = {
    "gender": ("Female", "Male"),
    "customer_type": ("Loyal Customer", "disloyal Customer"),
    "travel_type": ("Business travel", "Personal Travel"),
    "travel_class": ("Business", "Eco", "Eco Plus"),
    "satisfaction": ("neutral or dissatisfied", "satisfied"),
}
PROFILE: tuple[str, ...] = ("is_male", "is_loyal", "age", "is_business_trip", "is_business_class", "is_eco_plus")
OPERATIONS: tuple[str, ...] = ("log_flight_distance", "log_departure_delay", "log_arrival_delay")
# Feature-set name -> columns. Ratings come from the same questionnaire as the satisfaction answer.
FEATURE_SETS: dict[str, tuple[str, ...]] = {
    "Survey ratings + profile": (*RATINGS, *PROFILE, *OPERATIONS),
    "Survey ratings only": RATINGS,
    "Booking and flight data only": (*PROFILE, *OPERATIONS),
}
MODEL_NAMES: tuple[str, ...] = ("Logistic regression", "LightGBM")
SEGMENTS: tuple[str, ...] = ("Business trip, Business class", "Business trip, Economy", "Personal trip")
DELAY_BANDS: tuple[tuple[float, float, str], ...] = (
    (-1, 0, "On time"), (0, 15, "1-15 min"), (15, 60, "16-60 min"), (60, 180, "61-180 min"), (180, 1e9, "> 180 min"),
)


@dataclass(frozen=True)
class ApsatPathConfig:
    """Filesystem paths for the survey workbook, artifacts, and figures."""

    project_root: Path
    raw_workbook_path: Path
    artifacts_dir: Path
    images_dir: Path
    results_json_path: Path
    dashboard_html_path: Path


@dataclass(frozen=True)
class ApsatModelConfig:
    """Validity limits, cross-validation, and model settings."""

    max_rating: int = 5
    max_flight_distance: float = 5_000.0
    max_delay_minutes: float = 2_000.0
    n_folds: int = 5
    logit_c: float = 1.0
    lgbm_rounds: int = 400
    lgbm_learning_rate: float = 0.05
    lgbm_num_leaves: int = 63
    lgbm_min_child_samples: int = 40
    seed: int = 42


@dataclass(frozen=True)
class PlotThemeConfig:
    """Airline-service palette."""

    page_bg: str = "#F7F8FA"
    surface_bg: str = "#FFFFFF"
    navy: str = "#0F2942"
    teal: str = "#0F766E"
    amber: str = "#B45309"
    crimson: str = "#B91C1C"
    slate: str = "#475569"
    violet: str = "#7C3AED"
    dpi: int = 300


@dataclass(frozen=True)
class ApsatPipelineConfig:
    """Master immutable configuration for APSAT."""

    paths: ApsatPathConfig
    model: ApsatModelConfig
    theme: PlotThemeConfig

    @classmethod
    def create_default(cls, root_dir: Path) -> ApsatPipelineConfig:
        """Build default frozen configuration anchored at project root."""
        root = root_dir.resolve()
        artifacts = root / "artifacts"
        paths = ApsatPathConfig(
            project_root=root,
            raw_workbook_path=root / "data" / "raw" / "airline_passenger_satisfaction.xlsx",
            artifacts_dir=artifacts,
            images_dir=root / "images",
            results_json_path=artifacts / "results.json",
            dashboard_html_path=artifacts / "dashboard.html",
        )
        return cls(paths=paths, model=ApsatModelConfig(), theme=PlotThemeConfig())
