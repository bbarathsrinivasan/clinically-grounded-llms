"""Feature-space definitions for LifeSnaps PHQ-4 similarity mapping."""

from dataclasses import dataclass


DAY_KEYS = tuple(f"D{day}" for day in range(1, 8))


@dataclass(frozen=True)
class FeatureSpec:
    """Map one canonical feature between a reference source and LifeSnaps."""

    name: str
    reference_fields: tuple[str, ...]
    lifesnaps_fields: tuple[str, ...]
    confidence: str
    reference_scale: float = 1.0
    lifesnaps_scale: float = 1.0


GLOBEM_FEATURES = (
    FeatureSpec(
        name="sleep_duration_min",
        reference_fields=("sleep_duration_min",),
        lifesnaps_fields=("sleep_duration_min",),
        confidence="high",
    ),
    FeatureSpec(
        name="sleep_efficiency",
        reference_fields=("sleep_efficiency",),
        lifesnaps_fields=("sleep_efficiency",),
        confidence="high",
    ),
    FeatureSpec(
        name="wake_after_sleep_min",
        reference_fields=("wake_after_sleep_min",),
        lifesnaps_fields=("wake_after_sleep_min",),
        confidence="medium",
    ),
)


# These names describe the canonical weekly College Experience export that must
# be prepared before fitting. Active minutes are summed from the three matching
# LifeSnaps activity-intensity fields.
COLLEGE_FEATURES = (
    FeatureSpec(
        name="sleep_duration_min",
        reference_fields=("sleep_duration_min",),
        lifesnaps_fields=("sleep_duration_min",),
        confidence="high",
    ),
    FeatureSpec(
        name="steps",
        reference_fields=("steps",),
        lifesnaps_fields=("steps",),
        confidence="high",
    ),
    FeatureSpec(
        name="active_min",
        reference_fields=("active_min",),
        lifesnaps_fields=(
            "lightly_active_min",
            "moderately_active_min",
            "very_active_min",
        ),
        confidence="medium",
    ),
    FeatureSpec(
        name="sedentary_min",
        reference_fields=("sedentary_min",),
        lifesnaps_fields=("sedentary_min",),
        confidence="medium",
    ),
)


# The CED records in Dataset/anchored_phq4.json use sleep duration in hours.
# Their other fields have no direct equivalent in the current LifeSnaps export.
CED_FEATURES = (
    FeatureSpec(
        name="sleep_duration_hr",
        reference_fields=("sleep_duration",),
        lifesnaps_fields=("sleep_duration_min",),
        confidence="high",
        lifesnaps_scale=1 / 60,
    ),
)
