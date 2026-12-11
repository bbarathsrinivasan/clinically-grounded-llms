"""Extract complete seven-day mean feature vectors from weekly records."""

from __future__ import annotations

import numpy as np

from feature_config import DAY_KEYS, FeatureSpec


def weekly_vector(
    record: dict, specs: tuple[FeatureSpec, ...], side: str
) -> np.ndarray | None:
    """Return feature means only when every required daily value is present."""
    if side not in {"reference", "lifesnaps"}:
        raise ValueError("side must be 'reference' or 'lifesnaps'")

    means = []
    for spec in specs:
        fields = spec.reference_fields if side == "reference" else spec.lifesnaps_fields
        days = []
        for day in DAY_KEYS:
            parts = []
            for field in fields:
                values = record.get(field)
                value = values.get(day) if isinstance(values, dict) else None
                if (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not np.isfinite(value)
                ):
                    return None
                parts.append(float(value))
            days.append(sum(parts))
        scale = spec.reference_scale if side == "reference" else spec.lifesnaps_scale
        means.append(float(np.mean(days) * scale))
    return np.asarray(means, dtype=float)
