"""Robot condition schema shared by the sliced and full-3D cost models."""

import math


CONDITION_NAMES = ("clearance_min", "slope_max", "step_max")


def condition_names(config):
    """Validate the condition schema for full-3D training and inference."""
    scale = config["condition_scale"]
    names = tuple(config.get("condition_names", CONDITION_NAMES))
    if names != CONDITION_NAMES or len(scale) != len(CONDITION_NAMES):
        raise ValueError("Expected three condition names and scales in order " + ", ".join(CONDITION_NAMES))
    if any(not math.isfinite(value) or value <= 0 for value in scale):
        raise ValueError("condition_scale must contain finite positive values")
    return names


def validate_condition_vector(values, names):
    if len(values) != len(names) or any(
        not math.isfinite(value) or value < 0 for value in values
    ):
        raise ValueError("Expected one finite nonnegative value for each of " + ", ".join(names))
