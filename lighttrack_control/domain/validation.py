"""Input validity shared by the state manager and estimator."""

import math
from numbers import Real

VISION_TIMEOUT = 0.5  # Existing controller freshness threshold, in seconds.


def finite_number(value):
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)


def valid_tracking_state(state, *, for_control=False):
    """Keep legacy thresholds; honor optional experimental measurement health."""
    if not isinstance(state, dict):
        return False
    try:
        health = state.get('tracking_health')
        if health is not None:
            if not health.get('measurement_valid', False):
                return False
            if for_control and not health.get('control_ready', False):
                return False
        confidence = float(state["cls_score"])
        width, height = state["target_sz"]
        x, y = state["target_pos"]
        return (all(finite_number(value) for value in (confidence, width, height, x, y))
                and confidence >= 0.7 and 4 <= width <= 800 and 4 <= height <= 600)
    except (TypeError, KeyError, ValueError, OverflowError):
        return False
