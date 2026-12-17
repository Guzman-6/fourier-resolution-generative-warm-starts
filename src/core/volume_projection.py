import numpy as np


def project_to_target_volume(design, target, low=1e-3, high=1.0):
    """Project densities onto [low, high] with the requested mean."""
    values = np.asarray(design, dtype=np.float64)

    if values.size == 0 or not np.isfinite(values).all():
        raise ValueError("Design must contain finite values")

    if not (0 <= low < high <= 1):
        raise ValueError("Invalid density bounds")

    if not np.isfinite(target) or not low <= target <= high:
        raise ValueError(f"Invalid target volume fraction: {target}")

    left = low - float(values.max())
    right = high - float(values.min())

    for _ in range(70):
        shift = (left + right) / 2
        projected = np.clip(values + shift, low, high)

        if projected.mean() > target:
            right = shift
        else:
            left = shift

    shift = (left + right) / 2
    projected = np.clip(values + shift, low, high)

    if abs(float(projected.mean()) - target) > 1e-10:
        raise RuntimeError("Volume projection failed")

    return projected
