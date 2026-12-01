"""Daily precipitation verification against a location- and season-dependent climatology."""

import numpy as np


DRY_MM = 0.25


def categories(rain_mm, wet_threshold_mm):
    """Return 0=dry, 1=light, 2=heavy; use the upper class on a boundary."""
    return np.where(rain_mm < DRY_MM, 0, np.where(rain_mm < wet_threshold_mm, 1, 2))


def penalty_matrix(dry_fraction):
    """SEEPS cost, indexed by (forecast category, observed category, valid grid point)."""
    p = np.asarray(dry_fraction, dtype=float)
    if not np.isfinite(p).all() or np.any((p <= 0) | (p >= 1)):
        raise ValueError("SEEPS probabilities must be strictly between 0 and 1")
    zero = np.zeros_like(p)
    return 0.5*np.array([
        [zero,          1/(1-p), 4/(1-p)],
        [1/p,           zero,    3/(1-p)],
        [1/p + 3/(2+p), 3/(2+p), zero],
    ])


def score_day(forecasts, truth, wet_threshold, p1, gaussian_weights):
    """Score every method on one intersection of forecast, observation and climatology masks."""
    truth, threshold, p1 = (np.asarray(a, dtype=float) for a in (truth, wet_threshold, p1))
    forecasts = {k: np.asarray(v, dtype=float) for k, v in forecasts.items()}
    weights = np.asarray(gaussian_weights, dtype=float)
    if (not forecasts or truth.ndim != 2 or p1.shape != truth.shape or threshold.shape != truth.shape
            or any(v.shape != truth.shape for v in forecasts.values()) or weights.shape != (truth.shape[0],)
            or not np.isfinite(weights).all() or np.any(weights <= 0)):
        raise ValueError("SEEPS requires matching 2-D fields and positive latitude weights")
    area = np.broadcast_to(weights[:, None], truth.shape)
    valid = ((p1 > 0.10) & (p1 < 0.85) & np.isfinite(threshold) & (threshold >= DRY_MM)
             & np.isfinite(truth) & (truth >= 0))
    for rain in forecasts.values():
        valid &= np.isfinite(rain) & (rain >= 0)
    if not valid.any():
        raise ValueError("no valid common area for SEEPS")
    area_valid = area[valid]
    weight = area_valid / area_valid.sum()
    observed = truth[valid]
    obs_class = categories(observed, threshold[valid])
    penalty = penalty_matrix(p1[valid])
    index = np.arange(len(weight))
    result = {"grid_cells": int(valid.sum()), "fraction_of_globe": float(area_valid.sum()/area.sum()),
              "observed_mean_mm": float(weight @ observed)}
    for method, forecast in forecasts.items():
        sample = forecast[valid]
        classified = categories(sample, threshold[valid])
        counts = np.bincount(3*classified+obs_class, minlength=9).reshape(3, 3)
        result[method] = {"seeps": float(weight @ penalty[classified, obs_class, index]),
                          "rmse_mm": float(np.sqrt(weight @ (sample-observed)**2)),
                          "mean_mm": float(weight @ sample), "category_counts": counts.tolist()}
    return result
