"""Coordinate-aware observational and boundary inputs for the teaching experiments."""

import calendar
import csv
from pathlib import Path

import numpy as np

PIN = "6f37122ee3039939483eca08f72f070d206efac2"
WB_STORE = ("https://storage.googleapis.com/weatherbench2/datasets/era5/"
            "1959-2022-6h-64x32_equiangular_conservative.zarr")
SST_STORE = ("https://storage.googleapis.com/gcp-public-data-arco-era5/ar/"
             "full_37-1h-0p25deg-chunk-1.zarr-v3")
CASES = {"winter2020": "2020-01-15T00", "summer2020": "2020-07-15T00",
         "typhoon2020": "2020-09-01T00"}
CO2_FILENAME = ("mole-fraction-of-carbon-dioxide-in-air_input4MIPs_GHGConcentrations_CMIP_"
                "UoM-CMIP-1-2-0_gn-15x360deg_000001-201412.csv")


def annual_co2(source, destination, start=1850, end=2014):
    """Area-weight twelve latitude bands, then time-weight each month's global mean."""
    bands = np.arange(-82.5, 90.0, 15)
    weights = np.diff(np.sin(np.deg2rad(np.arange(-90.0, 91.0, 15)))) / 2
    values = np.full((end - start + 1, 12, 12), np.nan)
    with Path(source).open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            y, m = int(row["year"]), int(row["month"])
            if not start <= y <= end:
                continue
            i = np.flatnonzero(bands == float(row["lat"]))
            if len(i) != 1 or not 1 <= m <= 12:
                raise ValueError("Unknown latitude band or month in CO2 forcing")
            pos = y - start, m - 1, i[0]
            if np.isfinite(values[pos]):
                raise ValueError("Duplicate CO2 grid cell")
            values[pos] = float(row["data"])
    if not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError("Incomplete or invalid CO2 forcing")
    with Path(destination).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["year", "co2_ppm"])
        for i, y in enumerate(range(start, end + 1)):
            days = [calendar.monthrange(y, m)[1] for m in range(1, 13)]
            writer.writerow([y, f"{np.average(values[i] @ weights, weights=days):.8f}"])


def read_t42(paths):
    """Read the upstream's actual NetCDF4 T42 fields; preserve climatology and units."""
    import h5py

    fields = {}
    for path in paths:
        key = Path(path).stem.split("_surf_", 1)[1]
        with h5py.File(path, "r") as dataset:
            data = dataset["surface"][:]
            lat, lon = dataset["lat"][:], dataset["lon"][:]
            if data.ndim != 3 or data.shape[-2:] != (64, 128) or data.shape[0] not in (1, 14):
                raise ValueError(f"Invalid T42 surface shape for {key}: {data.shape}")
            expected_time = np.arange(-1, 13) if len(data) == 14 else [0]
            if (dataset.attrs["field_name"].decode() != key
                    or np.asarray(dataset.attrs["spectral_truncation"]).item() != 42
                    or not np.array_equal(dataset["time"][:], expected_time)):
                raise ValueError(f"Inconsistent T42 field metadata for {key}")
            if key in fields or not np.isfinite(data).all():
                raise ValueError(f"Invalid or duplicated field {key}")
            if "latitude" in fields and not (np.array_equal(lat, fields["latitude"])
                                             and np.array_equal(lon, fields["longitude"])):
                raise ValueError("T42 source coordinate mismatch")
            fields["latitude"], fields["longitude"] = lat, lon
            fields[key] = data
    return fields


def _overlap(target, source):
    return np.maximum(0.0, np.minimum(target[1:, None], source[None, 1:])
                      - np.maximum(target[:-1, None], source[None, :-1]))


class AreaRemap:
    """First-order conservative area means for a regular global source and Gaussian target."""

    def __init__(self, lat_deg, lon_deg, grid):
        self.order = np.argsort(lat_deg)
        lat = np.asarray(lat_deg)[self.order]
        lon = np.asarray(lon_deg)
        if len(lat) < 2 or len(lon) < 2:
            raise ValueError("Need a global latitude–longitude grid")
        dx = 360 / len(lon)
        pole_grid = np.allclose(lat, np.linspace(-90, 90, len(lat)))
        cell_grid = np.allclose(lat, -90 + 180 / len(lat) * (np.arange(len(lat)) + .5))
        if not ((pole_grid or cell_grid) and np.allclose(lon, dx * np.arange(len(lon)))):
            raise ValueError("Expected a global regular grid with longitudes starting at zero")
        mu_edges = np.r_[-1., -1 + np.cumsum(grid.weights)]
        mu_edges[-1] = 1
        lat_edges = np.sin(np.deg2rad(np.r_[-90, (lat[:-1] + lat[1:]) / 2, 90]))
        self.lat_weights = _overlap(mu_edges, lat_edges) / np.diff(mu_edges)[:, None]
        dl = 360 / grid.nlon
        target = np.arange(grid.nlon + 1) * dl - dl / 2
        source = np.arange(len(lon) + 1) * dx - dx / 2
        self.lon_weights = sum(_overlap(target, source + shift) for shift in (-360, 0, 360)) / dl

    def __call__(self, data):
        """Renormalize to finite source area where part of a cell is masked."""
        field = np.asarray(data, dtype=np.float64)[..., self.order, :]
        if field.shape[-2:] != (self.lat_weights.shape[1], self.lon_weights.shape[1]):
            raise ValueError("Input does not match the source grid")
        good = np.isfinite(field)
        if good.all():
            return self.lat_weights @ field @ self.lon_weights.T
        count = self.lat_weights @ good.astype(float) @ self.lon_weights.T
        total = self.lat_weights @ np.where(good, field, 0) @ self.lon_weights.T
        return np.divide(total, count, out=np.full_like(total, np.nan), where=count > 0)


def pressure_to_sigma(values, pressure_hpa, surface_pa, sigma):
    """Interpolate in log pressure; constant nearest value outside input pressure levels."""
    levels = np.asarray(pressure_hpa)
    if levels.ndim != 1 or len(levels) < 2 or np.any(levels <= 0):
        raise ValueError("Need at least two positive pressure levels")
    pressure = np.log(levels * 100)
    values = np.asarray(values)
    if values.shape != (len(pressure), *surface_pa.shape) or not np.all(np.diff(pressure) > 0):
        raise ValueError("Pressure levels must increase from top to bottom")
    target = np.clip(np.log(np.asarray(sigma)[:, None, None] * surface_pa), pressure[0], pressure[-1])
    above = np.clip(np.searchsorted(pressure, target, side="right") - 1, 0, len(pressure) - 2)
    fraction = (target - pressure[above]) / (pressure[above + 1] - pressure[above])
    return ((1 - fraction) * np.take_along_axis(values, above, axis=0)
            + fraction * np.take_along_axis(values, above + 1, axis=0))


def sigma_to_pressure(values, sigma, surface_pa, pressure_pa):
    """Return an isobaric field with NaN below terrain or beyond the model's full levels."""
    sigma = np.asarray(sigma)
    if sigma.ndim != 1 or len(sigma) < 2 or not np.all(np.diff(sigma) > 0) or sigma[0] <= 0:
        raise ValueError("Need at least two increasing positive sigma levels")
    log_s = np.log(sigma)
    target = np.log(pressure_pa / surface_pa)
    above = np.clip(np.searchsorted(log_s, target, side="right") - 1, 0, len(log_s) - 2)
    frac = (target - log_s[above]) / (log_s[above + 1] - log_s[above])
    value = ((1 - frac) * np.take_along_axis(values, above[None], axis=0)[0]
             + frac * np.take_along_axis(values, (above + 1)[None], axis=0)[0])
    return np.where((target >= log_s[0]) & (target <= log_s[-1]), value, np.nan)


def paired_rmse(prediction, target, persistence, weights, mask):
    """Score a scalar or a two-component wind vector on identical valid area."""
    finite = np.isfinite(prediction) & np.isfinite(target) & np.isfinite(persistence)
    vector = finite.ndim == 3
    valid = mask & (np.all(finite, axis=0) if vector else finite)
    w = np.broadcast_to(np.asarray(weights)[:, None], valid.shape)
    total = w[valid].sum()
    if total == 0:
        raise ValueError("No comparable grid points for verification")
    def score(field):
        err2 = (field - target)**2
        if vector:
            err2 = np.sum(err2, axis=0)
        return float(np.sqrt(np.sum(w[valid] * err2[valid]) / total))
    return {"model_rmse": score(prediction), "persistence_rmse": score(persistence),
            "fraction_of_globe": float(total / w.sum()), "grid_cells": int(valid.sum())}
