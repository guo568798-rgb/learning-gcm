"""Prepare WeatherBench 2 rain totals and 1990–2019 SEEPS climatology on a model grid."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from learning_gcm.dynamics import SpectralGrid
from learning_gcm.experiment_data import AreaRemap, CASES
from tools.prepare_experiment_data import cached


ROOT = "https://storage.googleapis.com/weatherbench2/datasets"
ERA = ROOT + "/era5/1959-2023_01_10-6h-240x121_equiangular_with_poles_conservative.zarr"
CLIM = ROOT + "/era5-hourly-climatology/1990-2019_6h_240x121_equiangular_with_poles_conservative.zarr"
RAIN = "total_precipitation_24hr"
DRY = RAIN + "_seeps_dry_fraction"
WET = RAIN + "_seeps_threshold"


class Store:
    """Decode only requested public Zarr v2 chunks and record their byte hashes."""

    def __init__(self, url, directory):
        self.url = url
        self.directory = directory
        self.hashes = {}
        self.meta = json.loads(self.read(".zmetadata"))["metadata"]

    def read(self, key):
        data = cached(f"{self.url}/{key}", self.directory / key)
        self.hashes[key] = hashlib.sha256(data).hexdigest()
        return data

    def chunk(self, name, *indices):
        from numcodecs import get_codec
        spec = self.meta[name + "/.zarray"]
        payload = self.read(name + "/" + ".".join(map(str, indices)))
        decoded = get_codec(spec["compressor"]).decode(payload)
        return np.frombuffer(decoded, dtype=spec["dtype"]).reshape(spec["chunks"], order=spec["order"])

    def specification(self, name, dims):
        if self.meta[name + "/.zattrs"]["_ARRAY_DIMENSIONS"] != dims:
            raise ValueError(f"Unexpected dimension order for {name}")
        return self.meta[name + "/.zarray"]


def temporal_mean(store, width, days, hours, workers):
    """Average every finite (hour,dayofyear) entry equally, trimming final chunk padding."""
    def partial(block):
        length = min(width, days - block * width)
        field = store.chunk(DRY, 0, block, 0, 0)[:hours, :length]
        finite = np.isfinite(field)
        if np.isinf(field).any() or np.any(finite & ((field < 0) | (field > 1))):
            raise ValueError("Climatological dry fraction outside [0, 1]")
        return np.nansum(field, axis=(0, 1), dtype=np.float64), finite.sum(axis=(0, 1))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        partials = list(pool.map(partial, range((days + width - 1) // width)))
    total, count = (np.sum(part, axis=0) for part in zip(*partials))
    return np.divide(total, count, out=np.full_like(total, np.nan), where=count > 0).T


def prepare(target, truncation=21, workers=4, cases=None):
    cache = target / "cache/precip"
    era, clim = Store(ERA, cache / "era"), Store(CLIM, cache / "clim")
    grid = SpectralGrid(truncation)
    lat, lon = (era.chunk(name, 0) for name in ("latitude", "longitude"))
    if not np.array_equal(clim.chunk("latitude", 0), lat) or not np.array_equal(clim.chunk("longitude", 0), lon):
        raise ValueError("Climate and rain coordinates differ")
    remap = AreaRemap(lat, lon, grid)
    clim_dims = ["hour", "dayofyear", "longitude", "latitude"]
    dry = clim.specification(DRY, clim_dims)
    wet = clim.specification(WET, clim_dims)
    rain = era.specification(RAIN, ["time", "longitude", "latitude"])
    hour, day = (clim.chunk(name, 0) for name in ("hour", "dayofyear"))
    if not np.array_equal(day, np.arange(1, 367)) or not np.array_equal(hour, [0, 6, 12, 18]):
        raise ValueError("Unexpected SEEPS climatological coordinates")
    if not (dry["chunks"] == wet["chunks"] and dry["chunks"][0] == len(hour)
            and dry["chunks"][2:] == [len(lon), len(lat)] and rain["chunks"][1:] == [len(lon), len(lat)]):
        raise ValueError("Unexpected precipitation archive chunk layout")
    if (era.meta["time/.zattrs"]["units"] != "hours since 1959-01-01"
            or era.meta[RAIN + "/.zattrs"]["units"] != "m" or clim.meta[WET + "/.zattrs"]["units"] != "m"):
        raise ValueError("Unexpected precipitation or time units")
    width = dry["chunks"][1]
    p1 = remap(temporal_mean(clim, width, len(day), len(hour), workers))
    time_width = era.meta["time/.zarray"]["chunks"][0]
    rain_width = rain["chunks"][0]
    lead = np.arange(0, 241, 6)
    stores = (era, clim)
    common_hashes = [s.hashes.copy() for s in stores]
    for case in cases or CASES:
        for store, common in zip(stores, common_hashes):
            store.hashes = common.copy()
        start = CASES[case]
        times = np.datetime64(start, "h") + lead.astype("timedelta64[h]")
        dates = times.astype("datetime64[D]")
        day_index = (dates - dates.astype("datetime64[Y]")).astype(int)
        hour_index = np.searchsorted(hour, (times - dates).astype("timedelta64[h]").astype(int))
        hours = (times - np.datetime64("1959-01-01T00", "h")).astype(int)
        indices = hours // 6
        for b in np.unique(indices // time_width):
            selected = indices // time_width == b
            if not np.array_equal(era.chunk("time", b)[indices[selected] % time_width], hours[selected]):
                raise ValueError("Archive valid times disagree with requested precipitation intervals")
        targets = np.empty((len(times), grid.nlat, grid.nlon))
        rain_min_mm, small_negative = np.inf, 0
        with ThreadPoolExecutor(max_workers=workers) as pool:
            def rainfall(b):
                selected = indices // rain_width == b
                values = era.chunk(RAIN, b, 0, 0)[indices[selected] % rain_width]
                minimum = float(np.nanmin(values)) * 1000
                if minimum < -0.001 or not np.isfinite(values).all():
                    raise ValueError("Rain total is missing or exceeds the 0.001 mm negative roundoff tolerance")
                field = 1000 * remap(np.maximum(values, 0).swapaxes(-2, -1))
                return selected, field, minimum, np.count_nonzero(values < 0)
            for selected, values, minimum, count in pool.map(rainfall, np.unique(indices // rain_width)):
                targets[selected] = values
                rain_min_mm = min(rain_min_mm, minimum)
                small_negative += count
        threshold = np.empty_like(targets)
        for b in np.unique(day_index // width):
            selected = day_index // width == b
            values = clim.chunk(WET, 0, b, 0, 0)[hour_index[selected], day_index[selected] % width]
            threshold[selected] = 1000 * remap(values.swapaxes(-2, -1))
        if (not np.isfinite(targets).all() or np.nanmin(targets) < -1e-5
                or not np.isfinite(threshold).any() or np.nanmin(threshold) < 0):
            raise ValueError("Invalid rain totals or climatological wet thresholds")
        destination = target / f"{case}-precip.npz"
        with tempfile.NamedTemporaryFile(dir=target, delete=False) as stream:
            np.savez_compressed(stream, case=case, start_utc=start, truncation=truncation, lead_hours=lead,
                                valid_utc=times.astype(str), latitude=np.rad2deg(grid.latitude),
                                longitude=np.rad2deg(grid.longitude), precip24_mm=targets,
                                wet_threshold_mm=threshold, dry_fraction=p1, original_rain_min_mm=rain_min_mm,
                                original_negative_rain_cells=small_negative)
            temporary = Path(stream.name)
        temporary.replace(destination)
        manifest = {s.url: dict(sorted(s.hashes.items())) for s in stores}
        (target / f"{case}-precip-sources.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(f"{case}: {destination}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--truncation", type=int, default=21)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--case", choices=CASES, action="append", help="repeat to select cases; default: all three")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    prepare(args.out, args.truncation, args.workers, args.case)
