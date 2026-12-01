"""Download the public ERA5 cases, CMIP forcing or T42 boundary examples into a chosen directory."""

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
from http.client import HTTPException
import json
from pathlib import Path
import sys
import tempfile
import time
from urllib.request import Request, urlopen

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from learning_gcm.experiment_data import CASES, WB_STORE, SST_STORE, PIN, CO2_FILENAME, annual_co2, read_t42


def cached(url, destination, blob=None):
    """Keep complete objects only; validate GCS MD5 or git blob identity where available."""
    def valid(payload):
        header = f"blob {len(payload)}\0".encode()
        return not blob or hashlib.sha1(header + payload).hexdigest() == blob

    if destination.exists():
        data = destination.read_bytes()
        if valid(data):
            return data
        raise ValueError(f"Cache checksum mismatch: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(4):
        try:
            with urlopen(Request(url, headers={"User-Agent": "learning-gcm-data/1"}),
                         timeout=65) as response:
                data = response.read()
                length = response.headers.get("Content-Length")
                digest = ",".join(response.headers.get_all("x-goog-hash", []))
            if length and len(data) != int(length):
                raise OSError("truncated HTTP object")
            md5 = next((s.strip()[4:] for s in digest.split(",") if s.strip().startswith("md5=")), "")
            if md5 and base64.b64encode(hashlib.md5(data).digest()).decode() != md5:
                raise OSError("GCS md5 mismatch")
            if not valid(data):
                raise OSError("Git blob checksum mismatch")
            with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as output:
                output.write(data)
                tmp = Path(output.name)
            tmp.replace(destination)
            return data
        except (OSError, HTTPException, ValueError) as exc:
            if attempt == 3:
                raise RuntimeError(f"Download failed for {url}") from exc
            time.sleep(1 + attempt)


def sst_analysis(cache, start):
    """Read one native-resolution SST analysis, retaining the ocean mask."""
    from numcodecs import get_codec
    def read(key):
        return cached(SST_STORE + "/" + key, cache / key)
    def chunk(name, index):
        spec = json.loads(read(name + "/.zarray"))
        payload = get_codec(spec["compressor"]).decode(read(name + "/" + index))
        return np.frombuffer(payload, dtype=spec["dtype"]).reshape(spec["chunks"])
    attrs = json.loads(read("time/.zattrs"))
    if attrs["units"] != "hours since 1900-01-01 00:00:00":
        raise ValueError("Unexpected ARCO time coordinate")
    hours = int((start - np.datetime64("1900-01-01T00", "h")).astype(int))
    origin = int(chunk("time", "0")[0])
    i = hours - origin
    width = json.loads(read("time/.zarray"))["chunks"][0]
    if int(chunk("time", str(i // width))[i % width]) != hours:
        raise ValueError("ARCO valid time differs from requested initial time")
    if json.loads(read("sea_surface_temperature/.zattrs"))["_ARRAY_DIMENSIONS"] != ["time", "latitude", "longitude"]:
        raise ValueError("Unexpected ARCO SST dimension order")
    return {"sst_latitude": chunk("latitude", "0"), "sst_longitude": chunk("longitude", "0"),
            "sea_surface_temperature": chunk("sea_surface_temperature", f"{i}.0.0")[0]}


def get_era5(target, spinup=False, cases=None):
    from numcodecs import get_codec

    cache = target / "cache/wb2"
    meta = json.loads(cached(WB_STORE + "/.zmetadata", cache / ".zmetadata"))["metadata"]

    def chunk(name, index):
        spec = meta[name + "/.zarray"]
        key = name + "/" + ".".join(str(i) for i in index)
        data = cached(WB_STORE + "/" + key, cache / key)
        decoded = get_codec(spec["compressor"]).decode(data)
        return np.frombuffer(decoded, dtype=spec["dtype"]).reshape(spec["chunks"], order=spec["order"])

    coords = {name: chunk(name, (0,)) for name in ("latitude", "longitude", "level")}
    if meta["time/.zattrs"]["units"] != "hours since 1959-01-01":
        raise ValueError("WeatherBench time origin changed")
    epoch = np.datetime64("1959-01-01T00", "h")
    pressure_vars = ["temperature", "u_component_of_wind", "v_component_of_wind", "specific_humidity", "geopotential"]
    surface_vars = ["surface_pressure", "2m_temperature"]
    fixed = {k: chunk(k, (0, 0)).T.copy() for k in ["land_sea_mask", "geopotential_at_surface"]}

    for case in cases or CASES:
        iso = CASES[case]
        start = np.datetime64(iso, "h")
        hours = int((start - epoch).astype(int))
        if hours % 6:
            raise ValueError("Requested initial time is outside the six-hour grid")
        offsets = np.array([-2, -1]) if spinup else np.arange(0, 41, 4)
        indices = hours // 6 + offsets
        q = meta["time/.zarray"]["chunks"][0]
        for n in np.unique(indices // q):
            stored = chunk("time", (n,))
            mask = indices // q == n
            if not np.array_equal(stored[indices[mask] % q], indices[mask] * 6):
                raise ValueError("WeatherBench valid-time coordinates disagree with requested dates")
        data = {"case": case, "start_utc": iso, "latitude": coords["latitude"],
                "longitude": coords["longitude"], "pressure_hpa": coords["level"],
                "lead_hours": offsets * 6, **fixed}
        variables = [v for v in pressure_vars + surface_vars if not (spinup and v == "geopotential")]

        def extract(name):
            dims = meta[name + "/.zattrs"]["_ARRAY_DIMENSIONS"]
            expected = ["time", "level", "longitude", "latitude"] if name in pressure_vars else ["time", "longitude", "latitude"]
            if dims != expected:
                raise ValueError(f"Coordinate order changed for {name}: {dims}")
            lengths = meta[name + "/.zarray"]["chunks"]
            if lengths[1:] != meta[name + "/.zarray"]["shape"][1:]:
                raise ValueError("WeatherBench spatial chunking changed")
            daily = spinup or name in pressure_vars or name == "surface_pressure"
            wanted = indices if daily else indices[:1]
            selected = []
            for tile in np.unique(wanted // lengths[0]):
                block = chunk(name, (tile,) + (0,) * (len(dims) - 1))
                selected.append(block[wanted[wanted // lengths[0] == tile] % lengths[0]])
            values = np.concatenate(selected).swapaxes(-1, -2)
            if name == "geopotential":
                return "geopotential_500", values[:, np.flatnonzero(coords["level"] == 500).item()]
            return name, values if daily else values[0]

        with ThreadPoolExecutor(max_workers=6) as pool:
            data.update(pool.map(extract, variables))
        sst_cache = target / "cache/arco"
        if spinup:
            samples = [sst_analysis(sst_cache, start + np.timedelta64(int(6*h), "h")) for h in offsets]
            data.update(samples[0])
            data["sea_surface_temperature"] = np.stack([sample["sea_surface_temperature"] for sample in samples])
        else:
            data.update(sst_analysis(sst_cache, start))
        destination = target / (f"{case}-spinup.npz" if spinup else f"{case}.npz")
        np.savez_compressed(destination, **data)
        print(f"{case}: {destination}", flush=True)


def reference_file(target, path, blob):
    url = f"https://raw.githubusercontent.com/sunmoumou1/PlaSiC/{PIN}/{path}"
    local = target / "cache" / path
    try:
        cached(url, local, blob)
    except RuntimeError:
        # Alternate upstream host retrieves exactly the same pinned object.
        cached(f"https://cdn.jsdelivr.net/gh/sunmoumou1/PlaSiC@{PIN}/{path}", local, blob)
    return local


def get_reference(target, kind):
    tree = json.loads(cached(f"https://api.github.com/repos/sunmoumou1/PlaSiC/git/trees/{PIN}?recursive=1",
                             target / "cache/upstream-tree.json"))["tree"]
    if kind == "co2":
        entry = next(x for x in tree if x["path"].endswith("/" + CO2_FILENAME))
        source = reference_file(target, entry["path"], entry["sha"])
        annual_co2(source, target / "historical-co2.csv")
    else:
        entries = [e for e in tree if e["path"].startswith("src/data/surface/T42/") and e["path"].endswith(".nc")]
        if len(entries) != 8:
            raise ValueError("Expected eight T42 surface files at the pinned upstream commit")
        with ThreadPoolExecutor(max_workers=6) as pool:
            paths = list(pool.map(lambda e: reference_file(target, e["path"], e["sha"]), entries))
        data = read_t42(paths)
        np.savez_compressed(target / "t42-surface.npz", **data)
        print("T42:", {k: list(v.shape) for k, v in data.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["era5", "era5-spinup", "co2", "t42"])
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.dataset.startswith("era5"):
        get_era5(args.out, spinup=args.dataset == "era5-spinup")
    else:
        get_reference(args.out, args.dataset)


if __name__ == "__main__":
    main()
