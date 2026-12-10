"""Rebuild the portable NOAA OLR snapshot from the exact published NetCDF file."""
from pathlib import Path
import argparse
import hashlib
import json
import re
import urllib.request

import numpy as np

ROOT = Path(__file__).resolve().parent
REPO = "ajaramillomoreno/PyWKSpectra"
COMMIT = "4077f2123a27e4748849acf33d004ad67ddd0577"
PATH = "examples/data/noaa_olr_daily_2000_2004.nc"
BLOB = "25b1d666e0bdb764f8903af2bf1803e4dd507305"
URL = f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/{PATH}"

def convert(path, target):
    try:
        from h5py import File
    except ImportError:
        from pyfive import File
    content = Path(path).read_bytes()
    assert hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest() == BLOB, "Unexpected upstream bytes"
    with File(str(path), "r") as f:
        lat, lon, t = (np.asarray(f[key][:]) for key in ["lat", "lon", "time"])
        var = f["olr"]
        assert "scale_factor" not in var.attrs and "add_offset" not in var.attrs
        x = np.asarray(var[:], dtype=np.float32)
        units = f["time"].attrs["units"]
        if hasattr(units, "decode"):
            units = units.decode()
        unit, origin = re.match(r"(hours|days) since (\d{4}-\d{2}-\d{2})", units).groups()
        days = t / (24 if unit == "hours" else 1)
        assert np.allclose(days, np.rint(days), rtol=0, atol=1e-7)
        dates = np.datetime64(origin) + np.rint(days).astype("timedelta64[D]")
        assert dates[0] == np.datetime64("2000-01-01") and dates[-1] == np.datetime64("2004-12-31") and np.all(np.diff(dates).astype(int) == 1)
    order = np.argsort(lat)
    lat, x = lat[order], x[:, order, :]
    assert x.shape == (1827, 13, 144) and np.isfinite(x).all() and np.all((x >= 0) & (x <= 500))
    assert np.allclose(lat, np.arange(-15, 15.1, 2.5)) and np.allclose(lon, np.arange(0, 360, 2.5))
    out = Path(target)
    out.mkdir(exist_ok=True, parents=True)
    # Stock numpy can read the offline snapshot. Quarter-unit encoding is used only if exact.
    quantized = np.rint(4*x).astype("<i2")
    params = {"quarter_wm2":quantized} if np.array_equal(quantized.astype(float)/4,x) else {"olr_wm2": x.astype("<f4")}
    np.savez_compressed(out/"olr.npz", lat=lat.astype("<f4"), lon=lon.astype("<f4"), date=dates.astype("datetime64[D]"), **params)
    meta = dict(provider="NOAA Physical Sciences Laboratory", dataset="Daily Mean Interpolated OLR",
            netcdf_url=URL, git_commit=COMMIT, upstream_git_blob_sha1=BLOB, upstream_bytes=len(content),
            upstream_sha256=hashlib.sha256(content).hexdigest(), nc_time_units=units, units="W/m²",
            canonical_olr_sha256=hashlib.sha256(x.astype("<f4").tobytes()).hexdigest(), snapshot_encoding=list(params)[0],
            days=x.shape[0], spacing_degrees=2.5, south=-15, north=15, latitude_order="ascending",
            min_wm2=float(x.min()), max_wm2=float(x.max()), missing=int((~np.isfinite(x)).sum()))
    (out/"provenance.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False)+"\n",encoding="utf-8")
    print(json.dumps(meta,indent=2,ensure_ascii=False))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--netcdf",type=Path,help="local copy; otherwise downloads pinned tutorial input")
    p.add_argument("--out",type=Path,default=ROOT/"data")
    args=p.parse_args()
    if not args.netcdf:
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as tmp:
            fp=Path(tmp)/"source.nc"
            urllib.request.urlretrieve(URL,fp)
            convert(fp,args.out)
    else:
        convert(args.netcdf,args.out)
