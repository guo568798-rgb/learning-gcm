"""Collect the full study's annual evidence and compute tutorial 6.2–6.3 diagnostics."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import shutil

import numpy as np


AIR = "lowest_air_temperature_K"
SKIN = "surface_temperature_K"
NET = "toa_net_W_m2"
OCEAN = "ocean_temperature_K"


def read_annual(path, start, count):
    with Path(path).open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    columns = {key: np.array([float(row[key]) for row in rows]) for key in rows[0]} if rows else {}
    if ("year" not in columns or not np.array_equal(columns["year"], np.arange(start, start+count))
            or not all(np.isfinite(column).all() for column in columns.values())):
        raise ValueError(f"incomplete or invalid annual series: {path}")
    return columns


def research_metrics(cases):
    control, gradual, abrupt = (cases[k] for k in ("control", "one-percent", "abrupt4x"))
    x = np.arange(150)

    def residual(field, case):
        slope, intercept = np.polyfit(x, control[field][:150], 1)
        return case[field] - (intercept + slope * x[:len(case[field])])

    history = {}
    for label, suffix in (("warm", ""), ("cold", "-cold")):
        ref, forced = cases["control"+suffix], cases["historical"+suffix]
        history[label] = {}
        for field in (AIR, SKIN, NET, OCEAN):
            late = forced[field][-10:].mean()
            history[label][field] = {
                "1855_1859_control_mean": float(ref[field][5:10].mean()),
                "2005_2014_experiment_minus_1855_1859_control": float(late - ref[field][5:10].mean()),
                "2005_2014_experiment_minus_same_year_control": float(late - ref[field][-10:].mean()),
            }
    sensitivity = {}
    for field in (AIR, SKIN):
        ta, ng = residual(field, abrupt)[1:], residual(NET, abrupt)[1:]
        slope, intercept = np.polyfit(ta, ng, 1)
        unexplained = np.sum((ng - intercept - slope*ta)**2)
        total = np.sum((ng-ng.mean())**2)
        sensitivity[field] = dict(
            tcr_years_61_to_80_K=float(residual(field, gradual)[60:80].mean()),
            year_140_gradual_anomaly_K=float(residual(field, gradual)[-1]),
            year_150_abrupt_anomaly_K=float(ta[-1]),
            gregory_years=149, gregory_intercept_W_m2=float(intercept),
            gregory_slope_W_m2_K=float(slope), gregory_r_squared=float(1 - unexplained/total) if total else None,
            effective_ecs_K=float(-intercept/(2*slope)) if slope < 0 and intercept > 0 else None,
        )
    spin = cases["spinup"]
    trend = {}
    for field in (AIR, SKIN, OCEAN, NET):
        trend[field] = {"spinup_first_decade_mean": float(np.mean(spin[field][:10])),
                        "spinup_last_decade_mean": float(np.mean(spin[field][-10:])),
                        "control_change_last_minus_first_decade": float(np.mean(control[field][-10:])-np.mean(control[field][:10])),
                        "control_trend_per_century": float(100 * np.polyfit(x, control[field][:150], 1)[0])}
    return dict(historical_members=history, idealized_warm_member=sensitivity, control_drift=trend)


def collect(suite, spin_directory, output):
    suite, spin, output = Path(suite), Path(spin_directory), Path(output)
    names = {"control": 165, "historical": 165, "one-percent": 140, "abrupt4x": 150,
             "control-cold": 165, "historical-cold": 165}
    spin_meta = json.loads((spin / "summary.json").read_text(encoding="utf-8"))
    cases = {"spinup": read_annual(spin / "annual.csv", spin_meta["start"], spin_meta["years"])}
    metadata = {"spinup": spin_meta}
    for name, years in names.items():
        source = suite / name
        meta = json.loads((source / "summary.json").read_text(encoding="utf-8"))
        if (meta["years"] != years or meta["end_year"] != 1849 + years
                or meta["member"] != ("cold" if name.endswith("-cold") else "warm")
                or meta["case"] != name.replace("-cold", "")):
            raise ValueError(f"unexpected case metadata for {name}")
        fingerprint = sha256((spin / (meta["member"] + ".npz")).read_bytes()).hexdigest()
        if meta.get("initial_checkpoint_sha256", fingerprint) != fingerprint:
            raise ValueError(f"{name} used a different spin-up checkpoint")
        metadata[name] = meta
        cases[name] = read_annual(source / "annual.csv", 1850, years)
    result = research_metrics(cases)
    result.update(configurations=metadata, checksums_sha256={})
    output.mkdir(parents=True, exist_ok=True)
    for source, name in [(spin / "annual.csv", "spinup.csv"),
                         *[(suite / name / "annual.csv", name + ".csv") for name in names],
                         *[(spin / (member + ".npz"), member + ".npz") for member in ("warm", "cold")]]:
        destination = output / name
        shutil.copyfile(source, destination)
        result["checksums_sha256"][name] = sha256(destination.read_bytes()).hexdigest()
    # Older, otherwise compatible suites can contain scalar annual series only.
    period_files = {name: suite / name / "period-means.npz" for name in names}
    if all(path.exists() for path in period_files.values()):
        with np.load(period_files["control"], allow_pickle=False) as archive:
            contrasts = {key: archive[key] for key in ("latitude_deg", "longitude_deg", "sigma", "land_mask", "fields")}
        selections = (("historical", "control", "2005_2014"), ("historical-cold", "control-cold", "2005_2014"),
                      ("one-percent", "control", "1910_1929"), ("one-percent", "control", "1980_1989"),
                      ("abrupt4x", "control", "1990_1999"))
        for experiment, control, period in selections:
            with np.load(period_files[experiment], allow_pickle=False) as forced, np.load(period_files[control], allow_pickle=False) as ref:
                contrast = forced[period] - ref[period]
                contrast[4:7, contrasts["land_mask"]] = np.nan
                contrasts[experiment + "_" + period] = contrast
        destination = output / "spatial-anomalies.npz"
        np.savez_compressed(destination, **contrasts)
        result["checksums_sha256"][destination.name] = sha256(destination.read_bytes()).hexdigest()
    path = output / "long-run-summary.json"
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite", required=True)
    p.add_argument("--spinup", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    collect(a.suite, a.spinup, a.out)


if __name__ == "__main__":
    main()
