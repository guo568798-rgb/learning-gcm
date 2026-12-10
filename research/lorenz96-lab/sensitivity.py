"""Change only the Gaspari-Cohn localization half-width in the matched experiment.

Run from the project directory with: python sensitivity.py --out results
The three widths use the same seeds, truth, initial ensemble, measurement
noise, and network offsets. The taper is zero at and beyond twice the width.
This deliberately recomputes width 4 so it can run independently.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from experiment import Config, paired, simulate, write_csv


WIDTHS = (2, 4, 8)
SEEDS = tuple(range(12))
METRICS = ("analysis_rmse", "common_unobserved_rmse")
NETWORKS = ("uniform10", "cluster10")


def measure(job):
    width, seed = job
    cfg = replace(Config(), localization_half_width=float(width))
    _, rows, _, offset = simulate(seed, cfg)
    return [
        dict(half_width=width, seed=seed, network=r["network"], offset=offset,
             **{metric: r[metric] for metric in METRICS})
        for r in rows if r["network"] in NETWORKS
    ]


def run_sensitivity(out, workers=4):
    tasks = [(width, seed) for width in WIDTHS for seed in SEEDS]
    if workers == 1:
        batches = list(map(measure, tasks))
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            batches = list(executor.map(measure, tasks))
    rows = [r for batch in batches for r in batch]
    if len(rows) != len(WIDTHS) * len(SEEDS) * len(NETWORKS):
        raise ValueError("Wrong number of matched network results.")
    for seed in SEEDS:
        if len({r["offset"] for r in rows if r["seed"] == seed}) != 1:
            raise ValueError("Network offsets changed between configurations.")
    summaries = []
    for width in WIDTHS:
        subset = [r for r in rows if r["half_width"] == width]
        for metric in METRICS:
            by_net = {
                k: np.mean([r[metric] for r in subset if r["network"] == k])
                for k in NETWORKS
            }
            d = paired("cluster10", "uniform10", metric, subset)
            low, high = d["bootstrap95"]
            summaries.append(dict(half_width=width, metric=metric,
                                  uniform10_mean=by_net["uniform10"],
                                  cluster10_mean=by_net["cluster10"],
                                  cluster_minus_uniform=d["mean"],
                                  paired_bootstrap95_low=low,
                                  paired_bootstrap95_high=high,
                                  uniform_better_seeds=d["positive_count"],
                                  n_seeds=d["n"]))
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "sensitivity_per_seed.csv", rows)
    write_csv(out / "sensitivity_summary.csv", summaries)
    return summaries


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--workers", type=int, default=4,
                   help="number of worker processes; use 1 to run sequentially")
    args = p.parse_args()
    if args.workers < 1:
        p.error("--workers must be at least 1.")
    for r in run_sensitivity(args.out, args.workers):
        print(r["half_width"], r["metric"], "uniform", round(r["uniform10_mean"], 4),
              "cluster", round(r["cluster10_mean"], 4),
              "paired gap", round(r["cluster_minus_uniform"], 4),
              "wins", r["uniform_better_seeds"], "/", r["n_seeds"])
