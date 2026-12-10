"""How long does a better analysis help after observations stop?

Run the baseline experiment first, then:

    python forecast.py --base results/summary.json --out results

Every seed is initialized from its own final analyzed ensembles, using the
same settings and matched truth as the baseline. All members and the truth
are subsequently advanced with the same perfect model, without observations
or inflation. No physical-time conversion is assumed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

from experiment import Config, NAMES, rk4, rmse, simulate, write_csv


def forecast(final, cfg=Config(), *, intervals=40, seed=0):
    """Return full-domain ensemble-mean errors at lead zero and every interval."""
    if intervals < 0:
        raise ValueError("intervals must be nonnegative")
    if np.shape(final["truth"]) != (cfg.n,) or any(
        np.shape(final[k]) != (cfg.members, cfg.n) for k in NAMES
    ):
        raise ValueError("Final-state dimensions do not match the baseline configuration")
    states = np.concatenate([final["truth"][None, :], *(final[k] for k in NAMES)])
    rows = []
    for step in range(intervals + 1):
        if step:
            for _ in range(cfg.steps_per_cycle):
                states = rk4(states, cfg.dt, cfg.forcing)
        if not np.isfinite(states).all():
            raise ArithmeticError(f"non-finite forecast at interval {step}")
        truth = states[0]
        ensembles = states[1:].reshape(len(NAMES), cfg.members, cfg.n)
        for name, ens in zip(NAMES, ensembles):
            err = rmse(ens.mean(axis=0) - truth)
            # Spatial RMS of the ensemble standard deviation (sample variance).
            spread = float(np.sqrt(ens.var(axis=0, ddof=1).mean()))
            rows.append(dict(seed=seed, lead_step=step,
                             lead_model_time=step*cfg.dt*cfg.steps_per_cycle,
                             network=name, rmse=err, spread=spread))
    return rows


def summarize(rows):
    """Average across independent seeds. Pair network differences seed by seed."""
    lookup = {(r["lead_step"], r["network"], r["seed"]): r for r in rows}
    if len(lookup) != len(rows):
        raise ValueError("duplicate seed/lead/network in verification data")
    seeds = sorted({r["seed"] for r in rows})
    # Resample whole experiments; use the same draws at every lead. Reported
    # percentile intervals are pointwise, not a simultaneous confidence band.
    indices = np.random.default_rng(20261210).integers(
        0, len(seeds), size=(10000, len(seeds)))
    summaries, differences = [], []
    for step in sorted({r["lead_step"] for r in rows}):
        errors = {}
        for name in NAMES:
            sub = [lookup[step, name, seed] for seed in seeds]
            lead = sub[0]["lead_model_time"]
            errs = np.array([r["rmse"] for r in sub])
            errors[name] = errs
            summaries.append(dict(lead_step=step, lead_model_time=lead, network=name,
                                  n_seeds=len(seeds), mean_rmse=float(errs.mean()),
                                  mean_spread=float(np.mean([r["spread"] for r in sub]))))
        for left, right in (("cluster10", "uniform10"), ("free", "uniform10"),
                            ("free", "dense40")):
            delta = errors[left] - errors[right]
            low, high = np.quantile(delta[indices].mean(axis=1), [0.025, 0.975])
            differences.append(dict(lead_step=step, lead_model_time=lead,
                                    left=left, right=right, n_seeds=len(seeds),
                                    mean_rmse_difference=float(delta.mean()),
                                    ci95_low=float(low), ci95_high=float(high),
                                    n_left_worse=int(np.sum(delta > 0))))
    return summaries, differences


def run(base, out, intervals):
    saved = json.loads(Path(base).read_text(encoding="utf-8"))
    cfg, seeds = Config(**saved["config"]), list(saved["seeds"])
    all_rows = []
    for seed in seeds:
        cycle_rows, _, _, _, final = simulate(seed, cfg, return_final=True)
        rows = forecast(final, cfg, intervals=intervals, seed=seed)
        # Catch an accidental mismatch of the initial condition or ensemble mean.
        expected = {r["network"]:r["analysis_rmse"] for r in cycle_rows
                    if r["cycle"] == cfg.cycles}
        for r in rows[:len(NAMES)]:
            if not np.isclose(r["rmse"], expected[r["network"]], rtol=1e-12, atol=0):
                raise AssertionError("lead-zero RMSE differs from the final baseline analysis")
        all_rows.extend(rows)
    summary, paired = summarize(all_rows)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for fname, rows in (("forecast_per_seed.csv", all_rows), ("forecast_summary.csv", summary),
                        ("forecast_pairs.csv", paired)):
        write_csv(out / fname, rows)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path("results/summary.json"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--intervals", type=int, default=40)
    args = parser.parse_args()
    if args.intervals < 0:
        parser.error("--intervals must be nonnegative")
    summary = run(args.base, args.out, args.intervals)
    print("Lead (model time) | mean full-domain RMSE")
    for r in summary:
        if r["lead_step"] in {0, 10, 20, 30, args.intervals}:
            print(f"{r['lead_model_time']:.2f}  {r['network']:10s}  {r['mean_rmse']:.4f}")


if __name__ == "__main__":
    main()
