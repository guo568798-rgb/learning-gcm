"""Matched observing-network experiment with Lorenz-96 and a serial EnSRF.

Usage: python experiment.py --out results
Only NumPy is required. State, time and RMSE are in model units.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Config:
    n: int = 40
    forcing: float = 8.0
    members: int = 24
    dt: float = 0.0125
    steps_per_cycle: int = 4
    spinup_steps: int = 1600
    cycles: int = 200
    burn_in: int = 50
    sigma_obs: float = 1.0
    sigma_initial: float = 1.2
    inflation: float = 1.04
    localization_half_width: float = 4.0


NAMES = ("free", "uniform10", "cluster10", "dense40")
METRICS = ("prior_rmse", "analysis_rmse", "unobserved_rmse", "common_unobserved_rmse")


def tendency(x, forcing):
    """Lorenz-96 tendencies for one state or many states along the last axis."""
    return ((np.roll(x, -1, axis=-1) - np.roll(x, 2, axis=-1))
            * np.roll(x, 1, axis=-1) - x + forcing)


def rk4(x, dt, forcing=8.0):
    k1 = tendency(x, forcing)
    k2 = tendency(x + 0.5 * dt * k1, forcing)
    k3 = tendency(x + 0.5 * dt * k2, forcing)
    k4 = tendency(x + dt * k3, forcing)
    return x + dt * (k1 + 2*k2 + 2*k3 + k4) / 6


def gaspari_cohn(s):
    """Gaspari–Cohn taper. Input is nonnegative distance / half-width."""
    z = np.abs(np.asarray(s, dtype=float))
    y = np.zeros_like(z)
    a = z <= 1
    x = z[a]
    y[a] = 1 - (5/3)*x**2 + (5/8)*x**3 + 0.5*x**4 - 0.25*x**5
    b = (z > 1) & (z < 2)
    x = z[b]
    y[b] = 4 - 5*x + (5/3)*x**2 + (5/8)*x**3 - 0.5*x**4 + x**5/12 - 2/(3*x)
    return np.clip(y, 0, 1)


def periodic_taper(n, half_width):
    i = np.arange(n)
    d = np.abs(i[:, None] - i[None, :])
    return gaspari_cohn(np.minimum(d, n-d) / half_width)


def network_sites(n, offset):
    if n != 40:
        raise ValueError("This experiment has 40 sites and two 10-site networks.")
    return {
        "free": np.empty(0, dtype=int),
        "uniform10": (offset + np.arange(0, n, 4)) % n,
        "cluster10": (offset + np.arange(10)) % n,
        "dense40": (offset + np.arange(n)) % n,
    }


def analyze(forecast, sites, observations, variance, taper, inflation=1.0):
    """One serial deterministic EnSRF analysis at direct observed sites.

    Only observations at the supplied sites enter. Members are rows. The
    forecast is not mutated. An empty observation network is a free forecast.
    """
    if len(observations) != len(sites):
        raise ValueError("Expected exactly one observation per observed site.")
    if len(sites) == 0:
        return forecast.copy()
    mean = forecast.mean(axis=0)
    anomaly = (forecast - mean) * inflation
    dof = len(forecast) - 1
    for j, obs in zip(sites, observations):
        # Direct observation operator: predicted measurement is state[j].
        h = anomaly[:, j].copy()
        cross = h @ anomaly / dof
        total = cross[j] + variance
        gain = taper[j] * (cross / total)
        mean = mean + gain * (obs - mean[j])
        # Whitaker & Hamill serial square-root update for scalar observations.
        alpha = 1.0 / (1.0 + np.sqrt(variance / total))
        anomaly = anomaly - np.outer(h, alpha * gain)
    return mean + anomaly


def rmse(err):
    return float(np.sqrt(np.mean(np.square(err))))


def simulate(seed, cfg=Config(), return_final=False):
    """Return cycle, retained-time, spatial rows and network offset for one seed.

    With return_final=True append a dict of final truth and analyzed ensembles.
    """
    if not (0 <= cfg.burn_in < cfg.cycles and cfg.members >= 2 and cfg.sigma_obs > 0
            and cfg.localization_half_width > 0 and cfg.steps_per_cycle >= 1):
        raise ValueError("Invalid cycle count, ensemble size, noise, localization or stepping.")
    rng_truth, rng_initial, rng_obs, rng_net = [
        np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(4)
    ]
    truth = cfg.forcing + rng_truth.normal(0, 1, cfg.n)
    for _ in range(cfg.spinup_steps):
        truth = rk4(truth, cfg.dt, cfg.forcing)
    # Perfect-model twin: imperfect prior center. All networks share members.
    center = truth + rng_initial.normal(0, cfg.sigma_initial, cfg.n)
    anomalies = rng_initial.normal(0, cfg.sigma_initial, (cfg.members, cfg.n))
    initial = center + (anomalies - anomalies.mean(axis=0))
    offset = int(rng_net.integers(cfg.n))
    sites = network_sites(cfg.n, offset)
    missing = {k: ~np.isin(np.arange(cfg.n), v) for k, v in sites.items()}
    # Consistent independent verification mask, identical for all four methods.
    common = missing["uniform10"] & missing["cluster10"]
    taper = periodic_taper(cfg.n, cfg.localization_half_width)
    # Concatenate truth and all ensembles for vectorized independent integration.
    # The ODE only couples entries along the final (site) axis.
    states = np.concatenate([truth[None, :]] + [initial.copy() for _ in NAMES])
    rows = []
    site_sse = {k: np.zeros(cfg.n) for k in NAMES}
    for cycle in range(1, cfg.cycles + 1):
        for _ in range(cfg.steps_per_cycle):
            states = rk4(states, cfg.dt, cfg.forcing)
        truth = states[0]
        # Drawing a full array means any two networks see identical readings on
        # all shared sites. The assimilation code receives only its own subset.
        all_obs = truth + rng_obs.normal(0, cfg.sigma_obs, size=cfg.n)
        groups = states[1:].reshape(len(NAMES), cfg.members, cfg.n)
        for k, forecast in zip(NAMES, groups):
            prior = rmse(forecast.mean(axis=0) - truth)
            if k != "free":
                forecast[:] = analyze(forecast, sites[k], all_obs[sites[k]],
                                      cfg.sigma_obs**2, taper, cfg.inflation)
            err = forecast.mean(axis=0) - truth
            rows.append(dict(seed=seed, cycle=cycle, network=k, prior_rmse=prior,
                             analysis_rmse=rmse(err),
                             unobserved_rmse=(rmse(err[missing[k]])
                                               if k in ("uniform10", "cluster10") else None),
                             common_unobserved_rmse=rmse(err[common])))
            if cycle > cfg.burn_in:
                site_sse[k] += err**2
    if not np.isfinite(states).all():
        raise ArithmeticError("Non-finite state in simulation.")
    means, spatial = [], []
    for k in NAMES:
        kept = [r for r in rows if r["network"] == k and r["cycle"] > cfg.burn_in]
        avg = {m: (float(np.mean([r[m] for r in kept])) if kept[0][m] is not None
                   else None) for m in METRICS}
        means.append(dict(seed=seed, network=k, **avg))
        for i, value in enumerate(np.sqrt(site_sse[k] / len(kept))):
            spatial.append(dict(seed=seed, network=k, site=i,
                                relative_site=(i-offset) % cfg.n,
                                observed=int(not missing[k][i]), rmse=float(value)))
    outputs = rows, means, spatial, offset
    if return_final:
        final = {"truth": states[0].copy(), **{
            k: v.copy() for k,v in zip(NAMES,states[1:].reshape(len(NAMES), cfg.members, cfg.n))
        }}
        return (*outputs, final)
    return outputs


def paired(left, right, metric, means):
    """Paired percentile-bootstrap CI, resampling whole independent seeds."""
    a = {r["seed"]: r[metric] for r in means if r["network"] == left}
    b = {r["seed"]: r[metric] for r in means if r["network"] == right}
    delta = np.array([a[i] - b[i] for i in sorted(a)])
    draws = np.random.default_rng(20261210).choice(delta, size=(10000, len(delta)))
    return dict(left=left, right=right, metric=metric, mean=float(delta.mean()),
                bootstrap95=np.quantile(draws.mean(axis=1), [0.025,0.975]).tolist(),
                positive_count=int((delta > 0).sum()), n=len(delta),
                seed_differences=delta.tolist())


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def run(cfg, seeds, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cycle_rows, seed_rows, spatial_rows, offsets = [], [], [], {}
    for seed in seeds:
        a,b,c,offset = simulate(seed, cfg)
        cycle_rows.extend(a)
        seed_rows.extend(b)
        spatial_rows.extend(c)
        offsets[str(seed)] = offset
    networks = {}
    for key in NAMES:
        by_network = [r for r in seed_rows if r["network"] == key]
        networks[key] = {m: (float(np.mean([r[m] for r in by_network]))
                             if by_network[0][m] is not None else None) for m in METRICS}
    result = dict(config=asdict(cfg), seeds=list(seeds), site_offsets=offsets,
                  networks=networks, paired={
                    "cluster_minus_uniform": paired("cluster10","uniform10","analysis_rmse",seed_rows),
                    "cluster_minus_uniform_forecast": paired("cluster10","uniform10","prior_rmse",seed_rows),
                    "cluster_minus_uniform_common": paired("cluster10","uniform10","common_unobserved_rmse",seed_rows),
                    "free_minus_uniform": paired("free","uniform10","analysis_rmse",seed_rows),
                  },
                  notes=["State, time and RMSE are dimensionless model units.",
                         "Mean spatial RMSE per cycle, arithmetic mean over retained cycles, then seeds.",
                         "Common unobserved sites are unobserved by both sparse networks (23 of 40).",
                         "The dense network does observe these sites. Free gets no observations or inflation.",
                         "Paired CIs bootstrap independent seeds, 10000 draws; no time-step independence assumed.",
                         "Single perfect-model parameter setting. Results do not measure real weather forecast skill."])
    write_csv(out / "per_cycle.csv", cycle_rows)
    write_csv(out / "per_seed.csv", seed_rows)
    write_csv(out / "spatial.csv", spatial_rows)
    (out / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n",encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--seeds", type=int, default=12, help="number of independent matched replicates")
    parser.add_argument("--first-seed", type=int, default=0)
    for name in ("cycles", "burn_in", "members", "sigma_obs", "localization_half_width", "inflation"):
        default = getattr(Config(), name)
        parser.add_argument("--"+name.replace("_","-"), type=type(default), default=default)
    args = parser.parse_args()
    if args.seeds < 1 or args.first_seed < 0:
        parser.error("Use a positive replicate count and a nonnegative first seed.")
    cfg = replace(Config(), **{k: v for k,v in vars(args).items() if k in Config.__dataclass_fields__})
    result = run(cfg, range(args.first_seed, args.first_seed + args.seeds), args.out)
    for k in NAMES:
        print(k, "analysis RMSE:", round(result["networks"][k]["analysis_rmse"], 4))
    print("Paired (cluster minus uniform):", result["paired"]["cluster_minus_uniform"])


if __name__ == "__main__":
    main()
