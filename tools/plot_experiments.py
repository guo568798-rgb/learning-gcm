"""Plot the archived model output alongside its own controls and persistence baseline."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def series(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return {int(row["year"]): float(row["lowest_air_temperature_K"]) for row in csv.DictReader(stream)}


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docs", type=Path, default=root/"docs")
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    base = a.docs/"results"
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    colors = ["#006d77", "#954420", "#40559e"]
    cases = [("historical","control","Warm start",0,colors[0]),
             ("historical-cold","control-cold","Cold start",0,"#718e41"),
             ("one-percent","control","1% per year",1,colors[1]),
             ("abrupt4x","control","Abrupt 4×",1,colors[2])]
    for name, reference, label, panel, color in cases:
        data = series(base/(name+".csv"))
        control = series(base/(reference+".csv"))
        years = sorted(set(data).intersection(control))
        if len(years) != len(data):
            raise ValueError(f"Missing paired control years for {name}")
        ax = axes[0,panel]
        ax.plot(np.array(years) if panel == 0 else np.arange(1,len(years)+1),
                [data[y]-control[y] for y in years], label=label, color=color, lw=1.2)
    axes[0,0].set(title="Historical CO₂", xlabel="Calendar year", ylabel="Lowest-layer ΔT (K)")
    axes[0,1].set(title="Idealized CO₂", xlabel="Experiment year", ylabel="Lowest-layer ΔT (K)")
    for ax in axes[0]:
        ax.legend(frameon=False, fontsize=8)
        ax.axhline(0, color="#777777", linewidth=.6)
    for ax, field, name in zip(axes[1], ["T850_K","Z500_m"],["T850 (K)", "Z500 (m)"]):
        for color, case in zip(colors, ["winter2020","summer2020","typhoon2020"]):
            verify = json.loads((a.docs/"experiments"/f"forecast-{case}.json").read_text(encoding="utf-8"))
            rows = verify["daily_verification"]
            lead = [r["lead_hours"]/24 for r in rows]
            ax.plot(lead,[r[field]["model_rmse"]-r[field]["persistence_rmse"] for r in rows],
                    label=verify["parameters"]["start"][:10], color=color, lw=1.5)
        ax.axhline(0, color="#555555", linewidth=.7)
        ax.set(title=name, xlabel="Forecast lead (days)", ylabel="RMSE minus persistence")
    axes[1,0].legend(frameon=False, fontsize=8)
    for ax in axes.flat:
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y", linewidth=.4, alpha=.3)
    a.out.parent.mkdir(exist_ok=True,parents=True)
    fig.savefig(a.out, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
