"""Plot the start and end of a learning-gcm run using its saved grid fields."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize


def plot_run(directory, destination):
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    with np.load(directory / "fields.npz", allow_pickle=False) as saved:
        latitude = saved["latitude_deg"]
        longitude = saved["longitude_deg"]
        fields = [saved[k] * 1e5 for k in ("initial_vorticity_s_inv", "final_vorticity_s_inv")]

    # Place each cell boundary at the midpoint between its two neighbouring centres.
    # Repeat the dateline column so its two halves appear at the edges of the map.
    longitude = (longitude + 180) % 360 - 180
    order = np.argsort(longitude)
    longitude = longitude[order]
    dx = longitude[1] - longitude[0]
    lon_edges = np.r_[longitude - dx / 2, longitude[0] + 360 - dx / 2, longitude[0] + 360 + dx / 2]
    lat_edges = np.r_[-90, (latitude[:-1] + latitude[1:]) / 2, 90]
    magnitude = max(np.max(np.abs(field)) for field in fields) or 1.0
    norm = Normalize(-magnitude, magnitude)

    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(10.8, 4.65))
    fig.subplots_adjust(left=0.072, right=0.975, bottom=0.27, top=0.73, wspace=0.09)
    case_title = "Rossby–Haurwitz wave" if summary["case"] == "rossby" else "Interacting vorticity waves"
    fig.text(0.072, 0.915, case_title, fontsize=20, color="#142a3a", weight="bold")
    description = f"T{summary['truncation']}  ·  {summary['nlat']} × {summary['nlon']} Gaussian grid"
    if "crest_displacement_deg_east_mod_120" in summary:
        shift = summary["crest_displacement_deg_east_mod_120"]
        direction = "west" if shift < 0 else "east"
        description += f"  ·  Crest shift: {abs(shift):.1f}° {direction} (modulo 120°)"
    fig.text(0.072, 0.846, description, fontsize=11, color="#405361")

    times = [summary["initial_time_seconds"], summary["time_seconds"]]
    for ax, field, endpoint, time in zip(axes, fields, ("Initial", "Simulated"), times):
        grid = field[:, order]
        extended = np.column_stack((grid, grid[:, 0]))
        image = ax.pcolormesh(lon_edges, lat_edges, extended, cmap="RdBu_r", norm=norm)
        ax.set(xlim=(-180, 180), ylim=(-90, 90), aspect="equal")
        ax.set_title(f"{endpoint}   {time / 3600:g} h", loc="left", fontsize=12, pad=8)
        ax.set_xticks([-180, -90, 0, 90, 180], ["180°", "90°W", "0°", "90°E", "180°"])
        ax.set_yticks([-60, 0, 60], ["60°S", "0°", "60°N"])
        ax.tick_params(labelsize=9, colors="#405361", length=3)
        for spine in ax.spines.values():
            spine.set_color("#778996")
    axes[0].set_ylabel("Latitude")
    fig.text(0.53, 0.203, "Longitude", ha="center", fontsize=10)
    scale_axis = fig.add_axes([0.31, 0.12, 0.43, 0.027])
    colorbar = fig.colorbar(image, cax=scale_axis, orientation="horizontal",
                           ticks=np.linspace(-magnitude, magnitude, 5), format="%.2g")
    colorbar.set_label(r"Relative vorticity ($10^{-5}$ s$^{-1}$)", fontsize=10, labelpad=2)
    colorbar.ax.tick_params(labelsize=9, length=3)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=170, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path, help="directory created by python -m learning_gcm")
    parser.add_argument("--out", required=True, type=Path, help="destination PNG or PDF")
    args = parser.parse_args()
    plot_run(args.run_directory, args.out)
