"""Plot both initializations and persistence from the common-mask daily records."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    figure, axes = plt.subplots(2, 3, figsize=(10.2, 5.5), sharex=True, sharey="row")
    for col, case in enumerate(("winter2020", "summer2020", "typhoon2020")):
        def read(prefix):
            result = json.loads((args.data / f"{prefix}-{case}.json").read_text(encoding="utf-8"))
            if result.get("verification_mask") != "intersection_of_direct_nudged_and_analyses":
                raise ValueError("Use the outputs from forecast_era5.py --compare")
            return result["daily_verification"]
        direct, nudged = read("forecast"), read("forecast-nudged")
        for row, (key, label) in enumerate((("T850_K", "850 hPa temperature (K)"),
                                            ("Z500_m", "500 hPa height (m)"))):
            ax = axes[row, col]
            days = [r["lead_hours"] / 24 for r in direct]
            for records, metric, name, color, style in (
                (direct, "model_rmse", "Direct", "#116466", "-"),
                (nudged, "model_rmse", "12 h nudging", "#b34d1a", "--"),
                (direct, "persistence_rmse", "Persistence", "#505766", ":"),
            ):
                ax.plot(days, [r[key][metric] for r in records], color=color,
                        linestyle=style, linewidth=2, label=name)
            ax.grid(axis="y", alpha=.23)
            ax.spines[["top", "right"]].set_visible(False)
            ax.set(xticks=range(0, 11, 2), xlim=(0, 10))
            if not col:
                ax.set_ylabel(label)
            if not row:
                ax.set_title(direct[0]["valid_utc"][:10])
            else:
                ax.set_xlabel("Forecast lead (days)")
    for row_axes in axes:
        maximum = max(max(line.get_ydata()) for panel in row_axes for line in panel.lines)
        row_axes[0].set_ylim(0, 1.06 * maximum)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.suptitle("Area-weighted forecast RMSE against ERA5", y=.98)
    figure.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, .94), ncols=3, frameon=False)
    figure.tight_layout(rect=(0, 0, 1, .87))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.out, dpi=150, bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    main()
