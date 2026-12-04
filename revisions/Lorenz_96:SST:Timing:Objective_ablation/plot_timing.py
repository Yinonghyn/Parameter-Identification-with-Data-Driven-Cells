"""R2.7: compact mean forward/backward timing bars; plt.show(), no saves."""

from pathlib import Path
import pickle
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.path import Path as PlotPath
from matplotlib.patches import PathPatch

INPUT_PICKLE = "time_methods_results/forward_backward_timing.pkl"
FIGURE_SIZE = (3.2, 2.1)
FIGURE_DPI = 300
FONT_SIZE = 7
LOG_TIME_AXIS = True  # Useful when full OT and pointwise differ by orders of magnitude.
BAR_ALPHA = 0.6
COLORS = {"pointwise": "#666666", "frobenius": "darkgreen", "full_ot": "darkblue", "column_ot": "darkred"}


def plot_study(study):
    cells = study["config"]["CELL_COUNTS"]
    groups = [("pointwise", None)] + [(m, c) for m in ("frobenius", "column_ot", "full_ot") for c in cells]
    with plt.style.context("classic"), plt.rc_context({"font.size": FONT_SIZE}):
        fig, ax = plt.subplots(figsize=FIGURE_SIZE, dpi=FIGURE_DPI, facecolor="white")
        for position, (method, count) in enumerate(groups, 1):
            records = [r for r in study["runs"] if r["method"] == method and r["n_cells"] == count]
            values = np.array([r["seconds"] for r in records if r["status"] == "completed"
                               and np.isfinite(r["seconds"]) and r["seconds"] > 0]) * 1000
            print(f"[plot] {method}, cells={count}: n={len(values)}/{len(study['config']['PARTITION_SEEDS'])}; "
                  f"mean={np.mean(values) if len(values) else np.nan:.6g} ms; "
                  f"SD={np.std(values, ddof=1) if len(values)>1 else np.nan:.6g} ms")
            for record in records:
                if record["status"] != "completed":
                    print(f"[failed] seed={record['partition_seed']}: {record.get('error', 'unknown error')}")
            if len(values):
                ax.bar(position, np.mean(values), width=.45, color=COLORS[method],
                       alpha=BAR_ALPHA, edgecolor="none", zorder=3)
            else:
                ax.text(position, .03, "No data", transform=ax.get_xaxis_transform(),
                        ha="center", va="bottom", fontsize=7, rotation=90)
        ax.set_xticks(range(1, len(groups)+1))
        ax.set_xticklabels(["PW" if m == "pointwise" else str(c) for m,c in groups], fontsize=7)
        # Underbraces sit directly below the cell counts and above group labels.
        for method, label in (("frobenius", "Frobenius"), ("column_ot", "Row OT"), ("full_ot", "Full OT")):
            positions = [i for i, (m, _) in enumerate(groups, 1) if m == method]
            left, right = min(positions) - .32, max(positions) + .32
            middle = (left + right) / 2
            y, depth = -.105, .025
            vertices = [(left, y),
                        (left + .05, y-depth), (left + .15, y-depth), (left + .3, y-depth),
                        (middle-.12, y-depth), (middle-.08, y-depth), (middle, y-2*depth),
                        (middle+.08, y-depth), (middle+.12, y-depth), (right-.3, y-depth),
                        (right-.15, y-depth), (right-.05, y-depth), (right, y)]
            brace = PathPatch(PlotPath(vertices, [PlotPath.MOVETO] + [PlotPath.CURVE4]*12),
                              transform=ax.get_xaxis_transform(), clip_on=False,
                              facecolor="none", edgecolor="black", linewidth=.65)
            ax.add_patch(brace)
            ax.text(middle, -.195, label, transform=ax.get_xaxis_transform(),
                    ha="center", va="top", fontsize=7)
        ax.set_xlim(.4, len(groups)+.6)
        if LOG_TIME_AXIS:
            ax.set_yscale("log")
        else:
            ax.set_ylim(bottom=0)
        ax.set_ylabel("Mean time (ms)", fontsize=8, labelpad=2)
        ax.grid(axis="y", linestyle=":", alpha=.25)
        ax.tick_params(direction="in", top=False, right=True)
        ax.spines["top"].set_visible(False)
        ax.tick_params(axis="both", labelsize=7, pad=2)
        fig.subplots_adjust(left=.18, right=.985, top=.97, bottom=.245)
        plt.show()
        plt.close(fig)


def main():
    with (Path(__file__).resolve().parent / INPUT_PICKLE).open("rb") as handle:
        plot_study(pickle.load(handle))


if __name__ == "__main__":
    main()
