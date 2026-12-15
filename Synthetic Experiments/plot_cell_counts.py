"""Plot saved R2.4 results without rerunning simulation or K-means.

Run cell_counts.py first. Figures are displayed with plt.show().
"""

import pickle
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, FuncFormatter, LogLocator, NullFormatter

INPUT_PICKLE = "cell_counts_results/ulam_statistics.pkl"

# Histogram settings.
COUNT_HISTOGRAM_BINS = 20  # Used only when COUNT_LOG_X is False.
COUNT_BINS_PER_DECADE = 5  # Number of equal log-width intervals per decade.
COUNT_LOG_X = True  # Separate zero bin, then a true logarithmic positive axis.
COUNT_ZERO_WIDTH = 0.4  # Width of zero section relative to positive section (4).
COUNT_AXIS_BREAK_GAP = 0.055
COUNT_ALPHA = 0.9
COUNT_SHOW_MEAN = True
COUNT_SHOW_STATS = False
COUNT_FIGURE_SIZE = (5, 4)
COUNT_PANEL_HSPACE = 0.15
COUNT_PANEL_WSPACE = 0.04
COUNT_MARGINS = (0.13, 0.98, 0.12, 0.98)  # Left, right, bottom, top.
COUNT_AXES_LINEWIDTH = 0.7
COUNT_MEAN_LINEWIDTH = 0.8
PROBABILITY_HISTOGRAM_BINS = 40
INCLUDE_ZERO_PROBABILITIES = True
HISTOGRAM_AS_FRACTION = False
HISTOGRAM_ALPHA = 0.5
HISTOGRAM_TYPE = "bar"  # "bar", "step", or "stepfilled".
HISTOGRAM_EDGE_COLOR = None  # None uses the corresponding mesh color.
HISTOGRAM_LINEWIDTH = 0.5
COUNT_LOG_Y = False
PROBABILITY_LOG_Y = True

# Axis limits: (lower, upper), or None for automatic limits.
# Each pair of mesh panels shares the same limits for a given system.
COUNT_XLIMS = (None,None)  # (Lorenz-63, Lorenz-96), e.g. ((0, 50000), (0, 100000)).
COUNT_YLIMS = (None,None)
PROBABILITY_XLIMS = ((0, 1), (0, 1))
PROBABILITY_YLIMS = (None, None)

# Figure appearance (sizes in inches).
FIGURE_DPI = 300
FIGURE_BACKGROUND = "white"
UNIFORM_COLOR = "royalblue"
KMEANS_COLOR = "salmon"
MAIN_FIGURE_SIZE = (5, 4)
FONT_SIZE = 8
TICK_FONT_SIZE = 7
LEGEND_FONT_SIZE = 7
GRID_ALPHA = 0.2
LAYOUT_PAD = 0.3
LAYOUT_H_PAD = 0.6
LAYOUT_W_PAD = 0.3

# Optional geometry plots.
TRAJECTORY_COLOR = "steelblue"
CENTER_COLOR = "darkorange"
CENTER_EDGE_COLOR = "black"
SHOW_ROUGH_PLOTS = True
ROUGH_FIGURE_SIZE = (13, 5)
ROUGH_TRAJECTORY_POINTS = 10_000
L63_PLOT_COORDINATES = (0, 1, 2)
L96_PLOT_COORDINATES = (0, 1, 2)  # Projection of the full 5D partition.


def plot_cell_counts(results):
    with plt.style.context("classic"), plt.rc_context({
        "font.size": FONT_SIZE, "font.family": "DejaVu Sans",
        "axes.linewidth": COUNT_AXES_LINEWIDTH, "pdf.fonttype": 42, "ps.fonttype": 42,
    }):
        fig = plt.figure(figsize=COUNT_FIGURE_SIZE, dpi=FIGURE_DPI,
                         facecolor=FIGURE_BACKGROUND)
        left, right, bottom, top = COUNT_MARGINS
        grid = fig.add_gridspec(2, 2, left=left, right=right, bottom=bottom, top=top,
                               hspace=COUNT_PANEL_HSPACE, wspace=COUNT_PANEL_WSPACE)
        superscripts = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")

        def decade_label(x, pos):
            exponent = int(round(np.log10(x)))
            return "1" if exponent == 0 else ("10" if exponent == 1 else
                                              "10" + str(exponent).translate(superscripts))

        for row, result in enumerate(results):
            arrays = [result[name]["counts"] for name in ("uniform", "kmeans")]
            maximum = max(v.max() for v in arrays)
            if COUNT_LOG_X:
                n_bins = int(np.floor(np.log10(max(1, maximum)) * COUNT_BINS_PER_DECADE)) + 1
                edges = np.logspace(0, n_bins / COUNT_BINS_PER_DECADE, n_bins + 1)
            else:
                edges = np.linspace(-0.5, maximum + 0.5, COUNT_HISTOGRAM_BINS + 1)
            row_axes, heights = [], []
            for col, (values, label, color) in enumerate(zip(
                arrays, ("Uniform", "Unstructured"), (UNIFORM_COLOR, KMEANS_COLOR)
            )):
                if COUNT_LOG_X:
                    # Reserve identical geometry in every panel. Where there are no
                    # empty cells, the narrow zero slot is left blank (no axis/break).
                    panel = grid[row, col].subgridspec(1, 2,
                        width_ratios=(COUNT_ZERO_WIDTH, 4), wspace=COUNT_AXIS_BREAK_GAP)
                    if col == 0 or np.any(values == 0):
                        zero_ax = fig.add_subplot(panel[0, 0], sharey=row_axes[0] if row_axes else None)
                        ax = fig.add_subplot(panel[0, 1], sharey=zero_ax)
                        zero_height = (values == 0).sum() / (len(values) if HISTOGRAM_AS_FRACTION else 1)
                        zero_ax.bar(0, zero_height, width=0.7, color=color, alpha=COUNT_ALPHA,
                                    edgecolor=color if HISTOGRAM_EDGE_COLOR is None else HISTOGRAM_EDGE_COLOR,
                                    linewidth=HISTOGRAM_LINEWIDTH)
                        zero_ax.set(xlim=(-0.65, 0.65), xticks=[0])
                        zero_ax.spines["right"].set_visible(False)
                        ax.spines["left"].set_visible(False)
                        ax.tick_params(axis="y", left=False, labelleft=False)
                        zero_ax.tick_params(axis="y", right=False, labelleft=col == 0)
                        # Break marks indicate the categorical zero / log-axis separation.
                        for part, xedge in ((zero_ax, 1), (ax, 0)):
                            for yedge in (0, 1):
                                part.plot([xedge], [yedge], transform=part.transAxes,
                                          marker=[(-1, -0.6), (1, 0.6)], markersize=2.5,
                                          linestyle="none", color="black", clip_on=False,
                                          markeredgewidth=COUNT_AXES_LINEWIDTH)
                        panel_axes = [zero_ax, ax]
                        heights.append(zero_height)
                    else:
                        ax = fig.add_subplot(panel[0, 1], sharey=row_axes[0])
                        zero_ax = ax
                        panel_axes = [ax]
                        ax.tick_params(axis="y", labelleft=False)
                    positive = values[values > 0]
                    draw_values = positive
                    ax.set_xscale("log")
                    ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1,), numticks=12))
                    ax.xaxis.set_major_formatter(FuncFormatter(decade_label))
                    ax.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10), numticks=100))
                    ax.xaxis.set_minor_formatter(NullFormatter())
                    limits = COUNT_XLIMS[row]
                    ax.set_xlim((max(1, limits[0]) if limits[0] is not None else 1,
                                 limits[1]) if limits is not None else (1, edges[-1]))
                else:
                    ax = fig.add_subplot(grid[row, col], sharey=row_axes[0] if row_axes else None)
                    zero_ax = ax
                    panel_axes = [ax]
                    draw_values = values
                    ax.xaxis.set_major_locator(MaxNLocator(3, integer=True))
                    ax.ticklabel_format(axis="x", style="sci", scilimits=(-3, 3))
                    ax.set_xlim(COUNT_XLIMS[row] or (edges[0], edges[-1]))
                    ax.tick_params(axis="y", labelleft=col == 0)
                weights = np.ones(len(draw_values)) / len(values) if HISTOGRAM_AS_FRACTION else None
                hist, _, _ = ax.hist(draw_values, bins=edges, weights=weights, color=color,
                        alpha=COUNT_ALPHA, histtype=HISTOGRAM_TYPE,
                        edgecolor=color if HISTOGRAM_EDGE_COLOR is None else HISTOGRAM_EDGE_COLOR,
                        linewidth=HISTOGRAM_LINEWIDTH)
                heights.extend(hist)
                if COUNT_SHOW_MEAN:
                    ax.axvline(values.mean(), color="#333333", linestyle="--", linewidth=COUNT_MEAN_LINEWIDTH)
                ax.plot([], [], color=color, linewidth=5, label=label)
                ax.legend(frameon=False, fontsize=LEGEND_FONT_SIZE, loc="upper left",
                          handlelength=0.8, handletextpad=0.3, borderaxespad=0.2)
                if COUNT_SHOW_STATS:
                    ax.text(0.97, 0.97, f"Empty: {(values == 0).sum()}/{len(values)}\nCV: {values.std()/values.mean():.2f}",
                            transform=ax.transAxes, va="top", ha="right", fontsize=7)
                for part in panel_axes:
                    part.tick_params(axis="x", which="major", direction="in", top=True,
                                     labelsize=TICK_FONT_SIZE, length=3, width=COUNT_AXES_LINEWIDTH, pad=2)
                    part.tick_params(axis="x", which="minor", direction="in", top=True, length=1.5, width=0.5)
                    part.tick_params(axis="y", labelsize=TICK_FONT_SIZE, length=3, width=COUNT_AXES_LINEWIDTH, pad=2)
                    part.grid(axis="y", alpha=GRID_ALPHA, linewidth=0.5)
                    part.set_axisbelow(True)
                if col == 0:
                    quantity = "Fraction of cells" if HISTOGRAM_AS_FRACTION else "Number of cells"
                    zero_ax.set_ylabel(f"{result['system']}\n{quantity}", labelpad=3)
                if row == len(results) - 1:
                    ax.set_xlabel("Samples per cell", labelpad=3)
                row_axes.extend(panel_axes)
            if COUNT_LOG_Y:
                row_axes[0].set_yscale("log")
            else:
                row_axes[0].yaxis.set_major_locator(MaxNLocator(3, integer=not HISTOGRAM_AS_FRACTION))
            if COUNT_YLIMS[row] is not None:
                row_axes[0].set_ylim(COUNT_YLIMS[row])
            elif not COUNT_LOG_Y:
                row_axes[0].set_ylim(0, max(heights) * 1.15)
        plt.show()
        plt.close(fig)


def plot_comparison(results, config):
    with plt.style.context("classic"), plt.rc_context({"font.size": FONT_SIZE}):
        for metric in ("probabilities",):
            fig, axes = plt.subplots(2, 2, figsize=MAIN_FIGURE_SIZE,
                                     facecolor=FIGURE_BACKGROUND, dpi=FIGURE_DPI,
                                     sharex="row", sharey="row")
            for row, result in enumerate(results):
                meshes = (result["uniform"], result["kmeans"])
                if metric == "counts":
                    arrays = [mesh["counts"] for mesh in meshes]
                    edges = np.linspace(0, max(x.max() for x in arrays) + 1,
                                        COUNT_HISTOGRAM_BINS + 1)
                else:
                    arrays = []
                    for mesh in meshes:
                        values = mesh["matrix"][np.isfinite(mesh["matrix"])]
                        if not INCLUDE_ZERO_PROBABILITIES:
                            values = values[values > 0]
                        arrays.append(values)
                    edges = np.linspace(0, 1, PROBABILITY_HISTOGRAM_BINS + 1)
                for col, (values, label, color) in enumerate(zip(
                    arrays, ("Uniform", "Unstructured"), (UNIFORM_COLOR, KMEANS_COLOR)
                )):
                    ax = axes[row, col]
                    weights = np.ones(len(values)) / len(values) if HISTOGRAM_AS_FRACTION else None
                    ax.hist(values, bins=edges, weights=weights, color=color,
                            alpha=HISTOGRAM_ALPHA, histtype=HISTOGRAM_TYPE,
                            edgecolor=color if HISTOGRAM_EDGE_COLOR is None else HISTOGRAM_EDGE_COLOR,
                            linewidth=HISTOGRAM_LINEWIDTH, label=label)
                    ax.legend(frameon=False, fontsize=LEGEND_FONT_SIZE, loc="upper right",
                              handlelength=0.8, handletextpad=0.3, borderaxespad=0.2)
                    ax.tick_params(direction="in", top=True, right=True, labelsize=TICK_FONT_SIZE, pad=2)
                    ax.grid(axis="y", alpha=GRID_ALPHA)
                    if (metric == "probabilities" and PROBABILITY_LOG_Y) or (metric == "counts" and COUNT_LOG_Y):
                        ax.set_yscale("log")
                    xlims = COUNT_XLIMS[row] if metric == "counts" else PROBABILITY_XLIMS[row]
                    ylims = COUNT_YLIMS[row] if metric == "counts" else PROBABILITY_YLIMS[row]
                    if xlims is not None:
                        ax.set_xlim(xlims)
                    if ylims is not None:
                        ax.set_ylim(ylims)
                    if col == 0:
                        quantity = "Fraction" if HISTOGRAM_AS_FRACTION else (
                            "Number of cells" if metric == "counts" else "Number of matrix entries"
                        )
                        ax.set_ylabel(f"{result['system']}\n{quantity}", labelpad=2)
                    ax.set_xlabel("Samples per cell $N_i$" if metric == "counts"
                                  else "Transition probability $M_{ij}$", labelpad=2)
            fig.tight_layout(pad=LAYOUT_PAD, h_pad=LAYOUT_H_PAD, w_pad=LAYOUT_W_PAD)
            plt.show()
            plt.close(fig)


def plot_rough_geometry(results):
    with plt.style.context("classic"):
        fig = plt.figure(figsize=ROUGH_FIGURE_SIZE, facecolor=FIGURE_BACKGROUND, dpi=FIGURE_DPI)
        for panel, (result, coordinates) in enumerate(
            zip(results, (L63_PLOT_COORDINATES, L96_PLOT_COORDINATES)), start=1
        ):
            ax = fig.add_subplot(1, 2, panel, projection="3d")
            points = result["points"][:ROUGH_TRAJECTORY_POINTS, coordinates]
            centers = result["centers"][:, coordinates]
            ax.plot(*points.T, color=TRAJECTORY_COLOR, linewidth=0.4, alpha=0.6, label="Trajectory")
            ax.scatter(*centers.T, color=CENTER_COLOR, edgecolors=CENTER_EDGE_COLOR, s=45,
                       label="K-means centers", depthshade=False)
            ax.set_title(f"{result['system']} (coordinate projection)")
            ax.set_xlabel(f"$x_{coordinates[0]+1}$")
            ax.set_ylabel(f"$x_{coordinates[1]+1}$")
            ax.set_zlabel(f"$x_{coordinates[2]+1}$")
            ax.legend(fontsize=10)
        fig.suptitle("Trajectory and mesh-center inspection")
        fig.tight_layout()
        plt.show()
        plt.close(fig)


def main():
    path = Path(INPUT_PICKLE)
    if not path.is_absolute():
        path = Path(__file__).resolve().parent / path
    with path.open("rb") as handle:
        saved = pickle.load(handle)
    plot_cell_counts(saved["results"])
    plot_comparison(saved["results"], saved["config"])
    if SHOW_ROUGH_PLOTS:
        plot_rough_geometry(saved["results"])


if __name__ == "__main__":
    main()
