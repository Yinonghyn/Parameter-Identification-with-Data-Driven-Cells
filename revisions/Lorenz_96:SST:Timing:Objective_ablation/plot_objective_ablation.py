"""Plot paired objective-ablation results as means ±1 sample SD across seeds."""

import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator, StrMethodFormatter

INPUT_PICKLE = "objective_ablation_results/matching_loss_noise_sweep2.pkl"
SPLIT_SIZE = (7.2, 5.6)
OVERVIEW_SIZE = (8, 4.5)
FIGURE_DPI = 300
MARKER_SIZE = 5.5
LINE_WIDTH = 1.7
PANELS = [("column_ot", "Row-wise OT"), ("full_ot", "Full OT")]
# OT ground costs use circles (centroids) and squares (indices).
METHOD_STYLES = {
    ("column_ot", "centroids"): ("Row-wise OT", "centers", "tab:blue", "-", "o", True),
    ("column_ot", "kmeans"): ("Row-wise OT", "indices", "tab:orange", "-", "s", True),
    ("full_ot", "centroids"): ("Full OT", "centers", "tab:purple", "-", "o", True),
    ("full_ot", "kmeans"): ("Full OT", "indices", "tab:red", "-", "s", True),
    ("frobenius", None): ("Frobenius", None, "tab:green", "-", "D", True),
    ("pointwise", None): ("Pointwise", None, "tab:brown", "-", "^", True),
}


def method_key(record, study):
    # Older single-loss studies store the objective only in the common config.
    loss = record.get("matching_loss", study["config"]["common"].get("MATCHING_LOSS"))
    return loss, record["geometry"] if loss in {"full_ot", "column_ot"} else None


def paired_statistics(study, metric, methods, noise_levels):
    seeds = study["config"]["training_seeds"]
    groups = {}
    for record in study["runs"]:
        if record["status"] == "completed":
            groups.setdefault((record["noise_level"], record["seed"]), []).append(record)

    means = np.full((len(methods), len(noise_levels)), np.nan)
    sds = np.full_like(means, np.nan)
    expected = set(methods)
    for j, noise in enumerate(noise_levels):
        paired = []
        for seed in seeds:
            records = groups.get((noise, seed), [])
            results = {method_key(r, study): r["results"] for r in records}
            if len(records) != len(methods) or results.keys() != expected:
                continue
            if metric == "W2_error" and not all(r.get("W2_converged", False) for r in results.values()):
                continue
            values = [results[method][metric] for method in methods]
            if np.isfinite(values).all():
                paired.append(values)
        if paired:
            means[:, j] = np.mean(paired, axis=0)
        if len(paired) > 1:
            sds[:, j] = np.std(paired, axis=0, ddof=1)
        for i, (loss, geometry) in enumerate(methods):
            print(f"[plot] {metric}, {loss}, {geometry}, noise={noise:g}: "
                  f"n={len(paired)}/{len(seeds)}, mean={means[i, j]:.6g}, SD={sds[i, j]:.6g}")
    return means, sds


def draw_metric_row(axes, panels, methods, noise_levels, means, sds, ylabel, *, overview, first_row):
    # In the overviews, group intervals around the labeled experimental noise level.
    spacing = np.diff(noise_levels).min() if len(noise_levels) > 1 else 0.25
    offsets = np.linspace(-0.15, 0.15, len(methods)) * spacing if len(methods) > 1 else [0]
    for ax, (loss, title) in zip(axes, panels):
        has_data = False
        for i, method in enumerate(methods):
            name, geometry, color, linestyle, marker, filled = METHOD_STYLES[method]
            if not overview and geometry and method[0] != loss:
                continue
            label = name
            if geometry:
                label = f"{name} ({geometry})" if overview else geometry.capitalize()
            mean, sd = means[i], sds[i]
            has_data |= np.isfinite(mean).any()
            x = noise_levels + offsets[i] if overview else noise_levels
            ax.plot(x, mean, label=label, color=color, linestyle=linestyle, linewidth=LINE_WIDTH,
                    marker=marker, markersize=MARKER_SIZE, markeredgewidth=0.9, markeredgecolor=color,
                    markerfacecolor=color if filled else "white", zorder=3)
            if overview:
                valid = np.isfinite(sd)
                ax.errorbar(x[valid], mean[valid], yerr=sd[valid], fmt="none",
                            ecolor=color, elinewidth=0.6, capsize=2.5, capthick=0.6, zorder=2)
            else:
                ax.fill_between(x, mean - sd, mean + sd, color=color, alpha=0.14, linewidth=0)
                # A band needs two neighboring points. Show isolated SDs as intervals.
                valid = np.isfinite(sd)
                neighbors = np.r_[False, valid[:-1]] | np.r_[valid[1:], False]
                isolated = valid & ~neighbors
                if isolated.any():
                    ax.errorbar(x[isolated], mean[isolated], yerr=sd[isolated], fmt="none",
                                ecolor=color, capsize=2, elinewidth=0.85)
        if title and first_row:
            ax.set_title(title, pad=6)
        ax.grid(axis="y", color="0.9", linewidth=0.45, linestyle="-")
        ax.set_axisbelow(True)
        ax.tick_params(direction="out", top=False, right=False, length=3, width=0.7, pad=3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_xticks(noise_levels)
        ax.set_xlabel(r"Noise $\sigma$")
        ax.tick_params(axis="x", labelbottom=True)
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 2.5, 4, 5, 10]))
        if not overview and first_row:
            ax.legend(loc="upper left", numpoints=1, handlelength=2.4, frameon=False,
                      borderaxespad=0.25, labelspacing=0.32)
        if not has_data:
            ax.text(0.5, 0.5, "No paired data", ha="center", va="center",
                    transform=ax.transAxes, color="0.45")

    pad = spacing * (0.29 if overview else 0.12)
    axes[0].set_xlim(noise_levels[0] - pad, noise_levels[-1] + pad)
    extent = np.nan_to_num(sds, nan=0)
    finite = np.isfinite(means)
    lo = min(0, (means - extent)[finite].min()) if finite.any() else 0
    hi = (means + extent)[finite].max() if finite.any() else 1
    margin = 0.05 * (hi - lo) or 0.05
    axes[0].set_ylim(lo - margin if lo < 0 else 0, hi + margin)
    axes[0].set_ylabel(ylabel)


def plot_figure(study, metrics, *, overview, basename, output_directory, show):
    noise_levels = np.array(sorted(study["config"]["noise_levels"]), dtype=float)
    if not len(noise_levels):
        raise ValueError("The study has no noise levels to plot.")
    if "methods" in study["config"]:
        requested = {(m["matching_loss"], m["geometry"]) for m in study["config"]["methods"]}
    else:
        requested = {method_key(r, study) for r in study["runs"]}
    unknown = requested.difference(METHOD_STYLES)
    if unknown:
        raise ValueError(f"Unknown ablation methods: {unknown}")
    methods = [method for method in METHOD_STYLES if method in requested]
    style = {
        "font.family": "DejaVu Sans", "font.size": 9, "axes.labelsize": 10,
        "axes.titlesize": 10, "axes.linewidth": 0.7, "legend.fontsize": 8.5,
        "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
        "pdf.fonttype": 42, "ps.fonttype": 42, "mathtext.fontset": "dejavusans",
    }
    with plt.style.context("classic"), plt.rc_context(style):
        panels = [(None, None)] if overview else PANELS
        split_grid = len(metrics) > 1
        size = OVERVIEW_SIZE if overview else SPLIT_SIZE if split_grid else (7.2, 3.25)
        nrows, ncols = (1, len(metrics)) if overview else (len(metrics), len(panels))
        fig, axes = plt.subplots(nrows, ncols, squeeze=False, sharex=True, sharey=False if overview else "row",
                                 figsize=size, dpi=FIGURE_DPI, facecolor="white")
        for row, (metric, ylabel) in enumerate(metrics):
            means, sds = paired_statistics(study, metric, methods, noise_levels)
            metric_axes = axes[:, row] if overview else axes[row]
            draw_metric_row(metric_axes, panels, methods, noise_levels, means, sds, ylabel,
                            overview=overview, first_row=(row == 0))

        if overview:
            handles, labels = axes[0, 0].get_legend_handles_labels()
            if handles:
                fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.07, 0.995),
                           ncol=min(3, len(handles)), numpoints=1, frameon=False, handlelength=2.5,
                           columnspacing=1.55, handletextpad=0.6, labelspacing=0.4)
            fig.subplots_adjust(left=0.07, right=0.98, bottom=0.17, top=0.87, wspace=0.28)
        elif split_grid:
            fig.subplots_adjust(left=0.092, right=0.985, bottom=0.12, top=0.94, wspace=0.12, hspace=0.4)
        else:
            fig.subplots_adjust(left=0.092, right=0.985, bottom=0.215, top=0.905, wspace=0.12)
        if output_directory is not None:
            output_directory = Path(output_directory)
            output_directory.mkdir(parents=True, exist_ok=True)
            for extension in ("pdf", "png"):
                fig.savefig(output_directory / f"{basename}.{extension}", dpi=FIGURE_DPI)
        if show:
            plt.show()
        plt.close(fig)


def plot_metric(study, metric, ylabel, overview=False, *, output_directory=None, show=True):
    prefix = "w2" if metric == "W2_error" else "rmse"
    basename = f"{prefix}_full_ablation" if overview else f"{prefix}_comparison"
    plot_figure(study, [(metric, ylabel)], overview=overview, basename=basename,
                output_directory=output_directory, show=show)


def plot_study(study, output_directory=None, show=True):
    print(f"[plot] Slope used: {study['config']['common'].get('slope', 'not recorded')}")
    metrics = [("L2_error", "RMSE")]
    plot_figure(study, metrics, overview=True, basename="objective_comparison",
                output_directory=output_directory, show=show)


def main():
    path = Path(__file__).resolve().parent / INPUT_PICKLE
    with path.open("rb") as handle:
        study = pickle.load(handle)
    plot_study(study, output_directory=path.parent / "plots")


if __name__ == "__main__":
    main()
