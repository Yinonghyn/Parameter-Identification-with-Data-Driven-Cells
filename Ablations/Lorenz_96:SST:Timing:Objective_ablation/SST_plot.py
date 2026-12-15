"""Two R2.11 figures: best-W2 forecasts and POD-reduced SST prediction errors.

Set INPUT_PICKLE or pass a pickle path. Each method independently uses the
trial with the lowest POD W2 over the forecast months after initialization.
Heatmaps and SST statistics compare
reconstructed predictions with the POD-reconstructed reference in SST space,
with heatmaps pooling one-month-ahead squared errors over all test targets
and completed trials. POD truncation
error against raw observations is excluded.
"""
import argparse
import pickle
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import netCDF4 as nc
import ot

INPUT_PICKLE = None
SHOW_PLOTS = True
PRINT_ERROR_STATS = True
STATS_DECIMALS = 4
METHODS = {'column_ot': 'Matrix Matching', 'pointwise': 'Pointwise Matching',
           'climatology': 'Seasonal Climatology'}


# Plot settings
OUTPUT_SUBDIR = 'plots'
OUTPUT_FORMATS = ('png', 'pdf')
DPI = 300
FONT_SIZE = 11
LABEL_SIZE = 12
TITLE_SIZE = 13
TICK_SIZE = 11
FORECAST_FIGSIZE = (11, 7)
POD_COMPONENTS = (0, 1, 2, 3)  # Zero-based indices.
POD_LABELS = ('First POD coefficient', 'Second POD coefficient', 'Third POD coefficient', 'Fourth POD coefficient')
FORECAST_MONTHS = 50
FORECAST_XLABEL = 'Month (t)'
GROUND_TRUTH_LABEL = 'Ground Truth'
GROUND_TRUTH_COLOR = 'black'
METHOD_COLORS = {'column_ot': 'tab:blue', 'pointwise': 'tab:red',
                 'climatology': 'tab:green'}
CLIMATOLOGY_LINESTYLE = '--'
SST_DATASET = 'sst.oisst.mon.mean.1982.nc'  # Map coordinates and calendar dates.
LINESTYLE = '-'
LINEWIDTH = 1.5
MARKER = '.'
MARKERSIZE = 3.5
Y_MARGIN_FRACTION = 0.08  # Padding around all displayed curves in each panel.
Y_LIMITS = (None, None, None, None)  # Set entries to (lower, upper) for fixed limits.
X_LIMITS = None
GRID = False
GRID_ALPHA = 0.25
LEGEND_COLUMNS = 4
LEGEND_FONT_SIZE = 11
LEGEND_LOCATION = 'upper center'
LEGEND_ANCHOR = (0.5, 0.94)  # Figure coordinates; shared legend above the panels.
LEGEND_FRAME = False
FORECAST_LAYOUT_PAD = 1.1
FORECAST_PANEL_PAD = 0.5
HEATMAP_FIGSIZE = (11, 3.5)
HEATMAP_CMAP = 'plasma'
HEATMAP_VMIN = 0
HEATMAP_VMAX =1  # None: shared maximum over all maps.
HEATMAP_ASPECT = 'equal'
HEATMAP_XLABEL = 'Longitude'
HEATMAP_YLABEL = 'Latitude'
COLORBAR_LABEL = 'One-step SST RMSE (°C)'
COLORBAR_SHRINK = 0.92
COLORBAR_PAD = 0.02
COLORBAR_FRACTION = 0.025
COLORBAR_ASPECT = 30
HEATMAP_XTICKS = (-180, -90, 0, 90, 180)
HEATMAP_YTICKS = (-60, 0, 60)


def rollout_w2(reference, predicted):
    """Empirical POD W2 on common forecast months, excluding test month zero."""
    reference = np.asarray(reference, dtype=np.float64)
    predicted = np.asarray(predicted, dtype=np.float64)
    if reference.ndim != 2 or reference.shape != predicted.shape or len(reference) < 2:
        raise ValueError('POD series must match and include at least one forecast after initialization.')
    if not np.isfinite(reference[1:]).all() or not np.isfinite(predicted[1:]).all():
        raise ValueError('Nonfinite forecast or reference POD coefficients.')
    n = len(reference) - 1
    masses = np.full(n, 1.0 / n)
    cost = ot.dist(reference[1:], predicted[1:], metric='sqeuclidean')
    value, log = ot.emd2(masses, masses, cost, log=True)
    if log.get('warning') is not None or not np.isfinite(value):
        raise RuntimeError(f'POD rollout W2 failed: {log.get("warning")}')
    return float(np.sqrt(max(value, 0.0)))


def load_results(path=None):
    root = Path(__file__).resolve().parent
    paths = [root / path] if path is not None else [root / 'SST_results' / 'sst_trials.pkl']
    for candidate in paths:
        with candidate.open('rb') as handle:
            study = pickle.load(handle)
        trials = [t for t in study['trials'] if t.get('complete')
                  and all(m in t['methods'] for m in METHODS if m != 'climatology')]
        if trials:
            # Old checkpoints included the observed initial state in the stored W2.
            for trial in trials:
                for result in trial['methods'].values():
                    if 'predicted_coeffs' in result:
                        result['w2'] = rollout_w2(study['reference']['test_coeffs'],
                                                  result['predicted_coeffs'])
            return candidate, study, trials
    raise ValueError('No completed trials found.')


def add_climatology(study, trials):
    """Add training-only monthly means in memory; do not modify the saved pickle."""
    dataset_path = Path(__file__).resolve().parent / SST_DATASET
    with nc.Dataset(dataset_path) as dataset:
        time = dataset.variables['time']
        months = np.array([d.month for d in nc.num2date(
            time[:], time.units, calendar=getattr(time, 'calendar', 'standard'))])
    coeffs = np.asarray(study['reference']['coeffs'])
    reference = np.asarray(study['reference']['test_coeffs'])
    train_count = study['config']['sample_size'] + 1
    test_indices = np.asarray(study['reference']['test_indices'], dtype=int)
    if len(months) != len(coeffs) or len(test_indices) != len(reference):
        raise ValueError('Dataset dates do not match the saved SST series.')
    training_months, test_months = months[:train_count], months[test_indices]
    for trial in trials:
        noisy = np.asarray(trial['noisy_training_coeffs'])
        if noisy.shape != (train_count, reference.shape[1]) or not np.isfinite(noisy).all():
            raise ValueError('Invalid saved noisy training coefficients.')
        if set(training_months) != set(range(1, 13)):
            raise ValueError('Climatology requires training data for every calendar month.')
        means = np.stack([noisy[training_months == month].mean(axis=0)
                          for month in range(1, 13)])
        predicted = means[test_months - 1]
        trial['methods']['climatology'] = {
            'monthly_means': means, 'predicted_coeffs': predicted,
            'one_step_coeffs': predicted.copy(),
            'one_step_rmse': float(np.sqrt(np.mean((predicted-reference)**2))),
            'w2': rollout_w2(reference, predicted)}


def load_sst_coordinates(study):
    """Read map coordinates matching the saved SST ocean mask."""
    mask = np.asarray(study['reference']['mask'], dtype=bool)
    dataset_path = Path(__file__).resolve().parent / SST_DATASET
    with nc.Dataset(dataset_path) as dataset:
        longitude = np.asarray(dataset.variables['lon'][:], dtype=float)
        latitude = np.asarray(dataset.variables['lat'][:], dtype=float)
    if mask.shape != (len(latitude), len(longitude)):
        raise ValueError('SST coordinates do not match the saved ocean mask.')
    return longitude, latitude


def one_step_error_map(study, trials, method):
    """Per-pixel RMSE against the POD-reconstructed reference in SST space."""
    reference = np.asarray(study['reference']['test_coeffs'])
    modes = np.asarray(study['reference']['modes'], dtype=np.float64)
    mask = np.asarray(study['reference']['mask'], dtype=bool)
    if not trials:
        raise ValueError('At least one completed trial is required.')
    total = np.zeros(modes.shape[0], dtype=np.float64)
    count = 0
    for trial in trials:
        predicted = np.asarray(trial['methods'][method]['one_step_coeffs'])
        if predicted.shape != reference.shape or not np.isfinite(predicted).all():
            raise ValueError(f"Invalid one-step predictions for seed {trial['seed']}, {method}")
        # The shared POD mean cancels; map coefficient errors into SST space.
        for start in range(0, len(reference), 64):
            differences = (predicted[start:start+64] - reference[start:start+64]) @ modes.T
            total += np.square(differences).sum(axis=0)
            count += len(differences)
    result = np.full(mask.shape, np.nan)
    result[~mask] = np.sqrt(total / count)
    return np.ma.masked_invalid(result)


def rollout_error_map(study, trials, method):
    """Per-pixel RMSE pooled over autonomous trials and forecast months, excluding t=0."""
    reference = np.asarray(study['reference']['test_coeffs'])
    modes = np.asarray(study['reference']['modes'], dtype=np.float64)
    mask = np.asarray(study['reference']['mask'], dtype=bool)
    if not trials or len(reference) < 2:
        raise ValueError('At least one completed trial and one forecast month are required.')
    total = np.zeros(modes.shape[0], dtype=np.float64)
    count = 0
    for trial in trials:
        predicted = np.asarray(trial['methods'][method]['predicted_coeffs'])
        if predicted.shape != reference.shape or not np.isfinite(predicted).all():
            raise ValueError(f"Invalid autonomous predictions for seed {trial['seed']}, {method}")
        # The shared POD mean cancels; omit the initial observed state for every method.
        differences = (predicted[1:] - reference[1:]) @ modes.T
        total += np.square(differences).sum(axis=0)
        count += len(differences)
    result = np.full(mask.shape, np.nan)
    result[~mask] = np.sqrt(total / count)
    return np.ma.masked_invalid(result)


def select_best_forecasts(study, trials):
    """Select the lowest testing POD W2; trial index breaks ties."""
    reference = np.asarray(study['reference']['test_coeffs'])
    selected = {}
    for method in METHODS:
        candidates = []
        for index, trial in enumerate(trials):
            predicted = np.asarray(trial['methods'][method]['predicted_coeffs'])
            if predicted.shape != reference.shape or not np.isfinite(predicted).all():
                continue
            w2 = float(trial['methods'][method]['w2'])
            if np.isfinite(w2):
                candidates.append((w2, index, trial))
        if not candidates:
            raise ValueError(f'No valid autonomous forecasts for {method}.')
        selected[method] = min(candidates, key=lambda candidate: (candidate[0], candidate[1]))
    return selected


def main(path=None, show=SHOW_PLOTS):
    plt.style.use('default')
    plt.rcParams.update({'axes.linewidth': 0.8, 'font.size': FONT_SIZE, 'axes.labelsize': LABEL_SIZE,
                         'axes.titlesize': TITLE_SIZE, 'xtick.labelsize': TICK_SIZE,
                         'ytick.labelsize': TICK_SIZE})
    path, study, trials = load_results(path)
    add_climatology(study, trials)
    best_forecasts = select_best_forecasts(study, trials)
    longitude, latitude = load_sst_coordinates(study)
    folder = path.parent / OUTPUT_SUBDIR
    folder.mkdir(exist_ok=True)

    def save(fig, name):
        for suffix in OUTPUT_FORMATS:
            fig.savefig(folder / f'{name}.{suffix}', dpi=DPI, bbox_inches='tight')
        if show:
            plt.show()
        plt.close(fig)

    reference = np.asarray(study['reference']['test_coeffs'])
    fig, axes = plt.subplots(2, 2, figsize=FORECAST_FIGSIZE,
                             dpi=DPI, sharex=True)
    axes = axes.ravel()
    for panel, (i, ax) in enumerate(zip(POD_COMPONENTS, axes)):
        style = dict(linestyle=LINESTYLE, linewidth=LINEWIDTH, marker=MARKER,
                     markersize=MARKERSIZE)
        ax.plot(reference[:FORECAST_MONTHS, i], label=GROUND_TRUTH_LABEL,
                color=GROUND_TRUTH_COLOR, **style)
        for method, label in METHODS.items():
            predicted = best_forecasts[method][2]['methods'][method]['predicted_coeffs']
            ax.plot(predicted[:FORECAST_MONTHS, i], label=label,
                    color=METHOD_COLORS[method],
                    **dict(style, linestyle=CLIMATOLOGY_LINESTYLE if method == 'climatology' else LINESTYLE))
        ax.set_title(POD_LABELS[panel], loc='center', pad=10)
        ax.set_ylabel('POD coefficient')
        limits = Y_LIMITS[panel]
        if limits is None:
            displayed = np.concatenate([reference[:FORECAST_MONTHS, i]] + [
                best_forecasts[method][2]['methods'][method]['predicted_coeffs'][:FORECAST_MONTHS, i]
                for method in METHODS])
            finite = displayed[np.isfinite(displayed)]
            low, high = finite.min(), finite.max()
            padding = Y_MARGIN_FRACTION * max(high-low, 1.0)
            limits = (low-padding, high+padding)
        ax.set_ylim(limits)
        ax.set_xlim(X_LIMITS if X_LIMITS is not None else (0, min(FORECAST_MONTHS, len(reference))-1))
        ax.xaxis.set_major_locator(plt.MaxNLocator(nbins=6, integer=True))
        ax.yaxis.set_major_locator(plt.MaxNLocator(nbins=5))
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.tick_params(direction='out', length=3)
        if panel >= 2:
            ax.set_xlabel(FORECAST_XLABEL)
        if GRID:
            ax.grid(alpha=GRID_ALPHA)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc=LEGEND_LOCATION, bbox_to_anchor=LEGEND_ANCHOR,
                   ncol=LEGEND_COLUMNS, fontsize=LEGEND_FONT_SIZE, frameon=LEGEND_FRAME)
    fig.tight_layout(pad=FORECAST_LAYOUT_PAD, h_pad=2.8, w_pad=3.2, rect=(0, 0, 1, .88))
    save(fig, 'trajectory_forecast')

    maps = [one_step_error_map(study, trials, method) for method in METHODS]
    if PRINT_ERROR_STATS:
        print(f'\nError statistics: {len(trials)} completed trials')
        print('Mean ± population std; median and min/max across trials.')
        print('POD-reduced SST RMSE compares reconstructed predictions with the POD-reconstructed reference; '
              'it excludes POD truncation error and pools squared errors equally over test times '
              'and ocean pixels, without area weighting.')
        print('Climatology: monthly means fitted only to each trial\'s noisy training POD coefficients.')
        print(f'POD W2 uses the same {len(reference)-1} forecast months for every method, '
              'excluding the first test month used for neural initialization.')
        for method, label in METHODS.items():
            print(f'\n{label}:')
            metrics = {
                'One-step POD RMSE': [t['methods'][method]['one_step_rmse'] for t in trials],
                'Autonomous POD distribution W2': [t['methods'][method]['w2'] for t in trials],
                'One-step POD-reduced SST RMSE': [float(np.sqrt(np.ma.mean(np.square(
                    one_step_error_map(study, [t], method)))))
                                     for t in trials],
                'Rollout POD-reduced SST RMSE (excluding initial state)': [float(np.sqrt(
                    np.ma.mean(np.square(rollout_error_map(study, [t], method)))))
                                     for t in trials]}
            for name, values in metrics.items():
                values = np.asarray(values, dtype=float)
                finite = values[np.isfinite(values)]
                if len(finite) != len(values):
                    print(f'  {name}: {len(values)-len(finite)} nonfinite values excluded')
                if not len(finite):
                    continue
                fmt = lambda x: f'{x:.{STATS_DECIMALS}f}'
                print(f'  {name}: {fmt(finite.mean())} ± {fmt(finite.std())}; '
                      f'median={fmt(np.median(finite))}; '
                      f'range=[{fmt(finite.min())}, {fmt(finite.max())}]; n={len(finite)}')
    vmax = HEATMAP_VMAX if HEATMAP_VMAX is not None else max(float(values.max()) for values in maps)
    fig, axes = plt.subplots(1, len(METHODS), figsize=HEATMAP_FIGSIZE, dpi=DPI,
                             sharex=True, sharey=True, layout='compressed')
    fig.get_layout_engine().set(h_pad=0.14, w_pad=0.12, hspace=0.12, wspace=0.10)
    axes = axes.ravel()
    # Reorder values and ocean masks together into the displayed longitude convention.
    longitude = (longitude + 180) % 360 - 180
    longitude_order = np.argsort(longitude)
    for panel, (ax, values, label) in enumerate(zip(axes, maps, METHODS.values())):
        im = ax.pcolormesh(longitude[longitude_order], latitude, values[:, longitude_order],
                           cmap=HEATMAP_CMAP, vmin=HEATMAP_VMIN, vmax=vmax,
                           shading='auto', rasterized=True)
        ax.set_aspect(HEATMAP_ASPECT)
        ax.set_title(label, loc='center', pad=10)
        ax.set_xticks(HEATMAP_XTICKS)
        ax.set_yticks(HEATMAP_YTICKS)
        ax.tick_params(direction='out', length=3)
        ax.set_xlabel(HEATMAP_XLABEL)
        if panel == 0:
            ax.set_ylabel(HEATMAP_YLABEL)
    extend = 'max' if any(float(values.max()) > vmax for values in maps) else 'neither'
    cbar = fig.colorbar(im, ax=axes.tolist(), shrink=COLORBAR_SHRINK, pad=COLORBAR_PAD,
                       fraction=COLORBAR_FRACTION, aspect=COLORBAR_ASPECT,
                       label=COLORBAR_LABEL, extend=extend)
    cbar.locator = plt.MaxNLocator(nbins=5)
    cbar.update_ticks()
    save(fig, 'one_step_error_heatmaps')
    print('Trajectory forecasts selected by lowest testing POD W2:')
    for method, (w2, index, trial) in best_forecasts.items():
        print(f'  {METHODS[method]}: trial index {index}, seed {trial["seed"]}, '
              f'W2={w2:.{STATS_DECIMALS}f}')
    print(f'Heatmaps: {len(reference)} one-month-ahead test targets × {len(trials)} completed trials; '
          'pooled squared errors, then square root.')
    print(f'Saved two figures (PNG/PDF) to {folder}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', nargs='?', default=INPUT_PICKLE)
    parser.add_argument('--no-show', action='store_true')
    args = parser.parse_args()
    main(args.results, show=SHOW_PLOTS and not args.no_show)
