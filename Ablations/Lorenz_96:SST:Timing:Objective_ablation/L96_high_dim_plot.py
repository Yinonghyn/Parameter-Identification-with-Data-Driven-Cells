"""Three Lorenz-96 plots using each method's minimum damping-RMSE trial."""
from pathlib import Path
import argparse
import json
import pickle
import numpy as np
import matplotlib.pyplot as plt
import torch
from torch import nn

INPUT_PICKLE = None
SHOW_PLOTS = True
SAVE_PLOTS = True
SHORT_DURATION = 20.0
SLICE_X_LIMITS = (2.5, 12.0)
SLICE_Y_LIMITS = (2.5, 12.0)
SLICE_POINTS = 200
SLICE_BATCH_SIZE = 1024
SLICE_CMAP = 'Blues'
SLICE_CMAP_ALPHA = 0.75
SLICE_COLOR_LIMITS = None
STREAM_DENSITY = 1.2
STREAM_LINEWIDTH = 1.0
STREAM_ARROWSIZE = 1.1
DPI = 300
FONT_SIZE = 10
HEATMAP_SIZE = (12, 3.5)
FUNCTION_SIZE = (12, 3.5)
ERROR_SIZE = (9, 3.5)
HEATMAP_CMAP = 'RdBu_r'
METHODS = {'column_ot': 'Matrix matching', 'pointwise': 'Pointwise matching'}


def load_study(path=None):
    root = Path(__file__).resolve().parent
    path = root / path if path is not None else root / 'L96_high_dim_results/lorenz96_damping_comparison.pkl'
    with path.open('rb') as handle:
        return path, pickle.load(handle)


def load_model(result):
    state = {k: torch.as_tensor(v) for k, v in result['model_state_dict'].items()}
    indices = sorted(int(k.split('.')[0]) for k in state if k.endswith('.weight'))
    layers = []
    for i in indices:
        weight = state[f'{i}.weight']
        layers.append(nn.Linear(weight.shape[1], weight.shape[0]))
        if i != indices[-1]:
            layers.append(nn.Tanh())
    model = nn.Sequential(*layers).to(dtype=state[f'{indices[0]}.weight'].dtype)
    model.load_state_dict(state)
    model.eval()
    return model


def damping_prediction(result, states):
    model = load_model(result)
    dtype = next(model.parameters()).dtype
    scale = float(result['normalization_scale'])
    with torch.no_grad():
        return np.concatenate([
            scale * model(torch.as_tensor(states[i:i+SLICE_BATCH_SIZE] / scale, dtype=dtype)).numpy()
            for i in range(0, len(states), SLICE_BATCH_SIZE)])


def select_trials(study):
    """Minimize full damping RMSE over all times and components for each method.

    Evaluate each saved model on its own saved clean ground-truth trajectory.
    The selected result supplies both its trajectory and its cross-section model.
    """
    selected = {}
    config = study['config']
    for method in METHODS:
        candidates = []
        records = [r for r in study['runs'] if r['status'] == 'completed'
                   and r['matching_loss'] == method
                   and r['results'].get('learning_mode', config.get('LEARNING_MODE')) == 'damping']
        for index, record in enumerate(records):
            result = record['results']
            truth = np.asarray(result['ground_truth_trajectory'])
            prediction = damping_prediction(result, truth)
            actual = -truth + np.asarray(result.get('forcing', config['FORCING']))
            rmse = float(np.sqrt(np.mean((prediction - actual)**2)))
            if np.isfinite(rmse):
                candidates.append((rmse, index, record))
        if not candidates:
            raise ValueError(f'No finite damping RMSE for {method}.')
        selected[method] = min(candidates, key=lambda item: (item[0], item[1]))
    return selected


def cross_section(study, selected):
    # A common background makes both methods' cross-section errors comparable.
    # Use the actual coordinate-wise mean, not a nearby sampled state.
    reference = selected['column_ot'][2]['results']
    fixed_state = np.asarray(reference['ground_truth_trajectory']).mean(axis=0)
    x1 = np.linspace(*SLICE_X_LIMITS, SLICE_POINTS)
    x2 = np.linspace(*SLICE_Y_LIMITS, SLICE_POINTS)
    xx, yy = np.meshgrid(x1, x2, indexing='xy')
    states = np.repeat(fixed_state[None, :], xx.size, axis=0)
    states[:, 0], states[:, 1] = xx.ravel(), yy.ravel()
    forcing = np.broadcast_to(np.asarray(reference.get('forcing', study['config']['FORCING'])), fixed_state.shape)
    truth = (-states + forcing).reshape(xx.shape + (len(fixed_state),))
    fields, errors = {}, {}
    for method in METHODS:
        result = selected[method][2]['results']
        if not np.array_equal(np.broadcast_to(result.get('forcing', study['config']['FORCING']), forcing.shape), forcing):
            raise ValueError('Selected trials must share the same ground-truth forcing.')
        prediction = damping_prediction(result, states).reshape(truth.shape)
        if not np.isfinite(prediction).all():
            raise ValueError(f'Nonfinite damping cross section for {method}.')
        fields[method] = prediction[..., :2]
        # One RMSE per grid point over the two displayed damping components.
        errors[method] = np.sqrt(np.mean((prediction[..., :2] - truth[..., :2])**2, axis=-1))
    return x1, x2, fixed_state, forcing, truth[..., :2], fields, errors


def main(path=INPUT_PICKLE, show=SHOW_PLOTS):
    torch.set_num_threads(1)
    path, study = load_study(path)
    selected = select_trials(study)
    folder = path.parent / 'plots_damping_comparison'
    if SAVE_PLOTS:
        folder.mkdir(parents=True, exist_ok=True)
    plt.style.use('default')
    plt.rcParams.update({'font.size': FONT_SIZE, 'figure.dpi': DPI, 'savefig.dpi': DPI})

    def save(fig, name):
        if SAVE_PLOTS:
            for suffix in ('png', 'pdf'):
                fig.savefig(folder / f'{name}.{suffix}', dpi=DPI, bbox_inches='tight')
        if show:
            plt.show()
        plt.close(fig)

    dt = float(study['config']['DT'])
    if dt <= 0 or SHORT_DURATION <= 0:
        raise ValueError('Time step and duration must be positive.')
    rows = []
    for method in METHODS:
        result = selected[method][2]['results']
        truth, predicted = (np.asarray(result[key]) for key in ('ground_truth_trajectory', 'model_trajectory'))
        if not np.isfinite(truth).all() or not np.isfinite(predicted).all() or not np.allclose(truth[0], predicted[0]):
            raise ValueError('Selected trajectories must be finite and share their initial state.')
        count = min(len(truth), len(predicted), int(round(SHORT_DURATION / dt)) + 1)
        rows.append((truth[:count], predicted[:count]))
    count = min(len(row[0]) for row in rows)
    if not np.allclose(rows[0][0][:count], rows[1][0][:count]):
        raise ValueError('A shared ground-truth panel requires matching reference trajectories.')
    trajectories = (rows[0][0][:count], rows[0][1][:count], rows[1][1][:count])
    bound = max(float(np.abs(values).max()) for values in trajectories)
    fig, axes = plt.subplots(1, 3, figsize=HEATMAP_SIZE, sharex=True, sharey=True, layout='constrained')
    for ax, values, title in zip(axes, trajectories, ['Ground truth'] + list(METHODS.values())):
        im = ax.imshow(values.T, origin='lower', aspect='auto',
            extent=(-dt/2, (count-.5)*dt, .5, values.shape[1]+.5),
            cmap=HEATMAP_CMAP, vmin=-bound, vmax=bound, interpolation='nearest')
        ax.set(title=title, xlabel='Time')
    axes[0].set_ylabel('State component')
    fig.colorbar(im, ax=axes, label='State magnitude', shrink=.8, pad=.01)
    save(fig, 'trajectory_heatmap')

    x1, x2, fixed_state, forcing, truth, fields, errors = cross_section(study, selected)
    values = [truth] + [fields[m] for m in METHODS]
    bound = max(float(np.linalg.norm(v, axis=-1).max()) for v in values)
    vmin, vmax = SLICE_COLOR_LIMITS if SLICE_COLOR_LIMITS is not None else (0, bound)
    fig, axes = plt.subplots(1, 3, figsize=FUNCTION_SIZE, sharex=True, sharey=True, layout='compressed')
    for ax, field, title in zip(axes, values, ['Ground truth'] + list(METHODS.values())):
        im = ax.pcolormesh(x1, x2, np.linalg.norm(field, axis=-1), cmap=SLICE_CMAP,
            vmin=vmin, vmax=vmax, alpha=SLICE_CMAP_ALPHA, shading='auto', rasterized=True)
        ax.streamplot(x1, x2, field[..., 0], field[..., 1], color='black',
            density=STREAM_DENSITY, linewidth=STREAM_LINEWIDTH, arrowsize=STREAM_ARROWSIZE)
        ax.axvline(forcing[0], color='r', linestyle='--', linewidth=2)
        ax.axhline(forcing[1], color='r', linestyle='--', linewidth=2)
        ax.set(title=title, xlabel='$x_1$', aspect='equal', xlim=SLICE_X_LIMITS, ylim=SLICE_Y_LIMITS)
    axes[0].set_ylabel('$x_2$')
    fig.colorbar(im, ax=axes.tolist(), shrink=.85, pad=.01, label='Damping magnitude')
    save(fig, 'damping_cross_section')

    vmax = max(float(error.max()) for error in errors.values())
    fig, axes = plt.subplots(1, 2, figsize=ERROR_SIZE, sharex=True, sharey=True, layout='compressed')
    for ax, (method, label) in zip(axes, METHODS.items()):
        im = ax.pcolormesh(x1, x2, errors[method], cmap=SLICE_CMAP, vmin=0, vmax=vmax,
                          shading='auto', rasterized=True)
        ax.set(title=label, xlabel='$x_1$', aspect='equal')
    axes[0].set_ylabel('$x_2$')
    fig.colorbar(im, ax=axes.tolist(), shrink=.85, pad=.01, label='Damping RMSE')
    save(fig, 'damping_cross_section_rmse')
    if SAVE_PLOTS:
        metadata = {m: {'trial_index': index, 'seed': record['seed'], 'damping_rmse': rmse}
                    for m, (rmse, index, record) in selected.items()}
        metadata['fixed_state'] = fixed_state.tolist()
        metadata['background_reference'] = 'Mean ground-truth trajectory of selected matrix-matching trial.'
        metadata['cross_section_rmse'] = 'Per grid point, RMSE over damping components H1 and H2 in physical units.'
        (folder / 'selection.json').write_text(json.dumps(metadata, indent=2))
    return selected


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', nargs='?', default=INPUT_PICKLE)
    parser.add_argument('--no-show', action='store_true')
    args = parser.parse_args()
    main(args.results, show=SHOW_PLOTS and not args.no_show)
