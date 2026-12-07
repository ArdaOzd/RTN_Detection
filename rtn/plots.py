"""Bounded empirical curve summaries for the notebook figures."""

import numpy as np

from .models import gaussian_1, gaussian2_pos, gaussian_3, gaussian_5


def curve_percentiles(model, grid, parameters, percentiles):
    """Evaluate exact empirical quantiles in small sections of the full grid."""
    callback = {'1g': gaussian_1, '2g': gaussian2_pos, '3g': gaussian_3, '5g': gaussian_5}[model]
    parameters = np.asarray(parameters)
    width = np.mean(np.diff(grid)) if len(grid) > 1 else 1.0
    columns = max(1, (8 * 1024**2) // (8 * len(parameters)))
    quantiles = np.empty((len(percentiles), len(grid)))
    for start in range(0, len(grid), columns):
        stop = min(start + columns, len(grid))
        curves = callback(grid[start:stop], *parameters.T[:, :, None], dx=width)
        quantiles[:, start:stop] = np.percentile(curves, percentiles, axis=0, overwrite_input=True)
    return quantiles


def summarize_models(results):
    """Group fitted parameter and cached error vectors for notebook plots."""
    parameters = {}
    errors = {}
    for result in results:
        model = result['best_model']
        if model == 'failed':
            continue
        values = result[model][0]
        key = '2g' if model in ('2g_pos', '2g_neg') else model
        if model == '2g_neg':
            values = values.copy()
            values[1] *= -1
        if key not in parameters:
            parameters[key] = {index: [] for index in range(len(values))}
            errors[key] = {index: [] for index in range(len(values))}
        for index, (parameter, error) in enumerate(zip(values, result['errors'])):
            parameters[key][index].append(parameter)
            errors[key][index].append(error)
    return parameters, errors


def plot_width_diagnostics(camera, rms, models, std_data, std_fit, color_map):
    """Show width agreement and the pixel RMS distribution for one analyzed ROI."""
    import matplotlib.pyplot as plt

    camera = camera.upper()
    model_names = np.asarray(models, dtype=str)
    std_data = np.asarray(std_data)
    std_fit = np.asarray(std_fit)
    figure, (width_ax, rms_ax) = plt.subplots(1, 2, figsize=(20, 8))
    density_groups, colors, labels = [], [], []
    alphas = {'1g': 1.0, '3g': 0.7, '5g': 0.3} if camera == 'C5' else {}
    for model, color in color_map.items():
        selection = (model_names == model) & np.isfinite(std_data) & np.isfinite(std_fit)
        if not np.any(selection):
            continue
        values = std_data[selection]
        width_ax.scatter(values, std_fit[selection], color=color, alpha=alphas.get(model, 0.7),
                         edgecolor=None, label=model.upper())
        if model in ('1g', '3g', '5g'):
            density_groups.append(values)
            colors.append(color)
            labels.append(f'Detected {model.upper()}')
    width_ax.set(xlabel='Pixel Data Std', ylabel='Fitted Model Std', title=f'{camera} Fitted Std vs Pixel Data Std')
    width_ax.grid(True, alpha=0.3)
    if width_ax.has_data():
        left, right = width_ax.get_xlim()
        bottom, top = width_ax.get_ylim()
        limits = (min(left, bottom), max(right, top))
        width_ax.plot(limits, limits, 'k--', alpha=0.75, zorder=0, label='Diagonal')
        width_ax.legend(fontsize=14)
    else:
        width_ax.text(0.5, 0.5, 'No successful fits', ha='center', va='center', transform=width_ax.transAxes)

    all_rms = rms[np.isfinite(rms)]
    rms_ax.set(xlabel='Pixel RMS', ylabel='Counts', title=f'Histogram of {camera} Pixel RMS with Detected Pixels (Stacked)')
    rms_ax.grid(True, alpha=0.3)
    if all_rms.size:
        bins = np.histogram_bin_edges(all_rms, bins=99)
        rms_ax.hist(all_rms, bins=bins, color='gray', alpha=1, label='All pixels')
        if density_groups:
            rms_ax.hist(density_groups, bins=bins, stacked=True, histtype='bar', color=colors, label=labels)
        rms_ax.set_yscale('log')
        if np.all(all_rms > 0) and bins[0] > 0:
            rms_ax.set_xscale('log')
        rms_ax.legend(fontsize=14)
    else:
        rms_ax.text(0.5, 0.5, 'No finite pixel traces', ha='center', va='center', transform=rms_ax.transAxes)
    return figure
