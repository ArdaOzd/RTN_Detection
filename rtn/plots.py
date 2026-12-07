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
