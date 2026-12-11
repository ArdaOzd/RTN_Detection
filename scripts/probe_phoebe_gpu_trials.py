"""Run small CUDA parity probes against the preserved Phoebe trial source."""

import argparse
import ast
import contextlib
import io
import json
import math
from pathlib import Path
import re
import sys

SEED = 314159
PORTS = {
    'gpu_codes': ('gpu_codes', 'fit_gaussian_gpu', 0.017),
    'gpu_codes_Scheduler': ('gpu_codes_Scheduler', 'fit_gaussian_gpu', 0.55),
    'gpu_codes_w0': ('gpu_codes_w0', 'fit_gaussian_gpu', 0.015),
    'w0_py': ('w0_py', 'fit_gaussian_gpu', 0.55),
    'scheduler_sweep': ('gpu_codes_Scheduler/used_for_optimization', 'fit_gaussian_gpu', 0.017),
    'w0_different_error': ('gpu_codes_w0', 'fit_gaussian_gpu_different_error', 0.015),
    'w0_pixel_loss': ('w0_py', 'fit_gaussian_gpu_pixel_loss', 0.55),
}
P0 = [0, 4.5, 0.8, 15, 0.1, 0.1, 25, 0.1, 0.1]
LOWER = [-4.5, 2.25, 0.3, 10, 0, 0, 17, 0, 0]
UPPER = [4.5, 25, 1, 22, 0.25, 0.25, 30, 0.25, 0.25]


def load_functions(codes, directory, module, runtime):
    """Load function definitions from the original files without running entry cells."""
    source = codes / directory / f'{module}.py'
    try:
        if source.is_file():
            bodies = [source.read_text()]
        else:
            source = source.with_suffix('.ipynb')
            notebook = json.loads(source.read_text())
            bodies = [''.join(cell['source']) for cell in notebook['cells'][:2]]

        scope = dict(runtime)
        for body in bodies:
            tree = ast.parse(body)
            definitions = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
            exec(compile(ast.Module(body=definitions, type_ignores=[]), source.name, 'exec'), scope)
    except (OSError, ValueError, KeyError, SyntaxError) as error:
        raise SystemExit(f'Could not load {directory}/{source.name} ({type(error).__name__})') from None
    return scope


def controls(np):
    rng = np.random.default_rng(SEED)
    samples = [
        rng.normal(0, 3.2, size=1200),
        rng.choice([-15, 0, 15], 1200, p=[0.13, 0.69, 0.18]) + rng.normal(0, 3.2, 1200),
        rng.choice([-25, -15, 0, 15, 25], 1200, p=[0.12, 0.05, 0.61, 0.06, 0.16])
        + rng.normal(0, 3.2, 1200),
        rng.normal(0, 3.2, size=1200),
    ]
    samples[3][0] += 26
    data = np.stack(samples, axis=1)
    return data - np.median(data, axis=0)


def number(value):
    value = float(value)
    return value if math.isfinite(value) else str(value)


def run_fit(torch, fit, data, *, has_w0, lr, steps, components):
    vectors = (P0, LOWER, UPPER)
    if not has_w0:
        vectors = tuple(vector[:2] + vector[3:] for vector in vectors)
    p0, lower, upper = [data.new_tensor(vector).repeat(data.shape[1], 1) for vector in vectors]
    captured = {}

    def trace(frame, event, _):
        if frame.f_code is fit.__code__:
            if event == 'return':
                for key in ('bins', 'counts', 'all_hist_counts', 'valid_mask'):
                    value = frame.f_locals.get(key)
                    if isinstance(value, torch.Tensor):
                        captured[key] = value.detach().cpu().numpy()
            return trace
        return None

    torch.manual_seed(SEED)
    sys.settrace(trace)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            result = fit(data, components, p0, lower, upper, randomize_p0=1,
                         n_steps=steps, lr=lr, early_stopping_patience=60,
                         early_stopping_delta=1e-8)
        return result, captured, None
    except (RuntimeError, ValueError, IndexError) as error:
        message = str(error)
        if re.fullmatch(r"shape '\[\d+, \d+\]' is invalid for input of size \d+", message):
            return [], captured, message
        if 'requires_grad_()' in message and 'functorch transform' in message:
            return [], captured, 'requires_grad_() inside a torch.func transform'
        return [], captured, type(error).__name__
    finally:
        sys.settrace(None)


def fit_scores(np, tensor, model, normalize, result, hist, refs):
    grid = (hist['bins'][:-1] + hist['bins'][1:]) / 2
    rows = []
    for index, (pixel, (ref, ref_label, centers, density)) in enumerate(zip(result, refs)):
        row = {'labels': [ref_label, pixel['best_model']], 'models': {}}
        for label in ('1g', '3g', '5g'):
            fit = pixel[label]
            params = tensor(fit['params']).unsqueeze(0)
            pred = model(tensor(centers), params).detach().cpu().numpy().ravel()
            params_for_forward = normalize(params) if normalize is not None else params
            native = model(tensor(grid), params_for_forward).detach().cpu().numpy().ravel()
            native_squared = (native - hist['all_hist_counts'][:, index]) ** 2
            scores = {
                'saved_score': number(fit['sse']),
                'returned_sse_on_cpu_grid': number(np.sum((pred - density) ** 2)),
                'cpu_sse': number(ref['sse'][label]),
                'returned_native_sse_all_bins': number(np.sum(native_squared)),
                'returned_native_sse_occupied': number(np.sum(native_squared[hist['valid_mask'][:, index]])),
            }
            if normalize is not None:
                scores['returned_total_weight'] = number(params[0, 2] + params[0, 4::3].sum() + params[0, 5::3].sum())
            row['models'][label] = scores
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--codes', type=Path, required=True, help='Path to the trusted Phoebe CODES directory')
    parser.add_argument('--steps', type=int, default=120, choices=range(1, 501), metavar='1–500')
    parser.add_argument('--port', choices=PORTS, action='append', help='Repeat to select more than one port')
    args = parser.parse_args()

    import numpy as np
    import scipy
    from scipy.stats import anderson
    import torch
    from torch import func, optim
    import torch.nn.functional as F

    from rtn.fit import _legacy_histogram, fit_gaussians_compare

    if not torch.cuda.is_available():
        parser.exit(1, 'A CUDA allocation is required for these probes.\n')
    torch.set_num_threads(1)
    runtime = dict(torch=torch, np=np, math=math, func=func, optim=optim, F=F,
                   tqdm=lambda items, *args, **kwargs: items)
    print(json.dumps({
        'python': sys.version.split()[0], 'torch': torch.__version__, 'cuda': torch.version.cuda,
        'numpy': np.__version__, 'scipy': scipy.__version__, 'gpu': torch.cuda.get_device_name(),
        'steps': args.steps, 'seed': SEED,
    }), flush=True)

    def cuda(values):
        return torch.as_tensor(values, dtype=torch.float32, device='cuda')

    data = controls(np)
    dither = np.random.default_rng(SEED).uniform(-0.5, 0.5, data.T.shape)
    ad_input = data.T + dither
    scope = load_functions(args.codes, 'gpu_codes', 'ad_dithered_gpu', runtime)
    gpu_ad = scope['anderson_darling_norm_gpu'](cuda(ad_input)).cpu().numpy()
    cpu_ad = [anderson(trace, dist='norm').statistic for trace in ad_input]
    print(json.dumps({'ad_cutoff': 1.088, 'cpu_ad': list(map(number, cpu_ad)),
                      'gpu_ad': list(map(number, gpu_ad))}), flush=True)

    refs = []
    for trace in data.T:
        ref, label = fit_gaussians_compare(trace, 'c5', plot=False)
        edges, counts = _legacy_histogram(trace)
        centers = (edges[:-1] + edges[1:]) / 2
        refs.append((ref, label, centers, counts / (counts.sum() * (edges[1] - edges[0]))))

    edge = cuda([[0, 0], [3, 1], [1, 1]])
    for port in args.port or list(PORTS)[:4]:
        directory, module, lr = PORTS[port]
        scope = load_functions(args.codes, directory, module, runtime)
        fit = scope['fit_gaussian_compare_gpu']
        edge_tests = []
        for traces in (edge, edge.flip(1)):
            _, hist, error = run_fit(torch, fit, traces, has_w0=directory != 'gpu_codes',
                                     lr=lr, steps=1, components=1)
            counts = hist.get('counts')
            normalized = hist.get('all_hist_counts')
            edge_tests.append({'counts': counts.tolist() if counts is not None else None,
                               'normalized': normalized.tolist() if normalized is not None else None,
                               'error': error})
        result, hist, error = run_fit(torch, fit, cuda(data), has_w0=directory != 'gpu_codes',
                                      lr=lr, steps=args.steps, components=5)
        scores = fit_scores(np, cuda, scope['gaussian_mixture_gpu'], scope.get('normalize_mixture_params'),
                            result, hist, refs) if result else []
        print(json.dumps({'port': port, 'lr': lr, 'histogram_edge_tests': edge_tests,
                          'fit_error': error, 'fit_scores': scores}), flush=True)


if __name__ == '__main__':
    main()
