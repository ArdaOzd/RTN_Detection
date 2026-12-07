"""Run the same CPU pipeline from a FEL batch job without notebook plots."""

import argparse
import hashlib
import json
import math
import os
import tempfile
from collections import Counter
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

from .runtime import configure_native_environment

configure_native_environment()

import astropy
import numpy as np
import scipy

from .data import discover_groups, prepare_stack
from .fit import fit_candidates
from .screen import candidate_coordinates, screen_traces


def _json_value(value):
    if isinstance(value, np.ndarray):
        return _json_value(value.tolist())
    if isinstance(value, (np.floating, float)):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, dict):
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    return value


def _fit_record(result, origin):
    y, x = result['idx']
    return {
        'pixel': [y + origin[0], x + origin[1]],
        'best_model': result['best_model'],
        'start': result['shift'],
        'sse': result['sse'],
        'errors': result.get('errors'),
        'alternatives': {
            name: dict(zip(('parameters', 'covariance', 'sse', 'aic', 'bic'), result[name][:5]))
            for name in result['sse'] if name in result
        },
    }


def write_run(destination, metadata, stack, stats, results, rounds):
    """Publish a complete numeric archive atomically, retaining full covariance."""
    with tempfile.NamedTemporaryFile(dir=destination.parent) as temp:
        with ZipFile(temp, 'w') as archive:
            archive.writestr('metadata.json', json.dumps(_json_value(metadata), allow_nan=False))
            for name, array in [('ad.npy', stats), ('rms.npy', stack.rms)]:
                with archive.open(name, 'w', force_zip64=True) as entry:
                    np.save(entry, array, allow_pickle=False)
            with archive.open('fits.jsonl', 'w', force_zip64=True) as entry:
                for result in results:
                    record = _fit_record(result, stack.origin)
                    entry.write((json.dumps(_json_value(record), allow_nan=False) + '\n').encode())
            with archive.open('refits.jsonl', 'w', force_zip64=True) as entry:
                for thresholds, changed in rounds:
                    pixels = [(y + stack.origin[0], x + stack.origin[1]) for y, x in changed]
                    record = {'thresholds': thresholds, 'changed_pixels': pixels}
                    entry.write((json.dumps(_json_value(record), allow_nan=False) + '\n').encode())
        temp.flush()
        os.fsync(temp.fileno())
        os.link(temp.name, destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('camera', choices=('c4', 'c5'))
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--manifest', type=Path, help='JSON array of ordered path groups')
    inputs.add_argument('--group', type=Path, action='append', help='Repeat for each acquisition directory')
    parser.add_argument('--roi', type=int, nargs=4, metavar=('Y0', 'Y1', 'X0', 'X1'))
    parser.add_argument('--plane', choices=('high', 'low'))
    parser.add_argument('--scratch', type=Path, default=os.environ.get('RTN_SCRATCH'))
    parser.add_argument('--band-rows', type=int)
    parser.add_argument('--seed', type=int, default=os.environ.get('RTN_SEED'))
    parser.add_argument('--max-threads', type=int, help='Worker ceiling. Defaults to MAX_THREADS or 4.')
    parser.add_argument('--output', type=Path, required=True, help='New numeric result archive path')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output already exists. Choose a new run path.')
    if args.manifest:
        manifest = json.loads(args.manifest.read_text())
        groups = [[args.manifest.parent / path for path in group] for group in manifest]
    else:
        groups = discover_groups(args.group)
    seed = np.random.SeedSequence().entropy if args.seed is None else args.seed
    started = perf_counter()
    with prepare_stack(groups, args.camera, args.roi, plane=args.plane,
                       scratch=args.scratch, band_rows=args.band_rows) as stack:
        read_time = perf_counter() - started
        started = perf_counter()
        stats, critical = screen_traces(stack.traces, seed=seed)
        coords = candidate_coordinates(stats, critical[-1], seed=seed ^ 1)
        screen_time = perf_counter() - started
        started = perf_counter()
        results, _, initial, rounds, diagnostics, workers = fit_candidates(
            stack, coords, args.camera, max_threads=args.max_threads,
        )
        fit_time = perf_counter() - started
        final = Counter(result['best_model'] for result in results)
        manifest_hash = hashlib.sha256(json.dumps([[str(path) for path in group] for group in groups]).encode())
        metadata = {
            'format_version': 1, 'camera': args.camera, 'origin': stack.origin, 'shape': stack.traces.shape,
            'gain_plane': args.plane, 'group_counts': [len(group) for group in groups],
            'ordered_manifest_sha256': manifest_hash.hexdigest(), 'dither_generator': 'PCG64', 'dither_seed': seed,
            'libraries': {'astropy': astropy.__version__, 'numpy': np.__version__, 'scipy': scipy.__version__},
            'ad_critical_values': critical, 'eligible_candidates': np.count_nonzero(stats > critical[-1]),
            'initial_counts': initial, 'final_counts': final, 'workers': workers,
            'diagnostics': {str(key): value for key, value in diagnostics.items()},
            'seconds': {'read_and_preprocess': read_time, 'screen': screen_time, 'fit_and_review': fit_time},
        }
        write_run(args.output, metadata, stack, stats, results, rounds)
    print(f'Analyzed {stats.size} pixels with {workers} fit worker(s). Final model counts: {dict(final)}')


if __name__ == '__main__':
    main()
