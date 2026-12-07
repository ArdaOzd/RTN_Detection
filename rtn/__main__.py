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

import astropy
import numpy as np
import scipy

from .data import discover_groups, plan_groups, prepare_stack, read_manifest
from .fit import fit_candidates
from .screen import candidate_coordinates, screen_traces
from .stream import DEFAULT_SCRATCH, plan_storage, run_banded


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
        **({'failure_reason': result['failure_reason']} if 'failure_reason' in result else {}),
        'alternatives': {
            name: dict(zip(('parameters', 'covariance', 'sse', 'aic', 'bic'), result[name][:5]))
            for name in result['sse'] if name in result
        },
    }


def write_run(destination, metadata, origin, rms, stats, results, rounds):
    """Publish a complete numeric archive atomically, retaining full covariance."""
    with tempfile.NamedTemporaryFile(dir=destination.parent) as temp:
        with ZipFile(temp, 'w') as archive:
            archive.writestr('metadata.json', json.dumps(_json_value(metadata), allow_nan=False))
            for name, array in [('ad.npy', stats), ('rms.npy', rms)]:
                with archive.open(name, 'w', force_zip64=True) as entry:
                    np.save(entry, array, allow_pickle=False)
            with archive.open('fits.jsonl', 'w', force_zip64=True) as entry:
                for result in results:
                    record = _fit_record(result, origin)
                    entry.write((json.dumps(_json_value(record), allow_nan=False) + '\n').encode())
            with archive.open('refits.jsonl', 'w', force_zip64=True) as entry:
                for thresholds, changed in rounds:
                    pixels = [(y + origin[0], x + origin[1]) for y, x in changed]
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
    parser.add_argument('--storage', choices=('auto', 'retained', 'banded'), default='auto',
                        help='Keep one ROI trace map if it fits, or stream using one scratch band.')
    parser.add_argument('--scratch-mib', type=int, default=DEFAULT_SCRATCH // 1024**2,
                        help='Maximum trace scratch in MiB. Default 16384.')
    parser.add_argument('--band-rows', type=int, help='Maximum rows per band and per FITS section.')
    parser.add_argument('--band-mib', type=int, default=64,
                        help='Working memory target in MiB for preprocessing and AD blocks. Default 64.')
    parser.add_argument('--candidate-limit', type=int, default=1_000_000,
                        help='Global AD candidate cap. Pass 0 to fit all eligible pixels.')
    parser.add_argument('--seed', type=int, default=os.environ.get('RTN_SEED'))
    parser.add_argument('--max-threads', type=int, help='Whole-run CPU ceiling. Defaults to MAX_THREADS or 4.')
    parser.add_argument('--output', type=Path, required=True, help='New numeric result archive path')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output already exists. Choose a new run path.')
    if args.candidate_limit < 0:
        parser.error('--candidate-limit must be zero or larger')
    try:
        groups = read_manifest(args.manifest) if args.manifest else discover_groups(args.group)
        plan = plan_groups(groups, args.camera, args.roi, plane=args.plane,
                           band_rows=args.band_rows, working_bytes=args.band_mib * 1024**2)
        storage = plan_storage(plan, mode=args.storage, scratch=args.scratch,
                               max_scratch=args.scratch_mib * 1024**2, band_rows=args.band_rows)
    except (ValueError, OSError) as error:
        # Filesystem exceptions can embed dataset or scratch paths.
        parser.error(error.strerror if isinstance(error, OSError) and error.strerror else str(error))
    seed = np.random.SeedSequence().entropy if args.seed is None else args.seed
    cap = args.candidate_limit or None
    potential_second_pass = storage.mode == 'banded' and storage.first_pass_band_reads > 1 and (
        cap is not None and cap < plan.shape[0] * plan.shape[1]
    )
    message = (f'{storage.mode} storage for {plan.shape[0]} × {plan.shape[1]} pixels and '
               f'{plan.shape[2]} frames. About {storage.scratch_bytes / 1024**3:.3f} GiB trace scratch. '
               f'{storage.first_pass_band_reads} file open(s) per frame in the first pass.')
    if storage.mode == 'banded':
        message += f' Up to {storage.band_rows} rows per scratch band.'
    if potential_second_pass:
        message += ' A global candidate cap may require rereading selected bands.'
    print(message, flush=True)
    try:
        _run(args, groups, plan, storage, seed, cap)
    except FileExistsError:
        parser.error('Output already exists. Choose a new run path.')
    except OSError as error:
        parser.error(error.strerror or 'Could not access scratch or publish the output archive')


def _run(args, groups, plan, storage, seed, cap):
    if storage.mode == 'banded':
        run = run_banded(plan, storage, args.camera, scratch=args.scratch, seed=seed,
                         max_threads=args.max_threads, candidate_cap=cap)
        stats, rms, critical = run.statistics, run.rms, run.critical
        results, _, initial, rounds, diagnostics, workers = run.fits
        seconds, band_reads = run.seconds, run.band_reads
    else:
        started = perf_counter()
        with prepare_stack(groups, args.camera, args.roi, plane=args.plane, scratch=args.scratch,
                           band_rows=args.band_rows, working_bytes=plan.working_bytes) as stack:
            read_time = perf_counter() - started
            started = perf_counter()
            stats, critical = screen_traces(stack.traces, seed=seed,
                                            block_pixels=max(1, plan.working_bytes // (32 * plan.shape[2])))
            coords = candidate_coordinates(stats, critical[-1], cap=cap, seed=seed ^ 1)
            screen_time = perf_counter() - started
            started = perf_counter()
            results, _, initial, rounds, diagnostics, workers = fit_candidates(
                stack, coords, args.camera, max_threads=args.max_threads,
            )
            fit_time = perf_counter() - started
            rms = stack.rms
        seconds = {'read_and_preprocess': read_time, 'screen': screen_time,
                   'fit_and_review': fit_time}
        band_reads = storage.first_pass_band_reads

    final = Counter(result['best_model'] for result in results)
    manifest_hash = hashlib.sha256(json.dumps([[str(path) for path in group] for group in groups]).encode())
    metadata = {
        'format_version': 1, 'camera': args.camera, 'origin': plan.origin, 'shape': plan.shape,
        'gain_plane': args.plane, 'group_counts': [len(group) for group in groups],
        'ordered_manifest_sha256': manifest_hash.hexdigest(), 'dither_generator': 'PCG64', 'dither_seed': seed,
        'libraries': {'astropy': astropy.__version__, 'numpy': np.__version__, 'scipy': scipy.__version__},
        'ad_critical_values': critical, 'eligible_candidates': np.count_nonzero(stats > critical[-1]),
        'initial_counts': initial, 'final_counts': final, 'workers': workers,
        'diagnostics': {str(key): value for key, value in diagnostics.items()},
        'storage': storage.mode, 'trace_scratch_bytes': storage.scratch_bytes,
        'input_band_reads': band_reads, 'candidate_limit': cap, 'seconds': seconds,
    }
    write_run(args.output, metadata, plan.origin, rms, stats, results, rounds)
    print(f'Analyzed {stats.size} pixels with {workers} fit worker(s). Final model counts: {dict(final)}')


if __name__ == '__main__':
    main()
