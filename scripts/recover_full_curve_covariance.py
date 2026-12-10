#!/usr/bin/env python3
"""Recover verified full-frame C4 SciPy absolute-sigma covariance arrays."""

import argparse
import hashlib
import multiprocessing
import os
import re
import tempfile
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from astropy.io import fits
from scipy.optimize import OptimizeWarning, curve_fit


FIT_ROOT = Path('std3med_data/std3med_fits')
CURRENT_FAMILY = 'fits_curvefit_sigma_true'
LEGACY_FAMILY = 'fits_with_curvefit'
FAMILIES = (CURRENT_FAMILY, LEGACY_FAMILY)
BATCH_SIZE = 7
BATCH_COUNT = 31
FRAME_SIZE = 4096
FRAME_PIXELS = FRAME_SIZE**2
BLOCK_PIXELS = 16384
MANIFEST_LINE = re.compile(r'([a-f0-9]{64})  (' + '|'.join(FAMILIES) + r')/cov_b([0-9]{3})\.npy')


class RecoveryError(Exception):
    """An invalid input group, manifest, or reconstructed file."""


def digest_file(path):
    with path.open('rb') as data:
        return hashlib.file_digest(data, 'sha256').hexdigest()


def relative_path(family, batch):
    return Path(family) / f'cov_b{batch:03d}.npy'


def read_manifest(path, family):
    records = {}
    seen = set()
    for number, line in enumerate(path.read_text().splitlines(), 1):
        match = MANIFEST_LINE.fullmatch(line)
        if match is None:
            raise RecoveryError(f'Invalid SHA-256 manifest line {number}')
        digest, name, batch_text = match.groups()
        batch = int(batch_text)
        key = (name, batch)
        if batch >= BATCH_COUNT or key in seen:
            raise RecoveryError(f'Invalid or repeated covariance path at manifest line {number}')
        seen.add(key)
        if name == family:
            records[batch] = digest
    if not records:
        raise RecoveryError('The covariance manifest has no records for the selected family')
    return records


def input_groups(bias_dc):
    root = bias_dc / FIT_ROOT
    means = sorted((root / 'dark_hot_mean').glob('*.fits'))
    stds = sorted((root / 'dark_hot_std').glob('*.fits'))
    if len(means) != BATCH_SIZE * BATCH_COUNT or [p.name for p in means] != [p.name for p in stds]:
        raise RecoveryError('Expected 217 matching mean and temporal standard deviation FITS files')
    return means, stds


def read_frames(paths):
    frames = [fits.getdata(path, memmap=True) for path in paths]
    if any(frame.shape != (FRAME_SIZE, FRAME_SIZE) for frame in frames):
        raise RecoveryError('Unexpected full-frame FITS dimensions')
    return [frame.reshape(-1) for frame in frames]


def zero_weight_replacement(paths):
    stds = read_frames(paths)
    if not any((image == 0).any() for image in stds):
        return None
    deviations = np.array(stds)
    nonzero = deviations[deviations != 0]
    return np.mean(nonzero)


def linear_model(exposure, slope, intercept):
    return slope * exposure + intercept


def calculate_range(job):
    means, stds, exposures, replacement, stage, start, stop, family = job
    mean_frames = read_frames(means)
    std_frames = read_frames(stds)
    output = np.lib.format.open_memmap(stage, mode='r+').reshape(FRAME_PIXELS, 2, 2)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', OptimizeWarning)
        for block_start in range(start, stop, BLOCK_PIXELS):
            end = min(block_start+BLOCK_PIXELS, stop)
            pixels = slice(block_start, end)
            values = np.array([image[pixels] for image in mean_frames])
            deviations = np.array([image[pixels] for image in std_frames])
            if family == LEGACY_FAMILY:
                deviations += 1e-6
            elif replacement is not None:
                deviations[deviations == 0] = replacement
            deviations /= np.sqrt(10)
            matrices = np.empty((values.shape[1], 2, 2))
            for i in range(values.shape[1]):
                try:
                    _, covariance = curve_fit(
                        linear_model, exposures, values[:, i], sigma=deviations[:, i], absolute_sigma=True,
                    )
                except (RuntimeError, ValueError, np.linalg.LinAlgError, FloatingPointError):
                    covariance = np.zeros((2,2))
                matrices[i] = covariance
            output[pixels] = matrices
    output.flush()


def write_covariances(paths, family, batch, stage, workers, pool):
    group = slice(batch*BATCH_SIZE, (batch+1)*BATCH_SIZE)
    means, stds = (paths[0][group], paths[1][group])
    exposures = np.array([fits.getheader(path, -1)['EXPOSURE'] for path in means])
    replacement = zero_weight_replacement(stds) if family == CURRENT_FAMILY else None
    shape = (FRAME_PIXELS, 2, 2) if family == CURRENT_FAMILY else (2, 2, FRAME_PIXELS)
    output = np.lib.format.open_memmap(stage, mode='w+', dtype='<f8', shape=shape)
    output.flush()
    del output
    boundaries = [i*FRAME_PIXELS//workers for i in range(workers+1)]
    jobs = [(means, stds, exposures, replacement, stage, start, stop, family) for start, stop in zip(boundaries, boundaries[1:])]
    if pool is None:
        calculate_range(jobs[0])
    else:
        for _ in pool.map(calculate_range, jobs):
            pass


def publish_verified(staged, output, relative, expected_digest):
    destination = output / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(staged, destination)
    except FileExistsError:
        if digest_file(destination) != expected_digest:
            raise RecoveryError(f'An existing output has different bytes at {relative}') from None


def recover(paths, family, expected, work_root, output, workers, pool):
    for batch, expected_digest in sorted(expected.items()):
        relative = relative_path(family, batch)
        with tempfile.TemporaryDirectory(dir=work_root, prefix='.covariance-') as name:
            stage = Path(name) / 'covariance.npy'
            write_covariances(paths, family, batch, stage, workers, pool)
            digest = digest_file(stage)
            if digest != expected_digest:
                raise RecoveryError(f'SHA-256 mismatch for {relative}. Computed {digest}, expected {expected_digest}')
            if output is not None:
                publish_verified(stage, output, relative, expected_digest)
            print(f'{digest}  {relative.as_posix()}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bias-dc', type=Path, required=True, help='retained BIAS_DC directory')
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--manifest', type=Path, help='SHA-256 manifest for reconstructable paths')
    source.add_argument('--reference', type=Path, help='existing std3med_fits directory for full-byte verification')
    destination = parser.add_mutually_exclusive_group(required=True)
    destination.add_argument('--output', type=Path, help='output directory corresponding to std3med_fits')
    destination.add_argument('--verify-only', type=Path, metavar='SCRATCH', help='temporary directory for byte comparison')
    parser.add_argument('--family', choices=FAMILIES, default=CURRENT_FAMILY, help='select covariance recipe and layout')
    parser.add_argument('--batch', type=int, choices=range(BATCH_COUNT), metavar='0-30', help='recover one verified batch')
    parser.add_argument('--workers', type=int, default=1, help='parallel pixel ranges per frame')
    args = parser.parse_args()
    if not 1 <= args.workers <= FRAME_PIXELS:
        parser.error('workers must be positive')
    try:
        if args.manifest is not None:
            candidates = read_manifest(args.manifest, args.family)
            expected = {b: digest for b, digest in candidates.items() if args.batch is None or b == args.batch}
        else:
            batches = range(BATCH_COUNT) if args.batch is None else (args.batch,)
            expected = {batch: digest_file(args.reference / relative_path(args.family, batch)) for batch in batches}
        if not expected:
            raise RecoveryError('The requested batch has no verified covariance file in the manifest')
        work_root = args.output or args.verify_only
        paths = input_groups(args.bias_dc)
        work_root.mkdir(parents=True, exist_ok=True)
        if args.workers == 1:
            recover(paths, args.family, expected, work_root, args.output, args.workers, None)
        else:
            with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context('spawn')) as pool:
                recover(paths, args.family, expected, work_root, args.output, args.workers, pool)
    except RecoveryError as error:
        parser.exit(1, f'{error}\n')
    except (OSError, KeyError, ValueError, np.linalg.LinAlgError) as error:
        parser.exit(1, f'Recovery failed while reading, fitting or writing ({type(error).__name__})\n')


if __name__ == '__main__':
    main()
