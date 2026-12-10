#!/usr/bin/env python3
"""Recover verified full-frame C4 mean/median-weighted covariance arrays."""

import argparse
import hashlib
import os
import re
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from astropy.io import fits


FIT_ROOT = Path('std3med_data/std3med_fits')
FAMILIES = ('fits_with_mean_std', 'fits_with_med_std')
BATCH_SIZE = 7
BATCH_COUNT = 31
FRAME_SIZE = 4096
FRAME_PIXELS = FRAME_SIZE**2
MANIFEST_LINE = re.compile(r'([a-f0-9]{64})  (' + '|'.join(FAMILIES) + r')/cov_b([0-9]{3})\.npy')


class RecoveryError(Exception):
    """An invalid input group, manifest, or reconstructed file."""


def digest_file(path):
    with path.open('rb') as data:
        return hashlib.file_digest(data, 'sha256').hexdigest()


def read_manifest(path):
    groups = defaultdict(dict)
    for number, line in enumerate(path.read_text().splitlines(), 1):
        match = MANIFEST_LINE.fullmatch(line)
        if match is None:
            raise RecoveryError(f'Invalid SHA-256 manifest line {number}')
        digest, family, batch_text = match.groups()
        batch = int(batch_text)
        if batch >= BATCH_COUNT or family in groups[batch]:
            raise RecoveryError(f'Invalid or repeated covariance path at manifest line {number}')
        groups[batch][family] = digest
    if not groups:
        raise RecoveryError('The covariance manifest is empty')
    return groups


def relative_path(family, batch):
    return Path(family) / f'cov_b{batch:03d}.npy'


def input_groups(bias_dc):
    root = bias_dc / FIT_ROOT
    means = sorted((root / 'dark_hot_mean').glob('*.fits'))
    stds = sorted((root / 'dark_hot_std').glob('*.fits'))
    if len(means) != BATCH_SIZE * BATCH_COUNT or [p.name for p in means] != [p.name for p in stds]:
        raise RecoveryError('Expected 217 matching mean and temporal standard deviation FITS files')
    return means, stds


def load_batch(inputs, batch):
    files, std_files = inputs
    group = slice(batch * BATCH_SIZE, (batch + 1) * BATCH_SIZE)
    exposure_times = np.array([fits.getheader(path, -1)['EXPOSURE'] for path in files[group]])
    images = [fits.getdata(path, memmap=True) for path in files[group]]
    if any(image.shape != (FRAME_SIZE, FRAME_SIZE) for image in images):
        raise RecoveryError(f'Unexpected mean FITS dimensions for b{batch:03d}')
    mean_std, median_std = [], []
    for path in std_files[group]:
        image = np.array(fits.getdata(path, memmap=True), dtype=np.float64)
        if image.shape != (FRAME_SIZE, FRAME_SIZE):
            raise RecoveryError(f'Unexpected temporal standard deviation FITS dimensions for b{batch:03d}')
        mean_std.append(np.mean(image))
        median_std.append(np.median(image, overwrite_input=True))
    weights = {FAMILIES[0]: np.reciprocal(mean_std), FAMILIES[1]: np.reciprocal(median_std)}
    return exposure_times, [image.reshape(-1) for image in images], weights


def write_covariances(batch_inputs, destinations, block_pixels):
    exposures, images, weights = batch_inputs
    output = {
        family: np.lib.format.open_memmap(path, mode='w+', dtype='<f8', shape=(2, 2, FRAME_PIXELS))
        for family, path in destinations.items()
    }
    for first in range(0, FRAME_PIXELS, block_pixels):
        pixels = slice(first, min(first + block_pixels, FRAME_PIXELS))
        values = np.array([image[pixels] for image in images])
        for family, destination in output.items():
            _, covariance = np.polyfit(exposures, values, 1, w=weights[family], cov=True, full=False)
            destination[:, :, pixels] = covariance
    for destination in output.values():
        destination.flush()


def publish_verified(staged, output, relative, expected_digest):
    destination = output / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(staged, destination)
    except FileExistsError:
        if digest_file(destination) != expected_digest:
            raise RecoveryError(f'An existing output has different bytes at {relative}') from None


def recover(inputs, expected, work_root, output, block_pixels):
    for batch, families in sorted(expected.items()):
        batch_inputs = load_batch(inputs, batch)
        with tempfile.TemporaryDirectory(dir=work_root, prefix='.covariance-') as name:
            workspace = Path(name)
            staged = {family: workspace / (family + '.npy') for family in families}
            write_covariances(batch_inputs, staged, block_pixels)
            for family, expected_digest in sorted(families.items()):
                file = staged[family]
                relative = relative_path(family, batch)
                digest = digest_file(file)
                if digest != expected_digest:
                    raise RecoveryError(f'SHA-256 mismatch for {relative}. Computed {digest}, expected {expected_digest}')
                if output is not None:
                    publish_verified(file, output, relative, expected_digest)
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
    parser.add_argument('--family', choices=FAMILIES, help='restrict recovery to one manifest family')
    parser.add_argument('--batch', type=int, choices=range(BATCH_COUNT), metavar='0-30', help='recover one verified batch')
    parser.add_argument('--block-pixels', type=int, default=262144, help='number of flattened pixels per fit')
    args = parser.parse_args()
    if not 1 <= args.block_pixels <= FRAME_PIXELS:
        parser.error('block-pixels must be a positive number within one frame')
    try:
        if args.manifest is not None:
            candidates = read_manifest(args.manifest)
        else:
            batches = range(BATCH_COUNT) if args.batch is None else (args.batch,)
            families = FAMILIES if args.family is None else (args.family,)
            candidates = {batch: {family: digest_file(args.reference / relative_path(family, batch))
                                  for family in families} for batch in batches}
        expected = {}
        for batch, groups in candidates.items():
            if args.batch is not None and batch != args.batch:
                continue
            families = {family: digest for family, digest in groups.items() if args.family is None or family == args.family}
            if families:
                expected[batch] = families
        if not expected:
            raise RecoveryError('No verified covariance files match the requested family and batch')
        work_root = args.output or args.verify_only
        work_root.mkdir(parents=True, exist_ok=True)
        recover(input_groups(args.bias_dc), expected, work_root, args.output, args.block_pixels)
    except RecoveryError as error:
        parser.exit(1, f'{error}\n')
    except (OSError, KeyError, ValueError, np.linalg.LinAlgError) as error:
        parser.exit(1, f'Recovery failed while reading, fitting or writing ({type(error).__name__})\n')


if __name__ == '__main__':
    main()
