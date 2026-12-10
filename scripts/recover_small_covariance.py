#!/usr/bin/env python3
"""Recover verified 128-by-128 C4 covariance files from retained FITS inputs."""

import argparse
import hashlib
import io
import os
import re
import tempfile
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
from astropy.io import fits
from scipy.optimize import OptimizeWarning, curve_fit


CURVE_FIT = 'fits_curvefit_sigma_false'
POLY_FIT = 'fits_with_pix_std'
FAMILIES = (CURVE_FIT, POLY_FIT)
FIT_ROOT = Path('std3med_data/std3med_fits')
CROP = np.s_[2000:2128, 2000:2128]
BATCH_SIZE = 7
BATCH_COUNT = 31
COVARIANCE_SHAPE = (2, 2, 128 * 128)
MANIFEST_LINE = re.compile(r'([a-f0-9]{64})  (' + '|'.join(FAMILIES) + r')/cov_b([0-9]{3})\.npy')


class RecoveryError(Exception):
    """An invalid input group, manifest, or reconstructed file."""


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


def input_groups(bias_dc):
    root = bias_dc / FIT_ROOT
    means = sorted((root / 'dark_hot_mean').glob('*.fits'))
    stds = sorted((root / 'dark_hot_std').glob('*.fits'))
    if len(means) != BATCH_SIZE * BATCH_COUNT or [p.name for p in means] != [p.name for p in stds]:
        raise RecoveryError('Expected 217 matching mean and temporal standard deviation FITS files')
    return means, stds


def load_batch(inputs, batch):
    means, stds = inputs
    group = slice(batch * BATCH_SIZE, (batch + 1) * BATCH_SIZE)
    exposures = np.array([fits.getheader(path, -1)['EXPOSURE'] for path in means[group]])
    images = np.array([fits.getdata(path, memmap=True)[CROP] for path in means[group]])
    deviations = np.array([fits.getdata(path, memmap=True)[CROP] for path in stds[group]])
    if images.shape != (BATCH_SIZE, 128, 128) or deviations.shape != images.shape:
        raise RecoveryError(f'Incomplete 128-by-128 FITS crop for b{batch:03d}')
    nonzero = deviations[deviations != 0]
    deviations[deviations == 0] = np.mean(nonzero)
    return exposures, images.reshape(BATCH_SIZE, -1), deviations.reshape(BATCH_SIZE, -1) / np.sqrt(10)


def linear_model(exposure, slope, intercept):
    return slope * exposure + intercept


def scipy_covariance(exposures, values, deviations):
    covariance = []
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', OptimizeWarning)
        for pixel in range(values.shape[1]):
            try:
                _, pixel_covariance = curve_fit(
                    linear_model, exposures, values[:, pixel], sigma=deviations[:, pixel], absolute_sigma=False,
                )
            except RuntimeError:
                pixel_covariance = np.zeros((2, 2))
            covariance.append(pixel_covariance)
    return np.array(covariance).reshape(COVARIANCE_SHAPE)


def polyfit_covariance(exposures, values, deviations):
    covariance = []
    for pixel in range(values.shape[1]):
        _, pixel_covariance = np.polyfit(
            exposures, values[:, pixel], 1, w=1.0 / deviations[:, pixel], cov=True, full=False,
        )
        covariance.append(pixel_covariance)
    return np.array(covariance).reshape(COVARIANCE_SHAPE)


def serialize_covariance(array):
    with io.BytesIO() as data:
        np.save(data, array, allow_pickle=False)
        return data.getvalue()


def publish_verified(destination, data, expected_digest):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent) as staged:
        staged.write(data)
        staged.flush()
        os.fsync(staged.fileno())
        try:
            os.link(staged.name, destination)
        except FileExistsError:
            if hashlib.sha256(destination.read_bytes()).hexdigest() != expected_digest:
                raise RecoveryError(f'An existing output has different bytes at {destination.parent.name}/{destination.name}') from None


def restore(manifest, bias_dc, output, family, batch_number):
    groups = read_manifest(manifest)
    batches = [batch for batch in sorted(groups) if batch_number is None or batch == batch_number]
    selected = [(batch, name, digest) for batch in batches for name, digest in sorted(groups[batch].items())
                if family is None or family == name]
    if not selected:
        raise RecoveryError('No verified covariance files match the requested family and batch')
    inputs = input_groups(bias_dc)
    calculations = {CURVE_FIT: scipy_covariance, POLY_FIT: polyfit_covariance}
    active_batch = None
    for batch, name, expected_digest in selected:
        if batch != active_batch:
            batch_inputs = load_batch(inputs, batch)
            active_batch = batch
        relative = Path(name) / f'cov_b{batch:03d}.npy'
        serialized = serialize_covariance(calculations[name](*batch_inputs))
        digest = hashlib.sha256(serialized).hexdigest()
        if digest != expected_digest:
            raise RecoveryError(f'SHA-256 mismatch for {relative}. Computed {digest}, expected {expected_digest}')
        if output is not None:
            publish_verified(output / relative, serialized, digest)
        print(f'{digest}  {relative.as_posix()}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bias-dc', type=Path, required=True, help='retained BIAS_DC directory')
    parser.add_argument('--manifest', type=Path, required=True, help='SHA-256 manifest for reconstructable paths')
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--output', type=Path, help='output directory corresponding to std3med_fits')
    mode.add_argument('--verify-only', action='store_true', help='compute and check SHA-256 without writing files')
    parser.add_argument('--family', choices=FAMILIES, help='restrict recovery to one manifest family')
    parser.add_argument('--batch', type=int, choices=range(BATCH_COUNT), metavar='0-30', help='recover one verified batch')
    args = parser.parse_args()
    try:
        restore(args.manifest, args.bias_dc, args.output, args.family, args.batch)
    except RecoveryError as error:
        parser.exit(1, f'{error}\n')
    except (OSError, KeyError, ValueError, np.linalg.LinAlgError) as error:
        parser.exit(1, f'Recovery failed while reading, fitting or writing ({type(error).__name__})\n')


if __name__ == '__main__':
    main()
