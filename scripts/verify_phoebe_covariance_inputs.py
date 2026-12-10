#!/usr/bin/env python3
"""Verify the retained FITS inputs used to reconstruct Phoebe covariance files."""

import argparse
import hashlib
import json
from pathlib import Path


MANIFEST = Path(__file__).resolve().parents[1] / 'docs' / 'phoebe-covariance-source-fits.jsonl'
ROLES = ('dark_hot_mean', 'dark_hot_std')
PAIR_COUNT = 217


def verify_inputs(bias_dc, manifest):
    *entries, summary_line = manifest.read_bytes().splitlines(keepends=True)
    summary = json.loads(summary_line)
    expected_bytes = sum(json.loads(entry)['bytes'] for entry in entries)
    if (len(entries) != PAIR_COUNT * len(ROLES) or summary['complete'] is not True or
            summary['fits_pairs'] != PAIR_COUNT or summary['files'] != len(entries) or
            summary['bytes'] != expected_bytes or
            summary['aggregate_sha256'] != hashlib.sha256(b''.join(entries)).hexdigest()):
        raise ValueError('The covariance FITS fingerprint manifest is incomplete or inconsistent.')

    fit_root = bias_dc / 'std3med_data' / 'std3med_fits'
    groups = [sorted((fit_root / role).glob('*.fits')) for role in ROLES]
    mean_files, std_files = groups
    if len(mean_files) != PAIR_COUNT or [path.name for path in mean_files] != [path.name for path in std_files]:
        raise ValueError('Expected 217 matching mean and temporal standard deviation FITS files.')

    expected = iter(entries)
    for role, files in zip(ROLES, groups, strict=True):
        for ordinal, path in enumerate(files):
            record = json.loads(next(expected))
            name_digest = hashlib.sha256(f'{role}/{path.name}'.encode('utf-8')).hexdigest()
            if name_digest != record['name_sha256'] or path.stat().st_size != record['bytes']:
                raise ValueError(f'Covariance FITS name or size mismatch for {role} entry {ordinal}.')
            with path.open('rb') as stream:
                content_digest = hashlib.file_digest(stream, 'sha256').hexdigest()
            if content_digest != record['content_sha256']:
                raise ValueError(f'Covariance FITS content mismatch for {role} entry {ordinal}.')
    print(f'Verified {len(entries)} covariance source FITS files in {PAIR_COUNT} pairs.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bias-dc', type=Path, required=True, help='retained BIAS_DC directory')
    parser.add_argument('--manifest', type=Path, default=MANIFEST)
    args = parser.parse_args()
    try:
        verify_inputs(args.bias_dc, args.manifest)
    except ValueError as error:
        parser.exit(1, f'{error}\n')
    except (OSError, KeyError, TypeError) as error:
        parser.exit(1, f'Unable to verify covariance FITS inputs ({type(error).__name__}).\n')


if __name__ == '__main__':
    main()
