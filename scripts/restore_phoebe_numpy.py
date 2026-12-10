#!/usr/bin/env python3
"""Restore NumPy archives from retained copies listed in a SHA-256 manifest."""

import argparse
import csv
import hashlib
import os
import tempfile
from pathlib import Path


MANIFEST = Path(__file__).resolve().parents[1] / 'docs' / 'phoebe-numpy-reconstruction.tsv'


def relative_path(value):
    path = Path(value)
    if path == Path('.') or path.is_absolute() or '..' in path.parts:
        raise ValueError('Manifest paths must be relative to their specified root.')
    return path


def matches(path, size, digest):
    with path.open('rb') as stream:
        return os.fstat(stream.fileno()).st_size == size and hashlib.file_digest(stream, 'sha256').hexdigest() == digest


def restore(retained, destination, size, digest):
    if destination.exists() or destination.is_symlink():
        if destination.is_symlink() or not matches(destination, size, digest):
            raise ValueError('Existing output differs from the manifest.')
        return 'Verified existing output'

    destination.parent.mkdir(parents=True, exist_ok=True)
    with retained.open('rb') as source, tempfile.NamedTemporaryFile(dir=destination.parent) as output:
        copied_digest = hashlib.sha256()
        for block in iter(lambda: source.read(1024 * 1024), b''):
            output.write(block)
            copied_digest.update(block)
        if output.tell() != size or copied_digest.hexdigest() != digest:
            raise ValueError('Retained copy differs from the manifest.')
        output.flush()
        os.fsync(output.fileno())
        os.link(output.name, destination)
    return 'Restored'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, default=MANIFEST)
    args = parser.parse_args()

    with args.manifest.open(newline='', encoding='utf-8') as stream:
        for row in csv.DictReader(stream, delimiter='\t'):
            retained = relative_path(row['retained_path'])
            destination = relative_path(row['restore_path'])
            try:
                status = restore(args.source_root / retained, args.output_root / destination,
                                 int(row['bytes']), row['sha256'])
            except OSError as error:
                parser.exit(1, f'{destination}: {error.strerror}\n')
            except ValueError as error:
                parser.exit(1, f'{destination}: {error}\n')
            print(f'{status} {destination}')


if __name__ == '__main__':
    main()
