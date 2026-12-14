"""Opt-in full entry-point test: python scripts/verify_rtn_integration.py."""

import ast
import json
from importlib.util import find_spec
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
from astropy.io import fits


ROOT = Path(__file__).resolve().parents[1]
SEED = 231
ROI = (1, 9, 1, 9)


def make_manifest(directory):
    rng = np.random.default_rng(42)
    modes = rng.choice([0, 24, -24, 42, -42], (180, 8, 8), p=(.60, .12, .12, .08, .08))
    modes[:, :2] = 0
    modes[:, 2:4][np.abs(modes[:, 2:4]) == 42] = 0
    samples = np.rint(30000 + modes + rng.normal(0, 4.25, modes.shape)).astype(np.uint16)
    samples[89:] += 7
    samples[:, 0, 0] = 30000  # Constant candidate from AD dither, with no fit histogram.
    paths = []
    for i, pixels in enumerate(samples):
        path = directory / f'{i:04d}.fits'
        frame = np.pad(pixels, 1)
        compressed = fits.CompImageHDU(frame, compression_type='RICE_1', tile_shape=(1, frame.shape[1]))
        fits.HDUList([fits.PrimaryHDU(), compressed]).writeto(path)
        paths.append(path.name)
    manifest = directory / 'frames.json'
    manifest.write_text(json.dumps([paths[:89], paths[89:]]))
    return manifest


def read_archive(path):
    with ZipFile(path) as archive:
        assert archive.testzip() is None
        meta = json.loads(archive.read('metadata.json'))
        with archive.open('ad.npy') as entry:
            ad = np.load(entry, allow_pickle=False)
        with archive.open('rms.npy') as entry:
            rms = np.load(entry, allow_pickle=False)
        fits_ = [json.loads(line) for line in archive.read('fits.jsonl').splitlines()]
        refits = [json.loads(line) for line in archive.read('refits.jsonl').splitlines()]
    return meta, ad, rms, fits_, refits


def compare_run(expected, actual):
    expected_meta, expected_ad, expected_rms, expected_fits, expected_refits = expected
    meta, ad, rms, fits_, refits = actual
    for key in ('initial_counts', 'final_counts'):
        assert expected_meta[key] == meta[key], key
    np.testing.assert_array_equal(ad, expected_ad)
    np.testing.assert_array_equal(rms, expected_rms)
    assert fits_ == expected_fits
    assert refits == expected_refits


def run_cli(camera, manifest, output, workers, environment, *, roi=ROI, storage=()):
    command = [sys.executable, '-m', 'rtn', camera, '--manifest', str(manifest),
               '--output', str(output), '--scratch', str(manifest.parent), '--seed', str(SEED),
               '--max-threads', str(workers), '--band-rows', '2', '--roi', *map(str, roi), *storage]
    subprocess.run(command, cwd=ROOT, env=environment, check=True, capture_output=True, timeout=120)
    return read_archive(output)


def set_configuration(source, values):
    lines = source.splitlines(keepends=True)
    assignments = {}
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in values:
                assignments[name] = node
    assert assignments.keys() == values.keys(), 'Update verifier for renamed notebook settings'
    for name, node in reversed(list(assignments.items())):
        lines[node.lineno-1:node.end_lineno] = [f'{name} = {values[name]!r}\n']
    return ''.join(lines)


def run_notebook(camera, manifest, output, environment):
    import nbformat
    from nbclient import NotebookClient
    from nbclient.exceptions import CellExecutionError

    working = manifest.parent / 'notebook'
    working.mkdir()
    (working / 'plots').mkdir()
    (working / 'check').mkdir()
    notebook = nbformat.read(ROOT / 'notebooks' / f'{camera.upper()}_RTN_analysis.ipynb', as_version=4)
    groups = [[str(manifest.parent / path) for path in group] for group in json.loads(manifest.read_text())]
    for cell in notebook.cells:
        if cell.cell_type != 'code':
            continue
        cell.outputs = []
        cell.execution_count = None
        cell.source = cell.source.replace('%matplotlib inline', '')
        if 'FRAME_GROUPS =' in cell.source:
            cell.source = set_configuration(cell.source, {'base': [], 'FRAME_GROUPS': groups, 'ROI': ROI})
    notebook.cells.append(nbformat.v4.new_code_cell(f'''
from pathlib import Path
from rtn.__main__ import write_run
write_run(Path({str(output)!r}), {{'initial_counts': initial_counts, 'final_counts': model_counts,
                                 'workers': workers}}, prepared_stack.origin, pixel_rms, ad_stat_map,
          all_results, fit_rounds)
'''))
    client = NotebookClient(notebook, timeout=100, kernel_name='python3', resources={'metadata': {'path': str(working)}})
    try:
        client.execute(env=environment)
    except CellExecutionError as error:
        cells = [i for i, cell in enumerate(notebook.cells)
                 if any(out.output_type == 'error' for out in cell.get('outputs', []))]
        raise AssertionError(f'{camera} notebook failed in cell {cells[-1:] or "unknown"}: {error.ename}') from None
    assert any(path.stat().st_size for path in (working / 'plots').glob('*.pdf')), 'Expected a saved diagnostic plot'
    return read_archive(output)


def main():
    missing = [module for module in ('ipykernel', 'matplotlib', 'nbclient', 'nbformat') if find_spec(module) is None]
    if missing:
        print(f'SKIP notebooks: optional dependencies unavailable ({", ".join(missing)}).')

    environment = dict(os.environ, MAX_THREADS='4', RTN_SEED=str(SEED), MPLBACKEND='Agg',
                       PYTHONDONTWRITEBYTECODE='1')
    environment['PYTHONPATH'] = os.pathsep.join(filter(None, (str(ROOT), environment.get('PYTHONPATH'))))
    options = subprocess.check_output([sys.executable, '-m', 'rtn', '--help'], cwd=ROOT, env=environment, text=True)
    with TemporaryDirectory(prefix='rtn-verify-') as name:
        root = Path(name)
        for camera in ('c4', 'c5'):
            directory = root / camera
            directory.mkdir()
            config = dict(environment, MPLCONFIGDIR=str(directory / 'matplotlib'), RTN_SCRATCH=str(directory))
            manifest = make_manifest(directory)
            serial = run_cli(camera, manifest, directory / 'serial.zip', 1, config)
            parallel = run_cli(camera, manifest, directory / 'parallel.zip', 4, config)
            compare_run(serial, parallel)
            assert serial[0]['workers'] == 1
            assert serial[0]['group_counts'] == [89, 91]
            assert serial[0]['final_counts'].get('failed') == 1
            assert len(serial[3]) == sum(serial[0]['final_counts'].values()) > 32
            assert all(1 <= row < 9 and 1 <= col < 9 for row, col in (fit['pixel'] for fit in serial[3]))
            if '--storage' in options:
                banded = run_cli(camera, manifest, directory / 'banded.zip', 4, config, storage=('--storage', 'banded'))
                compare_run(serial, banded)
            quiet_y, quiet_x = np.unravel_index(serial[1].argmin(), serial[1].shape)
            quiet = run_cli(camera, manifest, directory / 'quiet.zip', 4, config,
                            roi=tuple(map(int, (quiet_y + 1, quiet_y + 2, quiet_x + 1, quiet_x + 2))))
            assert quiet[0]['final_counts'] == {} and quiet[3] == []
            actual_workers = parallel[0]['workers']
            if not missing:
                notebook = run_notebook(camera, manifest, directory / 'notebook.zip', config)
                compare_run(parallel, notebook)
                assert notebook[0]['workers'] == actual_workers
            tested = 'full notebook and CLI archives' if not missing else 'CLI archives'
            print(f'{camera.upper()}: matching {tested}, {actual_workers} fit worker(s)', flush=True)


if __name__ == '__main__':
    main()
