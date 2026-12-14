"""Compare archived solver-study decisions to fresh full-block fits in coordinate order."""

import argparse
import io
import json
from pathlib import Path
import zipfile

import numpy as np

from codes.modular.compare_data import read_json
from scripts.benchmark_blocks import BLOCKS, METHODS


def decisions(prior, current):
    if (prior.ndim != 1 or prior.shape != current.shape or
            not np.isin(prior, (1, 3, 5)).all() or not np.isin(current, (1, 3, 5)).all()):
        raise ValueError("Incomplete solver labels")
    return {"pixels": len(current), "changed_family": int(np.count_nonzero(prior != current)),
            "changed_binary": int(np.count_nonzero((prior > 1) != (current > 1)))}


def export_labels(root, destination):
    """Transfer only the two needed fields per archive when sites are separate."""
    with zipfile.ZipFile(destination, "x", zipfile.ZIP_DEFLATED) as out:
        for camera in BLOCKS:
            for method in METHODS:
                for stage in ("initial", "refined"):
                    folder = Path(camera, method, stage)
                    with zipfile.ZipFile(root / folder / "fits.npz") as fit:
                        for field in ("final_class.npy", "sensor_coords.npy"):
                            out.writestr(str(folder / field), fit.read(field))


def compare(archive, evidence, labels):
    manifest = read_json(archive / "manifest.json")["artifacts"]
    verified = read_json(evidence / "comparison.json")["cameras"]
    report = {}
    with zipfile.ZipFile(labels) as new:
        for camera, (_, _, n) in BLOCKS.items():
            report[camera] = {}
            for method in METHODS:
                run = read_json(evidence / camera / method / "run.json")
                checks = verified[camera]["runs"][method]
                if checks["status"] != "verified":
                    raise ValueError("Unverified benchmark run")
                rows = report[camera][method] = {}
                for stage, old_stage in (("initial", "study"), ("refined", "refined")):
                    prefix = f"{camera}/{method}/{stage}"
                    old = f"{old_stage}/{camera}/{method}/full"
                    coords, current = (np.load(io.BytesIO(new.read(f"{prefix}/{name}.npy")), allow_pickle=False)
                                       for name in ("sensor_coords", "final_class"))
                    with np.load(archive / old / "fits.npz", allow_pickle=False) as previous:
                        if coords.shape != (n, 2) or not np.array_equal(previous["sensor_coords"], coords):
                            raise ValueError("Unmatched candidate coordinates")
                        item = rows[stage] = decisions(previous["final_class"], current)
                    counts = checks[stage]["class_counts"]["final"]
                    if any(int((current == k).sum()) != counts[str(k)] for k in (0, 1, 3, 5)):
                        raise ValueError("Transferred labels differ from the verified class inventory")
                    for name in (("fits.npz", "trials.npz") if stage == "refined" else ("fits.npz",)):
                        prior_sha = manifest[f"{old}/{name}"]["sha256"]
                        item[name + "_byte_match"] = run["artifacts"][f"{stage}/{name}"] == prior_sha
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="action", required=True)
    export = modes.add_parser("export")
    export.add_argument("root", type=Path)
    pairing = modes.add_parser("compare")
    pairing.add_argument("archive", type=Path)
    pairing.add_argument("evidence", type=Path)
    for command in (export, pairing):
        command.add_argument("labels", type=Path)
    args = parser.parse_args()
    if args.action == "export":
        export_labels(args.root, args.labels)
    else:
        result = compare(args.archive, args.evidence, args.labels)
        print(json.dumps(result, indent=2))
