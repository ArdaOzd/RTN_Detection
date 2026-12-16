"""Freeze RTN artifacts and compare exact scientific outputs, including every NPY member.

The private JSON inventory uses relative filenames. Array SHA-256 covers the stored
payload, with dtype, shape and storage order recorded separately. Whole-file hashes
also cover headers, compression, logs and provenance. CLI output is never overwritten.
Use snapshot ROOT --output FILE or compare BEFORE AFTER --output FILE. Comparison
requires exact array bits and science inputs/settings, allowing new code, timing
and run identifiers. Use "identical" in the report to require identical files too.
For large trees run scripts.seal_study or wrap this diagnostic with processing_stats
run inside a CPU allocation, as described in docs/processing.md.
"""

import argparse
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import stat
import sys
from uuid import UUID
import zipfile

import numpy as np


CHUNK = 1024 * 1024
IDS = ("experiment_id", "job_id", "run_id", "replay_of")
INPUT = ("sensor", "shape", "origin", "raw_sha256", "ordered_frame_manifest_sha256",
         "raw_layout", "dtype", "frame_count", "frame_order")
INPUT_METADATA = ("prepared_metadata_sha256", "source_metadata_sha256")
ORDERED_INPUTS = {"frames.jsonl", "frames.txt", "ordered_frames.jsonl", "ordered_frames.txt"}
PREPARED = {"screen.npz", "hist.npz", "all_hist.npz"}
PROVENANCE = {
    *IDS, *INPUT_METADATA, "source_sha256", "resources", "baseline_resources", "cumulative_resources",
    "component_wall_seconds", "component_worker_seconds", "execution", "revision", "versions",
    "wall_seconds", "workers", "requested_workers",
    "raw", "ordered_frame_manifest", "source_metadata", "prepared", "baseline", "record_paths",
    "baseline_metadata_sha256", "baseline_fits_sha256", "refinement_fingerprint", "fits_sha256",
    "trials_sha256", "artifact_sha256",
}


def write_private_json(path, data, *, compact=False):
    """Create a new private report, preserving the byte format of sealed inventories."""
    formatting = {"separators": (",", ":")} if compact else {"indent": 2}
    with open(path, "x", opener=lambda name, flags: os.open(name, flags, 0o600)) as stream:
        json.dump(data, stream, sort_keys=True, allow_nan=False, **formatting)
        stream.write("\n")


def _fingerprint(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def _metadata(name, data):
    """Keep provenance separate from the input identity and the scientific contract."""
    meta = {key: str(UUID(data[key])) for key in IDS if key in data}
    if name == "policy.json":
        return {"settings_sha256": _fingerprint(data)}
    if name == "tile.json":
        keys = ("sensor", "shape_fyx", "dtype", "active_origin_yx", "order", "frames_sha256", "raw_npy_sha256")
        return dict(meta, input={k: data[k] for k in keys if k in data},
                    artifacts={"frames.jsonl": data["frames_sha256"], "raw.npy": data["raw_npy_sha256"]})
    if name == "measurement.json":
        return dict(meta, commit=data.get("commit"),
                    input={k: data[k] for k in (*INPUT, "kind", "layout", "pixel_sha256") if k in data},
                    input_metadata={k: data[k] for k in INPUT_METADATA if k in data},
                    artifacts={"prepared/" + k: v for k, v in data.get("artifact_sha256", {}).items()})
    if name == "run.json":
        settings = {k: v for k, v in data.get("recipe", {}).items() if k not in ("logger", "visualizer")}
        if "preparation" in settings:
            settings["preparation"] = {k: v for k, v in settings["preparation"].items() if k != "workers"}
        source = data.get("input", {})
        revision = data.get("revision") or {}
        meta.update(method=settings.get("method"), status=data.get("status"), artifacts=data.get("artifacts", {}),
                    revision={k: revision[k] for k in ("commit", "source_changes") if k in revision},
                    reuse_prepared=settings.get("reuse_prepared"),
                    refine_status=data.get("stages", {}).get("refine", {}).get("status"))
    else:
        source = data
        settings = {k: v for k, v in data.items() if k not in PROVENANCE and k not in INPUT}
        for field in ("run_config", "refinement_config"):
            if field in settings:
                settings[field] = {k: v for k, v in settings[field].items() if k not in PROVENANCE}
        artifacts = dict(data.get("artifact_sha256", {}))
        for key in ("fits", "trials"):
            if key + "_sha256" in data:
                artifacts[key + ".npz"] = data[key + "_sha256"]
        meta["artifacts"] = artifacts
    identity = {k: source[k] for k in INPUT if k in source}
    if name == "run.json":
        # A run's input.source_sha256 identifies the ingested ordered source.
        # The top-level source_sha256 in the same file identifies Python code.
        for key in ("source_sha256", "artifact_sha256"):
            if key in source:
                identity[key] = source[key]
    meta.update(input=identity, input_metadata={k: source[k] for k in INPUT_METADATA if k in source},
                settings_sha256=_fingerprint(settings))
    return meta


def _path(path):
    path = Path(path).absolute()
    # macOS returns /var/... from tempfile, but the canonical roots are /private/...
    if sys.platform == "darwin" and path.parts[1:2] in (("var",), ("tmp",)):
        path = Path("/private", *path.parts[1:])
    if any(part.is_symlink() for part in (*reversed(path.parents), path)):
        raise ValueError("Symbolic links are not supported")
    return path


def _files(path):
    mode = path.lstat().st_mode
    if stat.S_ISDIR(mode):
        for child in sorted(path.iterdir()):
            yield from _files(child)
    elif stat.S_ISREG(mode):
        yield path
    else:
        raise ValueError("Expected ordinary files and directories only")


def _open(path):
    return open(path, "rb", opener=lambda name, flags: os.open(name, flags | os.O_NOFOLLOW))


def _header(stream):
    fmt = np.lib.format
    version = fmt.read_magic(stream)
    if version == (1, 0):
        shape, fortran, dtype = fmt.read_array_header_1_0(stream)
    elif version in ((2, 0), (3, 0)):
        # The supported primitive dtypes have ASCII descriptors in both versions.
        shape, fortran, dtype = fmt.read_array_header_2_0(stream)
    else:
        raise ValueError("Unsupported NPY version")
    if (dtype.kind not in "biufcSU" or not 0 < dtype.itemsize <= CHUNK
            or any(d < 0 for d in shape)):
        raise ValueError("Unsupported NPY dtype or shape")
    return dict(shape=list(shape), order="F" if fortran else "C", dtype=dtype.str, elements=math.prod(shape))


def _blocks(stream, header):
    width = np.dtype(header["dtype"]).itemsize
    remaining = width * header["elements"]
    while remaining:
        size = min(remaining, CHUNK // width * width)
        block = stream.read(size)
        if len(block) != size:
            raise ValueError("Truncated array")
        yield block
        remaining -= size
    if stream.read(1):
        raise ValueError("Trailing bytes after array")


def _array(stream, whole=None):
    header = _header(stream)
    if whole is not None:
        offset = stream.tell()
        stream.seek(0)
        whole.update(stream.read(offset))
    payload = hashlib.sha256()
    for block in _blocks(stream, header):
        payload.update(block)
        if whole is not None:
            whole.update(block)
    return dict(header, sha256=payload.hexdigest())


def _record(path):
    whole = hashlib.sha256()
    record = {}
    with _open(path) as stream:
        initial = os.fstat(stream.fileno())
        if path.suffix.lower() == ".npy":
            record["arrays"] = {"": _array(stream, whole)}
        else:
            for block in iter(lambda: stream.read(CHUNK), b""):
                whole.update(block)
            stream.seek(0)
            if path.suffix.lower() == ".npz":
                arrays = record["arrays"] = {}
                with zipfile.ZipFile(stream) as archive:
                    for entry in archive.infolist():
                        name = entry.filename
                        if (not name.endswith(".npy") or len(name) <= 4 or "/" in name or "\\" in name
                                or name[:-4] in arrays or stat.S_ISLNK(entry.external_attr >> 16)):
                            raise ValueError("Unexpected or duplicate NPZ member")
                        with archive.open(entry) as member:
                            arrays[name[:-4]] = _array(member)
            elif path.name in ("run.json", "metadata.json", "policy.json", "measurement.json", "tile.json"):
                record["metadata"] = _metadata(path.name, json.load(stream))
        final = path.lstat()
        if (initial.st_dev, initial.st_ino, initial.st_size, initial.st_ctime_ns) != (
                final.st_dev, final.st_ino, final.st_size, final.st_ctime_ns):
            raise ValueError("Artifact changed during snapshot")
    return dict(record, sha256=whole.hexdigest(), size=initial.st_size)


def _issues(files):
    """Validate declared digests using only the captured inventory, never external references."""
    for path, record in files.items():
        if "metadata" not in record:
            continue
        meta = record["metadata"]
        artifacts = meta.get("artifacts", {})
        if Path(path).name == "run.json":
            required = {"policy.json", "initial/fits.npz", "initial/metadata.json"}
            if meta["refine_status"] == "complete":
                required.update(("refined/fits.npz", "refined/trials.npz", "refined/metadata.json"))
            if not meta["reuse_prepared"]:
                required.update(("prepared/metadata.json", "prepared/screen.npz",
                                 "prepared/hist.npz", "prepared/all_hist.npz"))
                for name, digest in meta["input"].get("artifact_sha256", {}).items():
                    if artifacts.get("prepared/" + name) != digest:
                        yield {"path": path, "issue": "inconsistent prepared digest"}
            if (meta["status"] != "complete" or meta["refine_status"] not in ("complete", "skipped")
                    or not meta["method"] or not meta["input"] or type(meta["reuse_prepared"]) is not bool
                    or not required.issubset(artifacts)):
                yield {"path": path, "issue": "incomplete run"}
        for name, digest in artifacts.items():
            target = str(Path(path).parent / name)
            if target not in files or files[target]["sha256"] != digest:
                yield {"path": path, "artifact": name, "issue": "missing or changed artifact"}


def snapshot(root):
    """Return a deterministic private inventory of one file or a complete tree."""
    root = _path(root)
    base = root if root.is_dir() else root.parent
    files = {path.relative_to(base).as_posix(): _record(path) for path in _files(root)}
    return dict(schema=1, files=files, file_count=len(files),
                array_count=sum(len(item.get("arrays", {})) for item in files.values()),
                issues=list(_issues(files)))


@contextmanager
def _payload(path, name, header):
    with _open(path) as stream:
        if name:
            with zipfile.ZipFile(stream) as archive, archive.open(name + ".npy") as member:
                yield _checked_blocks(member, header)
        else:
            yield _checked_blocks(stream, header)


def _checked_blocks(stream, header):
    fields = _header(stream)
    if any(header[k] != v for k, v in fields.items()):
        raise ValueError("Array header changed during comparison")
    sha = hashlib.sha256()
    for block in _blocks(stream, header):
        sha.update(block)
        yield block
    if sha.hexdigest() != header["sha256"]:
        raise ValueError("Array changed during comparison")


def _equal_float(a, b):
    return (a == b) | (np.isnan(a) & np.isnan(b))


def _drift(a, b):
    kind = a.dtype.kind
    if kind == "c":
        changed = ~(_equal_float(a.real, b.real) & _equal_float(a.imag, b.imag))
    elif kind == "f":
        changed = ~_equal_float(a, b)
    else:
        changed = a != b
    count = int(np.count_nonzero(changed))
    if not count or kind in "SU":
        return count, 0, None
    x, y = a[changed], b[changed]
    if kind in "biu":
        # Modular subtraction also handles min(int64) versus max(int64) exactly.
        delta = np.maximum(x, y).astype(np.uint64) - np.minimum(x, y).astype(np.uint64)
        return count, 0, int(delta.max())
    finite = np.isfinite(x) & np.isfinite(y)
    nonfinite = count - int(np.count_nonzero(finite))
    if nonfinite == count:
        return count, nonfinite, None
    dtype = np.result_type(x.dtype, np.float64)
    delta = float(np.abs(x[finite].astype(dtype) - y[finite]).max())
    return count, nonfinite, delta if math.isfinite(delta) else "overflow"


def _compare_array(roots, path, name, left, right):
    row = dict(path=path, name=name)
    if left is None or right is None:
        return dict(row, status="added" if left is None else "missing")
    fields = [k for k in ("dtype", "shape", "order") if left[k] != right[k]]
    if fields:
        return dict(row, status="header", fields=fields)
    row.update(status="equal", elements=left["elements"], mismatches=0, bitwise_mismatches=0,
               nonfinite_mismatches=0, max_abs_diff=None)
    if left["sha256"] == right["sha256"]:
        return row
    dtype = np.dtype(left["dtype"])
    raw = np.dtype(f"V{dtype.itemsize}")
    with (_payload(roots[0] / path, name, left) as first, _payload(roots[1] / path, name, right) as second,
          np.errstate(invalid="ignore", over="ignore")):
        for a, b in zip(first, second, strict=True):
            if a == b:
                continue
            row["bitwise_mismatches"] += int(np.count_nonzero(np.frombuffer(a, raw) != np.frombuffer(b, raw)))
            count, nonfinite, delta = _drift(np.frombuffer(a, dtype), np.frombuffer(b, dtype))
            row["mismatches"] += count
            row["nonfinite_mismatches"] += nonfinite
            previous = row["max_abs_diff"]
            if delta is not None and (previous is None or delta == "overflow"
                                      or (previous != "overflow" and delta > previous)):
                row["max_abs_diff"] = delta
    row["status"] = "changed" if row["mismatches"] else "bits"
    return row


def compare(before, after):
    """Rescan both trees. Numerical equality treats paired NaNs and signed zeros as equal.

    Scientific equality also checks the input files, settings and declared artifacts.
    Bitwise equality compares array headers and payloads independently of ZIP encoding.
    """
    before, after = _path(before), _path(after)
    roots = tuple(p if p.is_dir() else p.parent for p in (before, after))
    first, second = snapshot(before), snapshot(after)
    a, b = first["files"], second["files"]
    files = dict(missing=sorted(a.keys() - b.keys()), added=sorted(b.keys() - a.keys()),
                 changed=sorted(k for k in a.keys() & b.keys() if a[k]["sha256"] != b[k]["sha256"]))
    arrays = []
    changes = {key: [] for key in ("input", "input_metadata", "settings_sha256")}
    for path in sorted(a.keys() | b.keys()):
        left, right = a.get(path, {}), b.get(path, {})
        for key in changes:
            if left.get("metadata", {}).get(key) != right.get("metadata", {}).get(key):
                changes[key].append(path)
        x, y = left.get("arrays", {}), right.get("arrays", {})
        for name in sorted(x.keys() | y.keys()):
            arrays.append(_compare_array(roots, path, name, x.get(name), y.get(name)))
    covered = bool(arrays) and not any("arrays" in (a.get(k) or b[k]) for k in files["added"] + files["missing"])
    bitwise = covered and all(r["status"] == "equal" for r in arrays)
    numerical = covered and all(r["status"] in ("equal", "bits") for r in arrays)
    changes["input_files"] = sorted(
        name for group in files.values() for name in group
        if Path(name).name in ORDERED_INPUTS | PREPARED or Path(name).suffix.lower() == ".npy"
    )
    inputs = not changes["input"] and not changes["input_files"]
    settings = not changes["settings_sha256"]
    scientific = numerical and inputs and settings and not (first["issues"] or second["issues"])
    return dict(schema=1, before=first, after=second, files=files, arrays=arrays, metadata_changes=changes,
                identical=not any(files.values()), numerical_equal=numerical, bitwise_equal=bitwise,
                input_equal=inputs, input_metadata_equal=not changes["input_metadata"],
                settings_equal=settings, scientific_equal=scientific)


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        super().error("Invalid integrity arguments. See --help.")


def main(argv=None):
    parser = _Parser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for action in ("snapshot", "compare"):
        command = commands.add_parser(action)
        command.add_argument("roots", nargs=1 if action == "snapshot" else 2, type=Path)
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    target = _path(args.output).resolve()
    if (any((directory / ".git").exists() for directory in target.parents)
            or any(target.is_relative_to(_path(root).resolve()) for root in args.roots)):
        raise ValueError("Write the private result outside Git and the inspected roots")
    if args.action == "snapshot":
        report = snapshot(*args.roots)
        ok = bool(report["array_count"]) and not report["issues"]
    else:
        report = compare(*args.roots)
        ok = report["scientific_equal"] and report["bitwise_equal"]
    write_private_json(target, report)
    return 0 if ok else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as error:
        sys.exit(f"Integrity check failed ({type(error).__name__})")
