"""Screen a mapped NPY stack or a restored paper tile with its original manifest."""

from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

from rtn.processing import public_ids
from rtn.tracking import link, require_submitted_revision, track

from .cluster import Config, allocation
from .compare_data import prepare, read_json, save_json
from .images import ImageReader


def ordered_paths(manifest, directory, count):
    """Check that the manifest lists each FITS frame once, in acquisition order."""
    paths = []
    with manifest.open() as stream:
        for index, line in enumerate(stream):
            item = json.loads(line)
            name = Path(item["name"])
            if item["index"] != index or name.name != item["name"] or name.suffix.lower() not in (".fit", ".fits"):
                raise ValueError("Invalid acquisition order or frame name")
            paths.append(directory / name)
    if len(paths) != count or len(set(paths)) != count:
        raise ValueError("Unexpected or duplicate frames")
    return paths


def _file_identity(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


def measure(source: Path, sensor: str, output: Path, *, workers=1, origin=None):
    """Map, scan and prepare one stack. Leave tracking to the calling process.

    read_s includes SHA-256 over every mapped payload byte in storage order
    (YXF for a first block, FYX for a paper tile). Cache state is uncontrolled.
    prepare_s includes the ordinary whole-file digest and input checks. Its
    verify_inputs_s substage must not be added to the total a second time.
    """
    source, output = Path(source), Path(output)
    if type(workers) is not int or workers < 1:
        raise ValueError("Choose a positive worker count")
    if source.is_dir():
        if not all((source / name).is_file() for name in ("raw.npy", "frames.jsonl", "tile.json")):
            raise ValueError("Supply the restored paper stack and both manifests")
    elif source.suffix.lower() != ".npy" or not source.is_file():
        raise ValueError("Supply an NPY stack or a restored paper directory")
    prepared = output / "prepared"
    prepared.mkdir(mode=0o700, parents=True, exist_ok=False)

    started = perf_counter()
    stack = ImageReader(origin=origin).read(source, sensor, output)
    identity = _file_identity(stack.raw)
    frames = stack.images
    count, height, width = frames.shape
    # Undo the reader's axis move as a view. Hashing the frame-first view of
    # a YXF stack via tobytes() would copy and reorder the entire acquisition.
    storage = frames.transpose(1, 2, 0) if stack.layout == "frames-last" else frames
    payload = memoryview(storage).cast("B")
    payload_bytes = payload.nbytes
    opened = perf_counter()
    pixel_sha256 = sha256(payload).hexdigest()
    scanned = perf_counter()
    del payload, storage, frames

    if stack.kind == "paper":
        # prepare checks the count and both digests. Also reject an empty
        # metadata object, repeated names and inconsistent frame indices.
        if not read_json(stack.tile):
            raise ValueError("Missing paper tile metadata")
        ordered_paths(stack.manifest, source, count)
    # The frozen serial implementation predates the workers keyword.
    options = {} if workers == 1 else {"workers": workers}
    prep_started = perf_counter()
    meta = prepare(stack.raw, sensor, prepared, frame_manifest=stack.manifest,
                   source_metadata=stack.tile, raw_layout=stack.layout, origin_yx=stack.origin,
                   record_paths=False, allow_nonpaper=stack.kind != "paper", **options)
    finished = perf_counter()
    if _file_identity(stack.raw) != identity:
        raise ValueError("Mapped input changed during measurement")
    return dict(
        sensor=sensor, kind=stack.kind, layout=stack.layout, shape=meta["shape"],
        origin=meta["origin"], dtype=meta["dtype"], frames=count, pixels=height * width,
        candidates=meta["candidate_count"], workers=meta.get("workers", 1),
        requested_workers=workers, payload_bytes=payload_bytes,
        open_s=opened - started, read_s=scanned - opened, input_s=scanned - started,
        prepare_s=finished - prep_started,
        verify_inputs_s=meta["resources"]["stages"]["verify_inputs"]["wall_seconds"],
        pixel_sha256=pixel_sha256, raw_sha256=meta["raw_sha256"],
        ordered_frame_manifest_sha256=meta["ordered_frame_manifest_sha256"],
        source_metadata_sha256=meta["source_metadata_sha256"], artifact_sha256=meta["artifact_sha256"],
        component_wall_seconds=meta["component_wall_seconds"], resources=meta["resources"],
    )


def screen(source: Path, sensor: str, output: Path, *, workers=None, origin=None):
    """Run one tracked screening in a fresh directory under RESULTS_ROOT."""
    config = Config.load()
    config.require_allocation(scheduled=True)
    grant = allocation()
    if workers is None:
        workers = grant
    if type(workers) is not int or not 1 <= workers <= grant:
        raise ValueError("Worker count outside the available CPU budget")
    output = config.result_path(output)
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    with track("screen", "Time mapping and a full payload hash before standard preparation.",
               config=config, output=output, camera=sensor, method="dithered-ad",
               workers=workers, threads_per_worker=1, gpus_used=0, images_read=0,
               blocks=1, workload="Mapped NPY read and screening") as row:
        require_submitted_revision(row)
        result = measure(source, sensor, output, workers=workers, origin=origin)
        row.update({key: result[key] for key in ("frames", "pixels", "candidates", "workers", "input_s", "prepare_s")})
        receipt = output / "measurement.json"
        save_json(receipt, {**public_ids(row), "commit": row["commit"], **result})
        link(config, row["run_id"], "measurement", receipt)
        link(config, row["run_id"], "prepared", output / "prepared")
