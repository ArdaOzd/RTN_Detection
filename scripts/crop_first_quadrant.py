#!/usr/bin/env python3
"""Prepare, crop and verify quadrant 1 of the Phoebe C4 and C5 FITS datasets."""

import argparse
import json
import os
import sys
import tempfile
from contextlib import contextmanager
from itertools import chain, islice
from pathlib import Path
from time import perf_counter


PILOT_SIZE = 100
CROP_VERSION = 1
CAMERAS = {"c4": "c4_img_1q", "c5": "c5_img_1q"}


def emit(record):
    print(json.dumps(record, sort_keys=True), flush=True)


def walk_error(error):
    raise error


def pilot_group(camera, relative):
    if relative.suffix.lower() == ".fit":
        return "external-fit"
    if len(relative.parts) == 1:
        return "root-frame"
    for group in ("lohi_test", "lohi_dark_0.1", "light_lowexp_nooverscan"):
        if group in relative.parts:
            return f"{group}-coadd" if relative.parts[-2] == group else f"{group}-frames"
    if camera == "c4" and "2024_03_28" in relative.parts:
        return "regular-c4"
    if camera == "c5" and "dark_1" in relative.parts:
        return "regular-c5"
    return None


def pilot_indices(count, required):
    last = count - 1
    indices = set(required)
    for index in chain((step * last // (PILOT_SIZE - 1) for step in range(PILOT_SIZE)), range(count)):
        if len(indices) == PILOT_SIZE:
            return sorted(indices)
        indices.add(index)
    return sorted(indices)


def prepare(config, run_dir):
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = run_dir / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest["config"] != config:
            raise ValueError(f"Manifest already exists with different settings: {manifest_path}")
        return manifest

    sources = [Path(config[camera]) for camera in CAMERAS]
    output = Path(config["output"])
    for source in sources:
        if not source.is_dir():
            raise FileNotFoundError(f"Missing source directory: {source}")
        if output.is_relative_to(source) or source.is_relative_to(output):
            raise ValueError(f"Output and source must not overlap: {output} and {source}")

    counts = {}
    with tempfile.TemporaryDirectory(dir=run_dir) as workspace:
        staging = Path(workspace)
        for camera, source in zip(CAMERAS, sources):
            files = skipped_symlinks = 0
            batch_offsets = []
            pilot_groups = {}
            with (staging / f"{camera}.jsonl").open("wb") as listing:
                for directory, children, names in os.walk(source, onerror=walk_error):
                    parent = Path(directory)
                    real_children = sorted(name for name in children if not (parent / name).is_symlink())
                    skipped_symlinks += len(children) - len(real_children)
                    children[:] = real_children
                    for name in sorted(names):
                        path = parent / name
                        if path.is_symlink():
                            skipped_symlinks += 1
                        elif path.suffix.lower() in (".fits", ".fit") and path.is_file():
                            relative = path.relative_to(source)
                            if files % config["batch_size"] == 0:
                                batch_offsets.append(listing.tell())
                            group = pilot_group(camera, relative)
                            if group is not None:
                                pilot_groups.setdefault(group, {"index": files, "path": str(relative)})
                            listing.write((json.dumps(str(relative)) + "\n").encode("ascii"))
                            files += 1
            if files < PILOT_SIZE:
                raise ValueError(f"{camera} has {files} FITS files, fewer than the {PILOT_SIZE} needed")
            counts[camera] = {
                "files": files,
                "batches": len(batch_offsets),
                "batch_offsets": batch_offsets,
                "pilot_indices": pilot_indices(files, [entry["index"] for entry in pilot_groups.values()]),
                "pilot_groups": pilot_groups,
                "skipped_symlinks": skipped_symlinks,
            }
        manifest = {"config": config, "cameras": counts, "pilot_size": PILOT_SIZE}
        (staging / "manifest.json").write_text(json.dumps(manifest) + "\n")
        for camera in CAMERAS:
            (staging / f"{camera}.jsonl").replace(run_dir / f"{camera}.jsonl")
        (staging / "manifest.json").replace(manifest_path)
    return manifest


def selected_paths(args, manifest):
    camera = manifest["cameras"][args.camera]
    batch_size = manifest["config"]["batch_size"]
    with (args.run_dir / f"{args.camera}.jsonl").open("rb") as listing:
        if args.phase == "pilot":
            if args.batch is not None:
                raise ValueError("--batch applies only to the full phase")
            selections = set(camera["pilot_indices"])
            for index, line in enumerate(listing):
                if index in selections:
                    yield Path(json.loads(line))
        else:
            lines = listing
            if args.batch is not None:
                if not 0 <= args.batch < camera["batches"]:
                    raise ValueError(f"Batch out of range: {args.batch}")
                listing.seek(camera["batch_offsets"][args.batch])
                lines = islice(listing, batch_size)
            yield from (Path(json.loads(line)) for line in lines)


def dataset_destination(output, camera, relative):
    parents = (CAMERAS[camera], *(part + "_1q" for part in relative.parts[:-1]))
    return output.joinpath(*parents, relative.name)


def image_hdu(hdus, camera, fits):
    for index, hdu in enumerate(hdus):
        if isinstance(hdu, (fits.PrimaryHDU, fits.ImageHDU, fits.CompImageHDU)) and len(hdu.shape) == 2:
            return index, hdu
    raise ValueError(f"No two-dimensional image HDU in {camera} file")


def crop_windows(camera, shape):
    height, width = shape
    x_start, active_width = 0, width
    planes = (0,)
    if camera == "c4":
        if width == 4160:
            active_width = 4096
        if height == 8192 and width in (4096, 4160):
            height, planes = 4096, (0, 4096)
    else:
        if shape == (8750, 11752):
            x_start, active_width = 44, 11664
    if min(height, active_width) < 2:
        raise ValueError(f"Cannot split an image with shape {shape} into quadrants")
    columns = slice(x_start, x_start + active_width // 2)
    return tuple((slice(y, y + height // 2), columns) for y in planes)


def crop_cards(shape, windows, source_stat):
    rows, cols = windows[0]
    cards = {
        "QUADRANT": (1, "First quadrant in FITS pixel coordinates"),
        "QXSTART": (cols.start + 1, "First source FITS column (inclusive)"),
        "QXEND": (cols.stop, "Last source FITS column (inclusive)"),
        "QYSTART": (rows.start + 1, "First source FITS row (inclusive)"),
        "QYEND": (rows.stop, "Last source FITS row (inclusive)"),
        "NQPLANE": (len(windows), "Number of stacked quadrant images"),
        "ORIGNAX1": (shape[1], "Source image width including any overscan"),
        "ORIGNAX2": (shape[0], "Source image height including any overscan"),
        "QRTNVER": (CROP_VERSION, "RTN crop metadata version"),
        "SRCBYTES": (source_stat.st_size, "Source file size in bytes"),
        "SRCMTIME": (source_stat.st_mtime_ns, "Source file mtime in Unix nanoseconds"),
    }
    if len(windows) == 2:
        low_rows = windows[1][0]
        cards.update({
            "QYSTART": (rows.start + 1, "High gain first source FITS row"),
            "QYEND": (rows.stop, "High gain last source FITS row"),
            "LQYSTART": (low_rows.start + 1, "Low gain first source FITS row"),
            "LQYEND": (low_rows.stop, "Low gain last source FITS row"),
            "QHIOUTY1": (1, "High gain first output FITS row"),
            "QHIOUTY2": (rows.stop - rows.start, "High gain last output FITS row"),
            "QLOOUTY1": (rows.stop - rows.start + 1, "Low gain first output FITS row"),
            "QLOOUTY2": (sum(y.stop - y.start for y, _ in windows), "Low gain last output FITS row"),
        })
    return cards


@contextmanager
def read_fits(path, fits):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected a regular FITS file: {path}")
    with fits.open(path, memmap=True, do_not_scale_image_data=True) as hdus:
        yield hdus


def crop_data(hdu, window, fits):
    if isinstance(hdu, fits.CompImageHDU):
        return hdu.section[window]
    return hdu.data[window]


def make_crop(hdu, windows, cards, fits, np):
    header = hdu.header.copy()
    for key in ("CHECKSUM", "DATASUM"):
        header.remove(key, ignore_missing=True)
    window = windows[0]
    if len(windows) > 1 and any(key.startswith(("CRPIX", "CTYPE")) for key in header):
        raise ValueError("A single WCS cannot represent the two disjoint gain planes")
    for axis, offset in ((1, window[1].start), (2, window[0].start)):
        if offset:
            wcs_key = f"CRPIX{axis}"
            for key in list(header):
                if key == wcs_key or (key.startswith(wcs_key) and len(key) == len(wcs_key) + 1):
                    header[key] -= offset
    header.update(cards)
    if len(windows) == 1:
        pixels = crop_data(hdu, window, fits).copy()
    else:
        images = [crop_data(hdu, part, fits) for part in windows]
        pixels = np.concatenate(images, axis=0, dtype=images[0].dtype)
    if isinstance(hdu, fits.CompImageHDU):
        if hdu.compression_type != "RICE_1" or pixels.dtype.kind not in "iu":
            raise ValueError("Expected lossless integer RICE_1 compression")
        tiles = tuple(min(tile, size) for tile, size in zip(hdu.tile_shape, pixels.shape))
        cropped = fits.CompImageHDU(
            data=pixels, header=header, compression_type=hdu.compression_type, tile_shape=tiles
        )
    else:
        cropped = type(hdu)(data=pixels, header=header)
    for key in ("BSCALE", "BZERO", "BLANK"):
        if key in header:
            cropped.header[key] = (header[key], header.comments[key])
    return cropped


def equal_pixels(first, second, np):
    if first is None or second is None:
        return first is second
    return first.dtype == second.dtype and np.array_equal(first.view(np.uint8), second.view(np.uint8))


def verify_output(destination, index, input_hdu, windows, cards, source_hdus, fits, np, pixels=False, checksums=False):
    with read_fits(destination, fits) as output_hdus:
        if len(output_hdus) != len(source_hdus):
            raise ValueError("Output HDU count differs from source")
        output = output_hdus[index]
        columns = windows[0][1]
        expected_shape = (sum(rows.stop - rows.start for rows, _ in windows), columns.stop - columns.start)
        if type(output) is not type(input_hdu) or output.shape != expected_shape:
            raise ValueError(f"Output image HDU or shape differs from expected {expected_shape}")
        for key in ("BITPIX", "BZERO", "BSCALE", "BLANK"):
            if output.header.get(key) != input_hdu.header.get(key):
                raise ValueError(f"Output {key} differs from source")
        if isinstance(input_hdu, fits.CompImageHDU) and output.compression_type != input_hdu.compression_type:
            raise ValueError("Output compression differs from source")
        for key, (expected, _) in cards.items():
            if output.header.get(key) != expected:
                raise ValueError(f"Output {key} mismatch, expected {expected}")
        last = output_hdus.fileinfo(len(output_hdus) - 1)
        if destination.stat().st_size != last["datLoc"] + last["datSpan"]:
            raise ValueError("Output length differs from its FITS header")
        for i, (before, after) in enumerate(zip(source_hdus, output_hdus)):
            if i == index:
                continue
            keep = lambda header: [tuple(card) for card in header.cards if card.keyword not in ("CHECKSUM", "DATASUM")]
            if type(before) is not type(after) or keep(before.header) != keep(after.header):
                raise ValueError(f"Uncropped HDU {i} header differs from the source")
            if pixels and not equal_pixels(before.data, after.data, np):
                raise ValueError(f"Uncropped HDU {i} data differs from the source")
        if pixels:
            output_y = 0
            for window in windows:
                height = window[0].stop - window[0].start
                if not equal_pixels(crop_data(input_hdu, window, fits), output.data[output_y:output_y + height], np):
                    raise ValueError(f"Output pixels at row {output_y + 1} differ from their source quadrant")
                output_y += height
    if pixels or checksums:
        with fits.open(destination, disable_image_compression=True, do_not_scale_image_data=True) as stored:
            for hdu in stored:
                if hdu.verify_checksum() != 1 or hdu.verify_datasum() != 1:
                    raise ValueError("Output FITS checksum or data checksum failed")


def publish(hdus, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, path = tempfile.mkstemp(prefix=".rtn-crop-", suffix=".part", dir=destination.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            hdus.writeto(stream, checksum=True)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(path, destination)
    finally:
        os.unlink(path)


def handle_file(args, source, destination, fits, np):
    if destination.parent.resolve() != destination.parent:
        raise ValueError(f"Output directory is a symbolic link: {destination.parent}")
    source_stat = source.stat()
    with read_fits(source, fits) as hdus:
        index, hdu = image_hdu(hdus, args.camera, fits)
        windows = crop_windows(args.camera, hdu.shape)
        cards = crop_cards(hdu.shape, windows, source_stat)
        if destination.is_symlink() or destination.exists() or args.command == "verify":
            verify_output(destination, index, hdu, windows, cards, hdus, fits, np, args.pixels, args.checksums)
            return "verified" if args.command == "verify" else "skipped"
        hdus[index] = make_crop(hdu, windows, cards, fits, np)
        current = source.stat()
        if (current.st_dev, current.st_ino, current.st_size, current.st_mtime_ns) != (
            source_stat.st_dev, source_stat.st_ino, source_stat.st_size, source_stat.st_mtime_ns
        ):
            raise ValueError(f"Source changed during crop: {source}")
        try:
            publish(hdus, destination)
        except FileExistsError:
            verify_output(destination, index, hdu, windows, cards, hdus, fits, np)
            return "skipped"
        return "written"


def process(args, manifest):
    import numpy as np
    from astropy.io import fits

    source = args.source_root.resolve() if args.source_root else Path(manifest["config"][args.camera])
    output = args.output_root.resolve() if args.output_root else Path(manifest["config"]["output"])
    if not source.is_dir():
        raise FileNotFoundError(f"Missing source directory: {source}")
    if output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError(f"Output and source must not overlap: {output} and {source}")

    totals = dict(written=0, skipped=0, verified=0, failed=0, output_bytes=0)
    started = perf_counter()
    for count, relative in enumerate(selected_paths(args, manifest), 1):
        destination = dataset_destination(output, args.camera, relative)
        try:
            result = handle_file(args, source / relative, destination, fits, np)
            totals["output_bytes"] += destination.stat().st_size
            totals[result] += 1
        except Exception as error:
            totals["failed"] += 1
            print(f"{args.camera} {relative}: {error}", file=sys.stderr, flush=True)
        if count % 100 == 0:
            print(f"{args.camera} {args.phase}: {count} files checked", file=sys.stderr, flush=True)
    expected = manifest["cameras"][args.camera]["files"]
    if args.phase == "pilot":
        expected = PILOT_SIZE
    elif args.batch is not None:
        batch_size = manifest["config"]["batch_size"]
        expected = min(batch_size, expected - args.batch * batch_size)
    visited = sum(totals[status] for status in ("written", "skipped", "verified", "failed"))
    emit(dict(totals, camera=args.camera, phase=args.phase, batch=args.batch, visited=visited,
              expected=expected, command=args.command, elapsed_seconds=round(perf_counter() - started, 3)))
    if visited != expected:
        print(f"Manifest yielded {visited} paths, expected {expected}", file=sys.stderr, flush=True)
    return int(totals["failed"] > 0 or visited != expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    setup = commands.add_parser("prepare", help="Snapshot the source FITS paths and batch counts")
    setup.add_argument("--c4-root", required=True, type=Path)
    setup.add_argument("--c5-root", required=True, type=Path)
    setup.add_argument("--output-root", required=True, type=Path)
    setup.add_argument("--run-dir", required=True, type=Path)
    setup.add_argument("--batch-size", type=int, default=1000)
    for action in ("process", "verify", "paths"):
        command = commands.add_parser(action)
        command.add_argument("--run-dir", required=True, type=Path)
        command.add_argument("--camera", choices=CAMERAS, required=True)
        command.add_argument("--phase", choices=("pilot", "full"), required=True)
        command.add_argument("--batch", type=int, help="Zero-based full batch index (default: all)")
        if action == "paths":
            command.add_argument("--null", action="store_true", help="Print NUL-terminated source-relative paths")
            continue
        command.add_argument("--source-root", type=Path, help="Override the selected camera root for staged inputs")
        command.add_argument("--output-root", type=Path, help="Override the output root for staged results")
        command.set_defaults(pixels=False, checksums=False)
        if action == "verify":
            command.add_argument("--pixels", action="store_true", help="Validate all raw pixels and FITS checksums")
            command.add_argument("--checksums", action="store_true", help="Validate physical FITS checksums")
    args = parser.parse_args()
    if args.command == "prepare":
        if args.batch_size < 1:
            parser.error("--batch-size must be positive")
        config = {"c4": str(args.c4_root.resolve()), "c5": str(args.c5_root.resolve()),
                  "output": str(args.output_root.resolve()), "batch_size": args.batch_size}
        emit(prepare(config, args.run_dir))
        return 0
    manifest = json.loads((args.run_dir / "manifest.json").read_text())
    if args.command == "paths":
        separator = b"\0" if args.null else b"\n"
        for path in selected_paths(args, manifest):
            sys.stdout.buffer.write(os.fsencode(path) + separator)
        return 0
    return process(args, manifest)


if __name__ == "__main__":
    sys.exit(main())
