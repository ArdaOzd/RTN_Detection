"""Path-free, atomic records of an RTN run and its numerical artifacts."""

from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from platform import python_version
import subprocess
from time import perf_counter

from rtn.processing import IDS
from rtn.tracking import track

from .compare_data import digest, read_json, save_json


def _environment():
    versions = {"python": python_version()}
    for package in ("numpy", "scipy", "astropy", "threadpoolctl", "torch", "matplotlib"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            pass
    return versions


def _sources():
    root = Path(__file__).resolve().parents[2]
    return {str(path.relative_to(root)): digest(path)
            for package in ("codes/modular", "rtn") for path in sorted((root / package).glob("*.py"))}


def _revision():
    """Keep the replay checkout identifiable without logging local paths or remotes."""
    root = Path(__file__).resolve().parents[2]
    if not (root / ".git").exists():
        return None

    def git(*args):
        return subprocess.run(["git", *args], cwd=root, check=True, capture_output=True,
                              timeout=5).stdout.strip()

    try:
        commit = git("rev-parse", "--verify", "HEAD").decode("ascii")
        changed = git("status", "--porcelain", "--", "codes/modular", "rtn")
        return {"commit": commit, "source_changes": bool(changed)}
    except (OSError, UnicodeError, subprocess.SubprocessError):
        return None


def _utc():
    return datetime.now(timezone.utc).isoformat()


def _measurements(row, data):
    stages = data["stages"]
    resources = stages.get("resources", {})
    if "workers" in resources:
        budget = resources["workers"]
        row.update(workers=budget if resources["device"] == "cpu" and budget > 1 else budget - 1,
                   threads_per_worker=1)
    if data["revision"] and not data["revision"]["source_changes"]:
        row["commit"] = data["revision"]["commit"]
    source = data.get("input", {})
    if source.get("sensor") in ("c4", "c5"):
        row["camera"] = source["sensor"]
    if source.get("shape"):
        frames, height, width = source["shape"]
        row.update(frames=frames, blocks=1, pixels=height * width,
                   images_read=frames if stages.get("ingest", {}).get("kind") == "fits" else 0)
    for name, field in (("ingest", "input_s"), ("screen", "prepare_s"), ("fit", "fit_s"), ("refine", "refine_s")):
        stage = stages.get(name, {})
        if "seconds" in stage:
            row[field] = stage["seconds"]
    if "candidates" in stages.get("fit", {}):
        row["candidates"] = stages["fit"]["candidates"]
    for name, stage in stages.items():
        if stage["status"] == "failed":
            row["end_reason"] = name.replace("_", "-") + "-failed"


@dataclass(frozen=True)
class RunLogger:
    """One run per output directory. Never log exception text or machine paths."""

    progress: bool = True

    @contextmanager
    def start(self, out, recipe, *, previous=None):
        out = Path(out)
        out.mkdir(mode=0o700, parents=True, exist_ok=False)
        prepared = recipe["reuse_prepared"]
        stage = "replay" if previous else "fit-refine" if prepared else "analyze"
        workload = "Prepared histograms" if prepared else "Raw stack and screening"
        with track(stage, "Match camera and candidate count before scaling the fit time.",
                   method=recipe["method"], workload=workload, output=out, previous=previous,
                   gpu=recipe["method"] != "cpu") as row:
            ids = {key: row[key] for key in IDS if key in row}
            if self.progress:
                print("Experiment", row["experiment_id"], "run", row["run_id"], flush=True)
            start = perf_counter()
            data = {"schema": 1, **ids, "started_utc": _utc(), "status": "running", "recipe": recipe,
                    "versions": _environment(), "revision": _revision(), "source_sha256": _sources(),
                    "stages": {}, "artifacts": {}}
            log = _Record(out, data, self.progress)
            log.save()
            try:
                yield log
            except BaseException as error:
                data.update(status="failed", error_type=type(error).__name__)
                raise
            else:
                data["status"] = "complete"
            finally:
                data.update(finished_utc=_utc(), wall_seconds=perf_counter() - start)
                log.save()
                _measurements(row, data)

    @staticmethod
    def verify(out, *, prepared=None):
        """Check local artifacts and, when supplied, a reused preparation."""
        out = Path(out)
        data = read_json(out / "run.json")
        if data.get("schema") != 1 or data.get("status") != "complete":
            raise ValueError("A completed analyzer run is required")
        required = {"policy.json", "initial/metadata.json", "initial/fits.npz"}
        if data["stages"]["refine"]["status"] == "complete":
            required.update(("refined/metadata.json", "refined/fits.npz", "refined/trials.npz"))
        if not data["recipe"]["reuse_prepared"]:
            required.update(("prepared/metadata.json", "prepared/screen.npz",
                             "prepared/hist.npz", "prepared/all_hist.npz"))
        elif prepared is not None:
            prepared = Path(prepared)
            if digest(prepared / "metadata.json") != data["input"]["prepared_metadata_sha256"]:
                raise ValueError("The reused preparation metadata has changed")
            for name in ("screen.npz", "hist.npz"):
                if digest(prepared / name) != data["input"]["artifact_sha256"][name]:
                    raise ValueError("The reused preparation artifacts have changed")
        if not required.issubset(data["artifacts"]):
            raise ValueError("Incomplete run artifact inventory")
        for name, expected in data["artifacts"].items():
            path = out / name
            if (not path.resolve().is_relative_to(out.resolve()) or not path.is_file()
                    or digest(path) != expected):
                raise ValueError("A run artifact is missing or has changed")
        return data


@dataclass
class _Record:
    out: Path
    data: dict
    progress: bool

    def save(self):
        save_json(self.out / "run.json", self.data)

    @contextmanager
    def stage(self, name):
        row = self.data["stages"][name] = {"status": "running", "started_utc": _utc()}
        self.save()
        start = perf_counter()
        try:
            yield row
        except BaseException:
            row["status"] = "failed"
            raise
        else:
            row["status"] = "complete"
        finally:
            row["seconds"] = perf_counter() - start
            self.save()
            if self.progress:
                print(f"{name} {row['status']} in {row['seconds']:.3f} s", flush=True)

    def archive(self, directory, meta):
        artifacts = self.data["artifacts"]
        artifacts[f"{directory}/metadata.json"] = digest(self.out / directory / "metadata.json")
        if directory == "prepared":
            for key, sha in meta["artifact_sha256"].items():
                artifacts[f"{directory}/{key}"] = sha
        else:
            artifacts[f"{directory}/fits.npz"] = meta["fits_sha256"]
            if "trials_sha256" in meta:
                artifacts[f"{directory}/trials.npz"] = meta["trials_sha256"]
