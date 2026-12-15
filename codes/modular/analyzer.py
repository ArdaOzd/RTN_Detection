"""Compose one RTN experiment from replaceable, batch-oriented stages."""

from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from .anderson_darling import DitheredAD
from .archive_cache import reuse_prepared
from .compare_data import Classifier, digest, prepare, read_json
from .cpu_fit import CPUTrustRegion
from .fitting import Fitter
from .images import ImageReader
from .run_logger import RunLogger
from .selection import RefitSelection
from .visualization import RTNVisualizer
from .worker_pool import reuse_fit_pool


@dataclass(frozen=True)
class Preparation:
    block_pixels: int = 256
    clip_scale: str = "pixel"
    split_seed: int = 20261211
    force_all: bool = False

    def __post_init__(self):
        if type(self.split_seed) is not int or self.split_seed < 0:
            raise ValueError("Reproducible pixel splits require a nonnegative integer seed")


@dataclass(frozen=True)
class Analysis:
    output: Path
    prepared: Path
    initial: Path
    refined: Path | None

    @property
    def final(self):
        return self.refined or self.initial


@dataclass(frozen=True)
class RTNAnalyzer:
    reader: ImageReader = ImageReader()
    classifier: Classifier = DitheredAD()
    preparation: Preparation = Preparation()
    fitter: Fitter = CPUTrustRegion()
    selection: RefitSelection = RefitSelection()
    visualizer: RTNVisualizer = RTNVisualizer()
    logger: RunLogger = RunLogger()

    def run(self, source, out, *, sensor):
        """Read a stack, screen and bin once, then fit and selectively refine."""
        return self._run(Path(source), Path(out), sensor, reuse=False)

    def run_prepared(self, prepared, out):
        """Reuse an existing preparation as-is, including its original classifier."""
        return self._run(Path(prepared), Path(out), None, reuse=True)

    def _recipe(self, sensor, reuse):
        recipe = {
            "reuse_prepared": reuse, "sensor": sensor,
            "method": self.fitter.method, "fitter": asdict(self.fitter),
            "selection": self.selection.to_policy(), "visualizer": asdict(self.visualizer),
            "logger": asdict(self.logger),
        }
        if not reuse:
            if isinstance(self.classifier, DitheredAD) and self.classifier.dither_seed is None:
                raise ValueError("Reproducible AD screening requires an explicit dither seed")
            recipe.update(reader=asdict(self.reader), preparation=asdict(self.preparation),
                          classifier=self.classifier.name,
                          classifier_settings=asdict(self.classifier) if is_dataclass(self.classifier) else {})
        return recipe

    def _prepare(self, source, out, sensor, log, workers):
        with TemporaryDirectory(dir=out, prefix=".ingest-") as scratch:
            with log.stage("ingest") as stage:
                stack = self.reader.read(source, sensor, Path(scratch))
                stage.update(kind=stack.kind, source_sha256=stack.source_sha256)
                if stack.kind == "npy":
                    log.data["recipe"]["reader"]["npy_layout"] = stack.layout
            with log.stage("screen") as stage:
                meta = prepare(stack.raw, sensor, out / "prepared", classifier=self.classifier,
                               allow_nonpaper=stack.kind != "paper", frame_manifest=stack.manifest,
                               source_metadata=stack.tile, origin_yx=stack.origin, record_paths=False,
                               raw_layout=stack.layout, workers=workers,
                               **asdict(self.preparation))
                stage.update(candidates=meta["candidate_count"], classifier=meta["classifier"],
                             workers=meta.get("workers", 1),
                             component_seconds=meta["component_wall_seconds"])
                log.archive("prepared", meta)
        return meta

    def _run(self, source, out, sensor, *, reuse, expected=None):
        with (self.logger.start(out, self._recipe(sensor, reuse), previous=expected) as log,
              reuse_prepared(), reuse_fit_pool()):
            with log.stage("resources") as stage:
                plan = self.fitter.resources()
                stage.update(plan)
            prepared = source if reuse else out / "prepared"
            if reuse:
                with log.stage("reuse_prepared") as stage:
                    meta = read_json(prepared / "metadata.json")
                    stage.update(sensor=meta["sensor"], candidates=meta["candidate_count"])
                    log.data["recipe"]["sensor"] = meta["sensor"]
            else:
                meta = self._prepare(source, out, sensor, log, plan["workers"])
            identity = {key: meta.get(key) for key in (
                "sensor", "shape", "origin", "raw_sha256", "ordered_frame_manifest_sha256",
                "source_metadata_sha256", "artifact_sha256",
            )}
            if reuse:
                identity["prepared_metadata_sha256"] = digest(prepared / "metadata.json")
            else:
                identity["source_sha256"] = log.data["stages"]["ingest"]["source_sha256"]
            log.data["input"] = identity
            if expected is not None:
                with log.stage("verify_input"):
                    if expected["input"] != identity:
                        raise ValueError("Replay input or screening artifacts differ from the original run")

            initial = out / "initial"
            with log.stage("fit") as stage:
                first = self.fitter.fit(prepared, initial)
                stage.update(candidates=first["candidate_count"], classes=first["class_counts"]["final"])
                log.archive("initial", first)
            families = first["fit_families"]
            self.selection.save_policy(out / "policy.json", families)
            log.data["artifacts"]["policy.json"] = digest(out / "policy.json")
            refined = None
            if first["candidate_count"] and self.selection.active_selectors(families):
                with log.stage("refine") as stage:
                    refined = out / "refined"
                    second = self.fitter.refine(prepared, initial, refined, self.selection)
                    if log.data["artifacts"]["policy.json"] != second["refinement_policy_sha256"]:
                        raise ValueError("Recorded selection policy differs from the applied policy")
                    log.archive("refined", second)
                    stage.update(classes=second["class_counts"]["final"], trials=second["refinement_diagnostics"])
            else:
                reason = "no fitted candidates" if not first["candidate_count"] else "no applicable selector"
                log.data["stages"]["refine"] = {"status": "skipped", "reason": reason, "seconds": 0.0}
            if expected is not None:
                def numerical(record):
                    return {k: v for k, v in record["artifacts"].items() if k.endswith(".npz")}
                with log.stage("verify_outputs"):
                    if numerical(log.data) != numerical(expected):
                        raise ValueError("Replay produced different numerical archives")
                    log.data["replay_verified"] = True
        return Analysis(out, prepared, initial, refined)

    @classmethod
    def replay(cls, previous, source, out, *, classifier_types=(), selector_types=()):
        """Rebuild from a recorded recipe. Only explicitly allowed classes can be loaded."""
        from .solver_study import METHODS

        saved = read_json(Path(previous) / "run.json")
        if saved.get("status") != "complete" or saved.get("schema") != 1:
            raise ValueError("Only completed analyzer runs can be replayed")
        recipe = saved["recipe"]
        classifiers = {item.name: item for item in (DitheredAD, *classifier_types)}
        name = recipe.get("classifier", DitheredAD.name)
        if name not in classifiers:
            raise ValueError("Provide the recorded custom classifier type for replay")
        reader = dict(recipe.get("reader", {}))
        if saved.get("stages", {}).get("ingest", {}).get("kind") == "npy":
            reader.setdefault("npy_layout", "frames-first")
        analyzer = cls(
            reader=ImageReader(**reader),
            classifier=classifiers[name](**recipe.get("classifier_settings", {})),
            preparation=Preparation(**recipe.get("preparation", {})),
            fitter=METHODS[recipe["method"]](**recipe["fitter"]),
            selection=RefitSelection.from_policy(recipe["selection"], selector_types=selector_types),
            visualizer=RTNVisualizer(**recipe["visualizer"]), logger=RunLogger(**recipe["logger"]),
        )
        return analyzer._run(Path(source), Path(out), recipe["sensor"], reuse=recipe["reuse_prepared"],
                             expected=saved)
