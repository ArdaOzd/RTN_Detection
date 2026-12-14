"""Compose and serialize the batched strategies that choose refinement trials."""

import inspect
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from .common_fit import FitCase
from .compare_data import atomic_file, digest, read_json
from .nested_selector import NestedSelector
from .residual_selector import ResidualSelector


TRIAL_KIND = {"incumbent": 0, "residual": ResidualSelector.trial_kind, "nested": NestedSelector.trial_kind}
BUILTIN_SELECTORS = (ResidualSelector, NestedSelector)
FROZEN_POLICY = Path(__file__).with_name("refinement_policy_v2.json")


class RefitSelector(Protocol):
    """A source-backed dataclass whose constructor settings round-trip through JSON."""

    name: str
    trial_kind: int
    trigger_flags: dict[str, int]
    families: tuple[int, ...]
    required_families: tuple[int, ...]

    def payload(self, base, rows, family, anchors, anchor_kind) -> dict[str, np.ndarray]:
        """Gather batch inputs. Keys prefixed with scan_ are also archived."""

    def scan(self, case: FitCase, data) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return proposed starts, per-row trigger bits, and per-start weighted SSE."""


@dataclass(frozen=True)
class RefitSelection:
    """An ordered, configurable set of selectors, defaulting to frozen v2."""

    selectors: tuple[RefitSelector, ...] = (ResidualSelector(), NestedSelector())
    seed: int = 215970

    def __post_init__(self):
        object.__setattr__(self, "selectors", tuple(self.selectors))
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("A refinement policy needs a nonnegative integer seed")
        kind_codes = dict(TRIAL_KIND)
        used_families = set()
        for selector in self.selectors:
            name, code = selector.name, selector.trial_kind
            if not re.fullmatch(r"[a-z][a-z0-9_]*", name) or type(code) is not int or not 1 <= code <= 255:
                raise ValueError("A refinement selector needs a name and a nonzero uint8 trial kind")
            if kind_codes.get(name, code) != code or any(
                code == assigned and name != key for key, assigned in kind_codes.items()
            ):
                raise ValueError("Refinement selector names and trial kinds must map one-to-one")
            kind_codes[name] = code
            for family in selector.families:
                if family not in (3, 5) or (family, name) in used_families:
                    raise ValueError("Select each refinement strategy once per 3G or 5G family")
                used_families.add((family, name))

    def active_selectors(self, fit_families):
        available = set(fit_families)
        return tuple(selector for selector in self.selectors
                     if available.intersection(selector.families) and available.issuperset(selector.required_families))

    def to_policy(self, fit_families=(1, 3, 5)):
        """Use the original JSON schema whenever it preserves the active recipe."""
        active = self.active_selectors(fit_families)
        by_family = {str(family): [selector for selector in active if family in selector.families]
                     for family in (3, 5)}
        if active and all(type(selector) in BUILTIN_SELECTORS for selector in active) and all(
            [selector.trial_kind for selector in selectors] == sorted(selector.trial_kind for selector in selectors)
            for selectors in by_family.values()
        ):
            families = {family: {selector.name: selector.policy_options() for selector in selectors}
                        for family, selectors in by_family.items() if selectors}
            return {"version": 1, "seed": self.seed, "families": families}
        selectors = [{"implementation": _selector_id(type(selector)), "parameters": asdict(selector)}
                     for selector in active]
        # Normalize tuple-valued fields so a JSON readback compares equal at resume.
        return json.loads(json.dumps({"version": 2, "seed": self.seed, "selectors": selectors}, allow_nan=False))

    def save_policy(self, path, fit_families=(1, 3, 5)):
        """Save the same policy bytes that refinement records and hashes."""
        with atomic_file(Path(path)) as output:
            output.write(encode_policy(self.to_policy(fit_families)))

    @classmethod
    def from_policy(cls, policy, fit_families=(1, 3, 5), *, selector_types=()):
        """Load a policy. Custom types are explicitly supplied by the caller."""
        if isinstance(policy, (str, Path)):
            policy = read_json(Path(policy))
        if not isinstance(policy, dict):
            raise ValueError("A refinement policy must be a JSON object")
        if set(policy) == {"version", "seed", "families"} and policy["version"] == 1:
            return cls(_legacy_selectors(policy["families"], fit_families), policy["seed"])
        if set(policy) != {"version", "seed", "selectors"} or policy["version"] != 2 or not isinstance(
            policy["selectors"], list
        ):
            raise ValueError("A refinement policy needs a supported version, a seed, and selectors")
        types = {_selector_id(selector): selector for selector in (*BUILTIN_SELECTORS, *selector_types)}
        selectors = []
        for entry in policy["selectors"]:
            if not isinstance(entry, dict) or set(entry) != {"implementation", "parameters"} or not isinstance(
                entry["implementation"], str
            ) or not isinstance(entry["parameters"], dict):
                raise ValueError("A serialized refinement selector needs an implementation and parameters")
            implementation = types.get(entry["implementation"])
            if implementation is None:
                raise ValueError("Register the custom refinement selector before loading its policy")
            selectors.append(implementation(**entry["parameters"]))
        return cls(tuple(selectors), policy["seed"])

    def extra_source_hashes(self, fit_families):
        """Include active extension implementations in the run fingerprint."""
        hashes = {}
        for implementation in {type(selector) for selector in self.active_selectors(fit_families)}:
            if implementation in BUILTIN_SELECTORS:
                continue
            source = inspect.getsourcefile(implementation)
            if source is None or not Path(source).is_file():
                raise ValueError("Custom refinement selectors need a readable Python source file")
            hashes[_selector_id(implementation)] = digest(Path(source))
        return hashes


def _selector_id(implementation):
    return f"{implementation.__module__}:{implementation.__qualname__}"


def encode_policy(policy):
    if policy["version"] == 1 and FROZEN_POLICY.is_file():
        frozen = FROZEN_POLICY.read_bytes()
        if json.loads(frozen) == policy:
            return frozen
    return (json.dumps(policy, indent=2, allow_nan=False) + "\n").encode()


def legacy_selector(family, kind, settings):
    if kind == "residual":
        margin = None if settings is True else settings["projection_margin"]
        return ResidualSelector(projection_margin=margin, families=(family,))
    if kind == "nested":
        return NestedSelector(projection_margin=settings.get("projection_margin"),
                              unexplained_fraction=settings.get("unexplained_fraction"))
    raise ValueError("Unknown refinement strategy")


def _legacy_selectors(policies, families):
    if not isinstance(policies, dict) or set(policies) - {str(k) for k in families if k > 1}:
        raise ValueError("Refinement policy families must exist in the baseline")
    selectors = []
    for family, options in policies.items():
        if not isinstance(options, dict) or set(options) - {"residual", "nested"}:
            raise ValueError("Unknown refinement strategy")
        residual = options.get("residual", False)
        if type(residual) is not bool and (not isinstance(residual, dict) or set(residual) != {"projection_margin"}
                                         or type(residual["projection_margin"]) not in (int, float)):
            raise ValueError("The residual strategy needs a boolean or a projection margin in [0, 1)")
        if residual:
            selectors.append(legacy_selector(int(family), "residual", residual))
        if "nested" in options:
            nested = options["nested"]
            if family != "3" or 5 not in families or not isinstance(nested, dict) or not nested:
                raise ValueError("Nested refinement needs a 3G target, a baseline 5G fit, and a trigger")
            if set(nested) - {"projection_margin", "unexplained_fraction"}:
                raise ValueError("Unknown nested trigger")
            if any(type(value) not in (int, float) for value in nested.values()):
                raise ValueError("Nested trigger fractions must be in [0, 1)")
            selectors.append(legacy_selector(int(family), "nested", nested))
    if not selectors:
        raise ValueError("The refinement policy has no enabled strategies")
    return tuple(selectors)


def read_policy(path, families):
    policy = read_json(Path(path))
    RefitSelection.from_policy(policy, families)
    return policy
