"""Source derivatives keep their StableHLO size when a scan length grows.

A unit lists `size_checks` in its `"stablehlo-source"` block. Each entry names
the lengths to scale, the scales, the modes and the target. Each mode is one
case, which asserts the same op count at every scale. An entry with `xfail`
records a known growth as a strict expected failure, so the case fails once
the emitter is fixed.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from flatppl_testsuite.unified.runners import gradient_source as gs
from tests.test_unified import _gate_engine

_CORPORA = Path(__file__).resolve().parents[1] / "corpora"


class SizeGrowth(AssertionError):
    """The op count changes with the scaled length."""


def _cases():
    for manifest in sorted(_CORPORA.rglob("test.json")):
        body = json.loads(manifest.read_text())
        block = body.get("stablehlo-source", {})
        for check in block.get("size_checks", []):
            target = check.get("target", "cpu")
            for mode in check.get("modes", list(gs.MODES)):
                marks = [pytest.mark.stablehlo_only]
                if "xfail" in check:
                    marks.append(pytest.mark.xfail(reason=check["xfail"], raises=SizeGrowth, strict=True))
                yield pytest.param(
                    manifest.parent, {**body, **block}, check, mode, target,
                    id=f"{manifest.parent.relative_to(_CORPORA)}::{mode}-{target}", marks=marks,
                )


_CASES = list(_cases())

# The size cases, pinned so that one cannot vanish with a green run.
EXPECTED_IDS = {
    "fragment/callback_scan_parameters::gradient-cpu",
    "fragment/callback_scan_parameters::jvp-cpu",
    "posteriordb/ecdc0401-covid19imperial_v2::gradient-cpu",
    "posteriordb/ecdc0401-covid19imperial_v2::jvp-gpu",
    "posteriordb/ecdc0401-covid19imperial_v2::jvp-cpu",
    "stablehlo-gradient/hgf_binary_3level::gradient-cpu",
    "stablehlo-gradient/hgf_binary_3level::jvp-cpu",
}


def test_size_case_roster():
    assert {case.id for case in _CASES} == EXPECTED_IDS


@pytest.mark.parametrize(("unit", "body", "check", "mode", "target"), _CASES)
def test_source_derivative_size(unit, body, check, mode, target):
    _gate_engine("stablehlo-source")
    scales = check.get("scales", [1, 2])
    counts = gs.size_counts(unit, body.get("model", "model.flatppl"),
                            body.get("grad_params", body["inputs"]), check["params"],
                            scales, mode, None if target == "cpu" else target)
    if len(set(counts)) != 1:
        raise SizeGrowth(", ".join(f"{n} ops at x{s}" for s, n in zip(scales, counts)))
