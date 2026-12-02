"""Re-derive the frozen HS3 0.3 values independently of the converter and ROOT."""

import os
import shutil
from pathlib import Path

import pytest

from flatppl_testsuite.config import CONFIG
from flatppl_testsuite.formats.hs3.importer import convert
from flatppl_testsuite.scoring.compare import compare_vectors
from flatppl_testsuite.scoring.engine import JsScoreEngine
from flatppl_testsuite.unified.loader import load_test, load_test_module
from flatppl_testsuite.unified.runners import logdensity_js

_CASES = Path(__file__).resolve().parents[2] / "corpora" / "hs3" / "v03"


@pytest.mark.parametrize(
    "case", sorted(_CASES.glob("*/test.json")), ids=lambda p: p.parent.name
)
def test_frozen_values_agree_with_closed_form(case):
    oracle = load_test_module(case.parent).oracle
    for check in load_test(case.parent).body["checks"]:
        actual = [oracle(check["binding"], p) for p in check["points"]]
        compare_vectors(actual, check["expected"], check["tolerance"])


def test_native_js_scores_fractional_and_zero_event_weights(tmp_path):
    if not (shutil.which(str(CONFIG.flatppl_bin)) and logdensity_js.engine_available()):
        reason = "native HS3 scoring requires the FlatPPL converter and JS engine"
        if "js" in os.environ.get("FLATPPL_REQUIRE_ENGINES", "").split(","):
            pytest.fail(reason)
        pytest.skip(reason)

    case = _CASES / "weighted_channels"
    model = tmp_path / "model.flatppl"
    model.write_text(convert(case / "hs3.json"))
    check = next(c for c in load_test(case).body["checks"] if c["id"] == "present_zero")
    engine = JsScoreEngine()
    actual = [engine.log_density(model, check["binding"], p) for p in check["points"]]
    compare_vectors(actual, check["expected"], check["tolerance"])
