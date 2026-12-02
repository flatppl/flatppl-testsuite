"""Re-derive the frozen HS3 0.3 values independently of the converter and ROOT."""

from pathlib import Path

import pytest

from flatppl_testsuite.scoring.compare import compare_vectors
from flatppl_testsuite.unified.loader import load_test, load_test_module

_CASES = Path(__file__).resolve().parents[2] / "corpora" / "hs3" / "v03"


@pytest.mark.parametrize(
    "case", sorted(_CASES.glob("*/test.json")), ids=lambda p: p.parent.name
)
def test_frozen_values_agree_with_closed_form(case):
    oracle = load_test_module(case.parent).oracle
    for check in load_test(case.parent).body["checks"]:
        actual = [oracle(check["binding"], p) for p in check["points"]]
        compare_vectors(actual, check["expected"], check["tolerance"])
