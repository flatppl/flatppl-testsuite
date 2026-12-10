"""The source-derivative runner's size transform, tangent directions and jvp bound."""

import json

import numpy as np
import pytest

from flatppl_testsuite.unified.runners import gradient_source as runner


def test_integer_length_scales_and_reports_the_old_length():
    text, old = runner.scale_text("N = 100\nM = 6\n", "N", 2)
    assert (text, old) == ("N = 200\nM = 6\n", 100)


def test_array_literal_repeats_across_lines():
    text = "u = [1,0,\n  1]\nv = [2]\n"
    scaled, old = runner.scale_text(text, "u", 2)
    assert old is None
    assert scaled == "u = [1,0,\n  1, 1,0,\n  1]\nv = [2]\n"


def test_data_axes_of_the_old_length_repeat():
    data = {"x": [[1, 2], [3, 4], [5, 6]], "n": [7, 8], "y": [1, 2, 3]}
    assert runner._repeat_axis(data, 3, 2) == {
        "x": [[1, 2], [3, 4], [5, 6]] * 2, "n": [7, 8], "y": [1, 2, 3] * 2,
    }


def test_scaled_unit_rewrites_model_and_data(tmp_path):
    unit = tmp_path / "corpus" / "unit"
    (unit / "data").mkdir(parents=True)
    (unit / "data" / "d.json").write_text(json.dumps({"y": [1.0, 2.0]}))
    (unit / "model.flatppl").write_text(
        'T = 2\ndata = load_data("data/d.json", cartprod(y = cartpow(reals, T)))\n')
    (unit / "query.flatppl").write_text("")
    copy = runner.scaled_unit(unit, "model.flatppl", ["T"], 2, tmp_path / "out")
    assert copy.joinpath("model.flatppl").read_text().startswith("T = 4\n")
    assert json.loads(copy.joinpath("data/d.json").read_text()) == {"y": [1.0, 2.0, 1.0, 2.0]}
    assert unit.joinpath("model.flatppl").read_text().startswith("T = 2\n")


def test_simplex_direction_lies_in_the_tangent_space():
    v = runner.direction([[0.2, 0.3, 0.5], [0.1, 0.1, 0.8]], 1, simplex=True)
    np.testing.assert_allclose(v.sum(axis=-1), 0.0, atol=1e-15)
    assert np.all(v[:, 0] < 0)
    np.testing.assert_array_equal(runner.direction([1.0, 2.0], 2, simplex=False), [0.5, 0.5])


def test_jvp_bound_is_the_per_element_tolerance_contracted_with_the_direction():
    grads = [np.array(2.0), np.array([-1.0, 4.0])]
    dirs = [np.array(0.3), np.array([0.4, 0.4])]
    assert runner.jvp_bound(grads, dirs, 1e-3, 1e-2) == pytest.approx(
        0.3 * (1e-3 + 2e-2) + 0.4 * (1e-3 + 1e-2) + 0.4 * (1e-3 + 4e-2), rel=1e-14)
