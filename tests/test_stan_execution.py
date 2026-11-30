"""Small required gate: freshly emitted Stan scores and full gradients.

The references are elementary probability formulas and analytic derivatives,
evaluated in BridgeStan's unconstrained coordinates without a Jacobian term.
Run with ``pixi run -e bridge stan-execution``.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
from scipy.special import expit, gammaln

from flatppl_testsuite.unified.harness import run_test_dir
from tests.test_unified import _gate_engine, assert_results_acceptable

pytestmark = [
    pytest.mark.stan_only,
    pytest.mark.filterwarnings("ignore:Loading a shared object"),
]

_CORPORA = Path(__file__).resolve().parents[1] / "corpora"
_CAPTURE = """flatppl_compat = "0.1"
alpha ~ Normal(0, 2)
eps ~ iid(Normal(0, 1), 3)
p = invlogit.(alpha .+ eps)
capture(p) = normalize(superpose(weighted(0.65, Binomial(5, p)),
                                 weighted(0.35, Dirac(0))))
y ~ capture.(p)
Pi_prior = lawof(record(alpha = alpha, eps = eps))
K = kernelof(record(y = y), alpha = alpha, eps = eps)
L = likelihoodof(K, record(y = [4, 0, 1]))
Pi_post = bayesupdate(L, Pi_prior)
a = elementof(reals)
e = elementof(cartpow(reals, 3))
inputs = (a, e)
outputs = logdensityof(Pi_post, record(alpha = a, eps = e))
"""


@pytest.fixture(scope="module")
def runner():
    _gate_engine("stan")
    from flatppl_testsuite.unified.runners import logdensity_stan

    return logdensity_stan


def _model(runner, emitted, point):
    import bridgestan

    code, data, manifest = emitted
    params = {p["stan"]: point[p["input"]] for p in manifest["parameters"]}
    data = {
        **data,
        **{
            d["stan"]: point[d["input"]]
            for d in manifest.get("data", [])
            if d["input"] in point
        },
    }
    model = bridgestan.StanModel(str(runner.compile_stan(code)), json.dumps(data))
    theta = model.param_unconstrain_json(json.dumps(params))
    return model, theta, manifest


def _check(model, theta, manifest, score, derivatives):
    # Stan flattens matrices column-first; param_names supplies the actual
    # order, so every component is checked without assuming manifest order.
    by_stan = {p["stan"]: derivatives[p["input"]] for p in manifest["parameters"]}
    gradient = []
    for name in model.param_names():
        field, *indices = name.split(".")
        value = np.asarray(by_stan[field])
        gradient.append(value[tuple(int(i) - 1 for i in indices)] if indices else value)
    got, grad = model.log_density_gradient(theta, propto=False, jacobian=False)
    # All fixtures have short, well-conditioned sums in double precision.
    np.testing.assert_allclose(got, score, atol=2e-11, rtol=2e-13)
    np.testing.assert_allclose(grad, gradient, atol=2e-11, rtol=2e-13)


@pytest.fixture(scope="module")
def capture(runner, tmp_path_factory):
    path = tmp_path_factory.mktemp("capture") / "model.flatppl"
    path.write_text(_CAPTURE)
    return runner._emit_file(path, "outputs", "capture")


@pytest.mark.parametrize("logit", [0.0, 30.0, 38.0])
def test_capture_score_and_full_gradient(runner, capture, logit):
    alpha = 0.2
    eps = np.array([logit - alpha, -0.3, 0.8])
    eta = alpha + eps
    y = np.array([4, 0, 1])
    # log P(Y=y | present), kept on the logit scale in the tails.
    binomial = gammaln(6) - gammaln(y + 1) - gammaln(6 - y)
    binomial += y * eta - 5 * np.logaddexp(0, eta)
    likelihood = math.log(0.65) + binomial
    likelihood[1] = np.logaddexp(likelihood[1], math.log(0.35))
    present = np.ones(3)
    present[1] = math.exp(math.log(0.65) + binomial[1] - likelihood[1])
    slope = present * (y - 5 * expit(eta))
    score = (
        likelihood.sum()
        - 2 * math.log(2 * math.pi)
        - math.log(2)
        - alpha**2 / 8
        - np.dot(eps, eps) / 2
    )
    model, theta, manifest = _model(runner, capture, {"a": alpha, "e": eps.tolist()})
    _check(
        model,
        theta,
        manifest,
        score,
        {"a": -alpha / 4 + slope.sum(), "e": -eps + slope},
    )


@pytest.mark.parametrize("shape", ["vector", "matrix", "runtime", "rank4"])
def test_sizeof_fill_score_and_full_gradient(runner, tmp_path, shape):
    if shape == "vector":
        source = """X = elementof(cartpow(reals, 3))
outputs = logdensityof(Normal(sum(fill(1, sizeof(X))) + X[1], 1), 0.4)
inputs = X
"""
        point = {"X": [0.2, -0.4, 0.7]}
        mean, derivatives = 3.2, {"X": np.array([-2.8, 0, 0])}
    elif shape == "matrix":
        source = """X = rowstack([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
mu = elementof(reals)
outputs = logdensityof(Normal(sum(fill(1, sizeof(X))) + mu, 1), 0.4)
inputs = mu
"""
        point = {"mu": -0.3}
        mean, derivatives = 5.7, {"mu": -5.3}
    elif shape == "runtime":
        source = """n = elementof(cartpow(posintegers, 2))
mu = elementof(reals)
inputs = (n, mu)
outputs = logdensityof(Normal(sum(fill(1, n)) + mu, 1), 0.4)
"""
        point = {"n": [3, 4], "mu": 0.2}
        mean, derivatives = 12.2, {"mu": -11.8}
    else:
        source = """mu = elementof(reals)
inputs = mu
outputs = logdensityof(Normal(sum(fill(1, [1, 2, 3, 4])) + mu, 1), 0.4)
"""
        point = {"mu": -0.1}
        mean, derivatives = 23.9, {"mu": -23.5}
    path = tmp_path / "model.flatppl"
    path.write_text('flatppl_compat = "0.1"\n' + source)
    emitted = runner._emit_file(path, "outputs", shape)
    model, theta, manifest = _model(runner, emitted, point)
    _check(
        model,
        theta,
        manifest,
        -math.log(2 * math.pi) / 2 - (0.4 - mean) ** 2 / 2,
        derivatives,
    )


@pytest.mark.parametrize("family", ["normal", "bernoulli", "poisson"])
def test_glm_domain_and_full_gradient(runner, family):
    case = _CORPORA / "regression" / f"glm_link_domain_{family}"
    # Preserve all frozen domain checks, including the infinite coefficient
    # and Poisson's finite intercept whose density rounds to negative infinity.
    assert_results_acceptable(run_test_dir(case, engines=["stan"]), allow_skip=False)
    point = json.loads((case / "test.json").read_text())["points"][0]
    x, beta = np.array(point["x"]), np.array(point["beta"])
    eta = point["alpha"] + x @ beta
    derivatives = {}
    if family == "normal":
        residual = np.array([1.0, 2.0, 0.5]) - eta
        sigma = point["sigma"]
        score = (
            -1.5 * math.log(2 * math.pi)
            - 3 * math.log(sigma)
            - np.dot(residual, residual) / (2 * sigma**2)
        )
        slope = residual / sigma**2
        # sigma is positive, so d/d log(sigma), with jacobian=False.
        derivatives["sigma"] = -3 + np.dot(residual, residual) / sigma**2
    elif family == "bernoulli":
        y = np.array([1, 0, 1])
        score = np.sum(y * eta - np.logaddexp(0, eta))
        slope = y - expit(eta)
    else:
        y = np.array([0, 2, 3])
        score = np.sum(y * eta - np.exp(eta) - gammaln(y + 1))
        slope = y - np.exp(eta)
    derivatives.update(x=np.outer(slope, beta), alpha=slope.sum(), beta=x.T @ slope)
    emitted = runner.emit(case, "outputs")
    model, theta, manifest = _model(runner, emitted, point)
    _check(model, theta, manifest, score, derivatives)


@pytest.mark.parametrize("design", ["fixed", "parameter"])
@pytest.mark.parametrize("family", ["normal", "bernoulli", "poisson"])
def test_named_regression_finite_arguments_at_evaluation(
    runner, tmp_path, family, design
):
    member, y = {
        "normal": ("NormalGLM", "[1.0, 2.0, 0.5]"),
        "bernoulli": ("BernoulliLogitGLM", "[1, 0, 1]"),
        "poisson": ("PoissonLogGLM", "[0, 2, 3]"),
    }[family]
    if family == "bernoulli" and design == "fixed":
        y = "[1, 1, 1]"
    x = (
        "rowstack([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])"
        if design == "fixed"
        else "elementof(cartpow(reals, [3, 2]))"
    )
    scale = ", sigma" if family == "normal" else ""
    inputs = ["alpha", "beta", "active"] + (["sigma"] if scale else [])
    if design == "parameter":
        inputs.insert(0, "x")
    path = tmp_path / "model.flatppl"
    path.write_text(f"""flatppl_compat = "0.1"
reg = standard_module("regression", "0.1")
x = {x}
alpha = elementof(reals)
beta = elementof(cartpow(reals, 2))
active = elementof(reals)
sigma = elementof(posreals)
y = {y}
inputs = ({", ".join(inputs)})
mu = ifelse(active > 0, logdensityof(reg.{member}(x, alpha, beta{scale}), y), 0.0)
outputs = logdensityof(Normal(mu, 1), 0.0)
""")
    code, data, manifest = runner._emit_file(path, "outputs", family)
    fixture = _CORPORA / "regression" / f"glm_link_domain_{family}" / "test.json"
    frozen = json.loads(fixture.read_text())
    regular = {k: v for k, v in frozen["points"][0].items() if k in inputs}
    regular["active"] = 1.0
    outside = {"error": "outside its declared value set"}
    points = [
        regular,
        {**regular, "beta": ["inf", 0.0]},
        {**regular, "alpha": "inf"},
        {**regular, "beta": ["nan", 0.0]},
        {**regular, "active": -1.0, "beta": ["inf", 0.0]},
    ]
    regular_score = frozen["expected"][0]
    if family == "bernoulli" and design == "fixed":
        eta = regular["alpha"] + np.array(frozen["points"][0]["x"]) @ regular["beta"]
        regular_score = np.sum(eta - np.logaddexp(0, eta))
    normal_constant = -math.log(2 * math.pi) / 2
    expected = [
        normal_constant - regular_score**2 / 2,
        outside,
        outside,
        outside,
        normal_constant,
    ]
    if design == "parameter":
        points.extend(
            [
                {**regular, "x": [[0.0, 0.0]] * 3, "beta": ["inf", 0.0]},
                {**regular, "x": [["inf", 0.0]] * 3},
            ]
        )
        expected.extend([outside, outside])
        if family == "bernoulli":
            points.append(
                {
                    **regular,
                    "x": [[1.0, 1.0], [-1.0, 1.0], [1.0, 1.0]],
                    "beta": ["inf", 0.0],
                }
            )
            expected.append(outside)
    if family == "normal":
        points.append({**regular, "sigma": "inf"})
        expected.append(outside)
    names = list(regular)
    routes = runner._routes(
        manifest, names, {n: n for n in names}, lambda p: p.get("input")
    )
    results = runner._score_points(
        family, design, code, data, routes, points, expected, {"atol": 1e-11, "rtol": 0}
    )
    assert_results_acceptable(results, allow_skip=False)


def test_repeated_gather_preserves_binomial_logits(runner, tmp_path):
    path = tmp_path / "gathered.flatppl"
    path.write_text("""flatppl_compat = "0.1"
eta = elementof(cartpow(reals, 3))
p = invlogit.(eta)
inputs = eta
outputs = logdensityof(Binomial.(5, p[[2, 1, 2]]), [4, 1, 0]) + logdensityof(Binomial(5, p[2]), 4)
""")
    emitted = runner._emit_file(path, "outputs", "gathered binomial logits")
    eta = np.array([-2.0, 38.0, 0.75])
    selected = [1, 0, 1, 1]
    y = np.array([4, 1, 0, 4])
    logits = eta[selected]
    choose = gammaln(6) - gammaln(y + 1) - gammaln(6 - y)
    score = (choose + y * logits - 5 * np.logaddexp(0, logits)).sum()
    gradient = np.zeros_like(eta)
    np.add.at(gradient, selected, y - 5 * expit(logits))
    model, theta, manifest = _model(runner, emitted, {"eta": eta.tolist()})
    _check(model, theta, manifest, score, {"eta": gradient})


def test_empty_regression_still_checks_coefficients(runner, tmp_path):
    path = tmp_path / "empty.flatppl"
    path.write_text("""flatppl_compat = "0.1"
reg = standard_module("regression", "0.1")
zero = lengthof(filter(fn(_ > 2), [1]))
x = fill(0.0, [zero, 2])
y = fill(1, zero)
a = elementof(reals)
b = elementof(cartpow(reals, 2))
inputs = (a, b)
outputs = logdensityof(reg.BernoulliLogitGLM(x, a, b), y)
""")
    code, data, manifest = runner._emit_file(path, "outputs", "empty regression")
    regular = {"a": 0.1, "b": [0.2, -0.3]}
    points = [regular, {**regular, "a": "inf"}, {**regular, "b": ["inf", 0.0]}]
    outside = {"error": "outside its declared value set"}
    routes = runner._routes(
        manifest, ["a", "b"], {"a": "a", "b": "b"}, lambda p: p.get("input")
    )
    results = runner._score_points(
        "empty",
        "logdensity",
        code,
        data,
        routes,
        points,
        [0.0, outside, outside],
        {"atol": 0, "rtol": 0},
    )
    assert_results_acceptable(results, allow_skip=False)
