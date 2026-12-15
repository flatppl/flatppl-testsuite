"""Special functions execute at live inputs and preserve Bessel order derivatives."""

import numpy as np
import pytest
from scipy import special

from flatppl_testsuite.unified import stablehlo_exec as ex
from tests.test_unified import _gate_engine


@pytest.mark.stablehlo_only
@pytest.mark.parametrize("name,oracle,point", [
    ("gammainc", special.gammainc, [2.5, 1.3]),
    ("gammainc", special.gammainc, [10000., 9999.]),
    ("betainc", special.betainc, [2.5, 3.7, .3]),
    ("betainc", special.betainc, [10000., 20000., .3333]),
])
def test_incomplete_ratios_keep_all_parameter_derivatives(tmp_path, name, oracle, point):
    _gate_engine("stablehlo")
    query = tmp_path / (name + "-gradient.flatppl")
    args = [f"x{i}" for i in range(len(point))]
    query.write_text(
        's = standard_module("special-functions", "0.1")\n'
        + "\n".join(f"{arg} = external(posreals)" for arg in args)
        + f"\ninputs = ({', '.join(args)})\noutputs = s.{name}({', '.join(args)})\n"
    )
    source = ex.emit(query, "logdensity", dtype="f64")
    actual = ex.gradient(source, point, list(range(len(point))))
    for i, value in enumerate(actual):
        estimates = []
        for multiplier in (1., .5):
            step = multiplier * 1e-5 * max(abs(point[i]), 1)
            left, right = point.copy(), point.copy()
            left[i] -= step
            right[i] += step
            estimates.append((oracle(*right) - oracle(*left)) / (2 * step))
        assert estimates[0] == pytest.approx(estimates[1], rel=2e-5, abs=1e-10)
        assert value == pytest.approx(estimates[1], rel=2e-5, abs=1e-10)


@pytest.mark.stablehlo_only
@pytest.mark.parametrize("precision,tolerance", [("f32", 4e-5), ("f64", 2e-10)])
def test_special_functions_preserve_principal_branches_and_runtime_arguments(
    tmp_path, precision, tolerance,
):
    _gate_engine("stablehlo")
    query = tmp_path / "special-functions.flatppl"
    query.write_text(
        's = standard_module("special-functions", "0.1")\n'
        "v = external(reals)\nz = external(reals)\nx = external(posreals)\n"
        "a = external(posreals)\nb = external(posreals)\np = external(unitinterval)\n"
        "j = s.bessel_j(v, z)\ni = s.bessel_i(v, z)\n"
        "inputs = (v, z, x, a, b, p)\n"
        "outputs = (real(j), imag(j), real(i), imag(i), "
        "s.bessel_y(v, x), s.bessel_k(v, x), s.airy(z), "
        "s.gammainc(a, x), s.betainc(a, b, p))\n"
    )
    source = ex.emit(query, "logdensity", dtype=precision)
    jax, jnp, _ = ex._jax()
    evaluate = jax.jit(ex.call_with_status(source))
    dtype = np.float32 if precision == "f32" else np.float64
    for point in [
        [.5, -2, 2, 2.5, 3.7, .3],
        [-2.3, 3.2, .1, .1, 2, .0001],
        [12, 10, 30, 10, 50, .95],
    ]:
        point = np.asarray(point, dtype=dtype)
        v, z, x, a, b, p = point.astype(float)
        j, i = special.jv(v, complex(z)), special.iv(v, complex(z))
        expected = np.array([
            j.real, j.imag, i.real, i.imag, special.yv(v, x), special.kv(v, x),
            special.airy(z)[0], special.gammainc(a, x), special.betainc(a, b, p),
        ])
        actual = np.asarray(ex.expect_valid(evaluate(*(jnp.asarray(t) for t in point))))
        # Complex components may vanish exactly. Scale their absolute error
        # to the magnitude of the corresponding complex value.
        atol = np.zeros(9)
        atol[:2] = tolerance * abs(j)
        atol[2:4] = tolerance * abs(i)
        assert np.all(np.abs(actual - expected) <= tolerance * np.abs(expected) + atol)


@pytest.mark.stablehlo_only
@pytest.mark.parametrize("name,oracle", [
    ("bessel_j", special.jv), ("bessel_y", special.yv),
    ("bessel_i", special.iv), ("bessel_k", special.kv),
])
def test_bessel_order_derivatives_remain_continuous_at_integers(tmp_path, name, oracle):
    _gate_engine("stablehlo")
    query = tmp_path / (name + ".flatppl")
    expression = f"s.{name}(v, x)"
    if name in ("bessel_j", "bessel_i"):
        expression = f"real({expression})"
    query.write_text(
        's = standard_module("special-functions", "0.1")\n'
        "v = external(reals)\nx = external(posreals)\n"
        f"inputs = (v, x)\noutputs = {expression}\n"
    )
    source = ex.emit(query, "logdensity", dtype="f64")
    step = 1e-5
    for order in (-2., 0., 2.):
        point = [order, 1.3]
        expected = (oracle(order + step, point[1]) - oracle(order - step, point[1])) / (2 * step)
        actual = ex.gradient(source, point, [0])[0]
        assert actual == pytest.approx(expected, rel=2e-6, abs=2e-8)


@pytest.mark.stablehlo_only
@pytest.mark.parametrize("name,oracle", [("bessel_j", special.jv), ("bessel_i", special.iv)])
def test_negative_argument_bessel_keeps_phase_derivatives(tmp_path, name, oracle):
    _gate_engine("stablehlo")
    query = tmp_path / (name + "-phase.flatppl")
    query.write_text(
        's = standard_module("special-functions", "0.1")\n'
        "v = external(reals)\ninputs = v\n"
        f"outputs = imag(s.{name}(v, -1.3))\n"
    )
    source = ex.emit(query, "logdensity", dtype="f64")
    step = 1e-5
    for order in (-2., 0., 2.):
        expected = (oracle(order + step, -1.3 + 0j).imag
                    - oracle(order - step, -1.3 + 0j).imag) / (2 * step)
        assert ex.gradient(source, [order], [0])[0] == pytest.approx(expected, rel=2e-6, abs=2e-8)


@pytest.mark.stablehlo_only
def test_airy_preserves_the_derivative_at_zero(tmp_path):
    _gate_engine("stablehlo")
    query = tmp_path / "airy-origin.flatppl"
    query.write_text(
        's = standard_module("special-functions", "0.1")\n'
        "x = external(reals)\ninputs = x\noutputs = s.airy(x)\n"
    )
    source = ex.emit(query, "logdensity", dtype="f64")
    for point in (-1e-8, 0., 1e-8):
        expected, derivative, _, _ = special.airy(point)
        assert ex.value(source, [point]) == pytest.approx(expected, rel=2e-11)
        assert ex.gradient(source, [point], [0])[0] == pytest.approx(derivative, rel=2e-10)


@pytest.mark.stablehlo_only
@pytest.mark.parametrize("precision,tol", [("f32", 1e-4), ("f64", 3e-10)])
def test_special_function_order_derivatives(tmp_path, precision, tol):
    _gate_engine("stablehlo")
    query = tmp_path / "order.flatppl"
    query.write_text(
        's = standard_module("special-functions", "0.1")\n'
        "v = external(reals)\nz = external(reals)\nx = ifelse(iszero(z), 1.0, abs(z))\n"
        "j = s.bessel_j_grad_v(v, z)\ni = s.bessel_i_grad_v(z=z, v=v)\n"
        "inputs = (v, z)\noutputs = (real(j), imag(j), real(i), imag(i), "
        "s.bessel_y_grad_v(v, x), s.bessel_k_grad_v(v, x), s.airy_grad_x(z))\n"
    )
    source = ex.emit(query, "logdensity", dtype=precision)
    jax, jnp, _ = ex._jax()
    evaluate = jax.jit(ex.call_with_status(source))
    dtype = np.float32 if precision == "f32" else np.float64

    # DLMF 10.15 and 10.38 at zero order. Other orders use mpmath.diff
    # (60 digits), before continuation through arg(z) = +π.
    cases = [
        (0, 40, np.pi/2*special.y0(40), -np.pi/2*special.j0(40), -special.k0(40), 0),
        (50, 30, -2.292627851628866e-8, -418714.24092022564,
         -0.00018838289832938676, 75.01866534717898),
        (64, 100, 0.0718761982476937, -0.034601711299149334,
         -1.4213104598937795e33, 1.0767674283890386e-36),
    ]
    if precision == "f64":
        cases.append((.5, 100, -0.1077326549913698, 0.06325980127988879,
                      -5.389100207187728e39, 2.319670693091453e-47))
    for v, z, j, y, i, k in cases:
        got = ex.expect_valid(evaluate(jnp.asarray(v, dtype), jnp.asarray(z, dtype)))
        expected = [j, 0., i, 0., y, k, special.airy(z)[1]]
        np.testing.assert_allclose(got, np.asarray(expected, dtype), rtol=tol, atol=0)
    # At a negative integer order the phase is real, but its slope is imaginary.
    got = ex.expect_valid(evaluate(jnp.asarray(-2., dtype), jnp.asarray(-1.3, dtype)))
    np.testing.assert_allclose(got[:4], [-3.3125890668134863, np.pi*special.jv(2, 1.3),
                                       -1.363527448421627, np.pi*special.iv(2, 1.3)], rtol=tol)
    assert got[-1] == pytest.approx(special.airy(-1.3)[1], rel=tol)
    at_zero = ex.expect_valid(evaluate(jnp.asarray(2., dtype), jnp.asarray(0., dtype)))
    np.testing.assert_array_equal(at_zero[:4], np.zeros(4))
    assert at_zero[-1] == pytest.approx(special.airy(0.)[1], rel=tol)


@pytest.mark.stablehlo_only
@pytest.mark.parametrize("precision,tol", [("f32", 1e-4), ("f64", 2e-10)])
def test_special_function_shape_derivatives(tmp_path, precision, tol):
    _gate_engine("stablehlo")
    query = tmp_path / "shapes.flatppl"
    query.write_text(
        's = standard_module("special-functions", "0.1")\n'
        "a = external(posreals)\nb = external(posreals)\nx = external(nonnegreals)\n"
        "p = external(unitinterval)\ninputs = (a, b, x, p)\n"
        "outputs = (s.gammainc_grad_a(a, x), s.betainc_grad_a(a, b, p), "
        "s.betainc_grad_b(x=p, b=b, a=a), s.erfcx_grad_x(x))\n"
    )
    source = ex.emit(query, "logdensity", dtype=precision)
    jax, jnp, _ = ex._jax()
    evaluate = jax.jit(ex.call_with_status(source))
    dtype = np.float32 if precision == "f32" else np.float64

    def slopes(*point):
        result = evaluate(*(jnp.asarray(t, dtype) for t in point))
        return np.asarray(ex.expect_valid(result))

    # I_p(a,1) = p^a and I_p(1,b) = 1 - (1-p)^b.
    p = .25
    np.testing.assert_allclose(slopes(1, 1, 1, p), [
        -special.exp1(1) - np.euler_gamma / np.e, p*np.log(p), -(1-p)*np.log1p(-p),
        2*special.erfcx(1) - 2/np.sqrt(np.pi),
    ], rtol=tol)
    np.testing.assert_allclose(slopes(2, 3, 0, 0), [0, 0, 0, -2/np.sqrt(np.pi)], rtol=tol)
    np.testing.assert_array_equal(slopes(2, 3, np.inf, 1)[:3], np.zeros(3))
    # mpmath.diff, 60 digits. The small second slope needs a relative check.
    np.testing.assert_allclose(slopes(1e-20, 2, 1., .1)[1:3],
                               [-1.4025850929940456, 5.474918116567916e-21], rtol=tol)
    assert slopes(.5, 1, 1.01, .5)[0] == pytest.approx(-.385782064451132, rel=tol)
    assert slopes(2, 3, 50, .5)[3] == pytest.approx(-.00022554056313532387, rel=tol)
    if precision == "f64":
        np.testing.assert_allclose(slopes(750, .2, 750, .998)[1:3],
                                   [-7.027329511121969e-5, .15372803062198056], rtol=tol)
        np.testing.assert_allclose(slopes(15, 2, 1e-17, .1)[0], -3.2030114632656225e-266, rtol=tol)


@pytest.mark.stablehlo_only
def test_source_gradient_of_special_functions(tmp_path):
    from flatppl_testsuite.unified.runners import gradient_source as ad

    _gate_engine("stablehlo-source")
    # At v=0 the derivative of imag(I_v(-z)) is π I_0(z). Keeping the
    # derivative of the phase is essential even when the value is real.
    source = ad.derivative(tmp_path, (
        's = standard_module("special-functions", "0.1")\n'
        "v = external(reals)\na = external(posreals)\nb = external(posreals)\n"
        "x = external(reals)\ninputs = (v, a, b, x)\n"
        "outputs = real(s.bessel_j(v, -1.3)) + imag(s.bessel_i(v, -1.3)) "
        "+ s.bessel_y(v, 1.3) + s.bessel_k(v, 1.3) + s.gammainc(a, 1.) "
        "+ s.betainc(a, b, .25) + s.erfcx(x) + s.airy(x)\n"
    ), "gradient", ["v", "a", "b", "x"])
    _, dv, da, db, dx = ad.execute(source, [0., 1., 1., 0.])
    np.testing.assert_allclose([dv, da, db, dx], [
        np.pi * ((special.y0(1.3) - special.j0(1.3))/2 + special.i0(1.3)),
        .25*np.log(.25) - special.exp1(1) - np.euler_gamma / np.e,
        -.75*np.log(.75), special.airy(0.)[1] - 2/np.sqrt(np.pi),
    ], rtol=2e-10)


@pytest.mark.stablehlo_only
def test_bessel_order_derivative_broadcast_across_methods(tmp_path):
    _gate_engine("stablehlo")
    query = tmp_path / "orders.flatppl"
    query.write_text(
        's = standard_module("special-functions", "0.1")\n'
        "x = external(cartpow(reals, 2))\ninputs = x\n"
        "outputs = real.(s.bessel_j_grad_v.(0.5, x))\n"
    )
    source = ex.emit(query, "logdensity", dtype="f64")
    jax, jnp, _ = ex._jax()
    # The second lane uses the large-argument expansion. Its frequency
    # must stay out of the first lane's quadrature budget.
    x = jnp.asarray([-12., -10000.])
    (slopes,) = ex.expect_valid(jax.jit(ex.call_with_status(source))(x))
    np.testing.assert_allclose(slopes, -np.pi*special.jv(.5, -np.asarray(x)), rtol=2e-10)
