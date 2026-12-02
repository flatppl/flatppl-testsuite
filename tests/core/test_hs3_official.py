"""Run the pinned official HS3 fixtures against freshly converted FlatPPL."""

import hashlib
import json
import math
import os
import re
from importlib.util import find_spec
from pathlib import Path

import pytest

from flatppl_testsuite.config import CONFIG
from flatppl_testsuite.formats.hs3.importer import (
    SkipUnimplemented,
    _parse_joint,
    assemble,
    binding_is_prenormalized,
    convert,
)
from flatppl_testsuite.scoring.compare import compare_vectors
from flatppl_testsuite.suites.hs3_import import _names_in_source, score_points
from flatppl_testsuite.unified import detjs_exec

_CORPUS = Path(__file__).resolve().parents[2] / "corpora" / "hs3" / "official"
_MANIFEST = json.loads((_CORPUS / "manifest.json").read_text())
_GAPS = json.loads((_CORPUS / "gaps.json").read_text())
_INDEPENDENT = {
    "rf103_interprfuncs",
    "rf301_composition",
    "rf302_utilfuncs",
    "rf309_ndimplot",
    "rf703_effpdfprod",
}
_NUMERICAL = _INDEPENDENT | {
    "rf207_comptools",
    "rf303_conditional",
    "rf305_condcorrprod",
}


class KnownGap(Exception):
    """The observed failure matches the recorded unsupported behavior."""


class PublishedScanMismatch(AssertionError):
    """The score passes the independent oracle but differs from the frozen scan."""


def _checks():
    for fixture in _MANIFEST["fixtures"]:
        folder = _CORPUS / fixture["path"]
        expected = json.loads((folder / "expected.json").read_text())
        for check in expected["checks"]:
            label = f"{fixture['test_id']}/{check['id']}"
            gap = _GAPS.get(label)
            numerical = (
                check["kind"] == "twice_delta_nll_scan"
                and fixture["test_id"] in _NUMERICAL
            )
            marks = [pytest.mark.stablehlo_only] if numerical else []
            if gap:
                failure = KnownGap if "diagnostic" in gap else PublishedScanMismatch
                marks.append(
                    pytest.mark.xfail(
                        reason=gap["reason"], raises=failure, strict=True
                    )
                )
            yield pytest.param(
                fixture, folder, check, numerical, gap, id=label, marks=marks
            )


def _scoreable_source(source, document, check):
    target = check["target"]
    pdf, data = target["pdf"], target["data"]
    dataset = next(d for d in document["data"] if d["name"] == data)
    axes = [a["name"] for a in dataset["axes"]]
    ranges = {
        a["name"]: (a.get("min", -math.inf), a.get("max", math.inf))
        for a in dataset["axes"]
    }
    # The legacy assembler can normalize the individual factors of a flat
    # joint. A conditional factor already has a record variate, so use the
    # entire observation table instead of passing one scalar column to it.
    conditional = {
        match.group(1)
        for match in re.finditer(
            r"(?m)^% HS3 conditional dist[^\n]*\n(\w+)\s*=", source
        )
    }
    joint = _parse_joint(source, pdf)
    if len(axes) == 1 or (
        joint and not any(child in conditional for _, child in joint)
    ):
        model, likelihood = assemble(
            source,
            pdf,
            data,
            axes[0],
            set(axes),
            binding_is_prenormalized(source, pdf),
            axis_ranges=ranges,
        )
    else:
        model = (
            source
            + f"\n__official_L__ = likelihoodof(iid({pdf}, lengthof({data})), {data})\n"
        )
        likelihood = "__official_L__"
    return model, likelihood, set(axes)


def _require_engine(engine, available):
    if available:
        return
    reason = f"official HS3 checks require the FlatPPL converter and {engine} scorer"
    if engine in os.environ.get("FLATPPL_REQUIRE_ENGINES", "").split(","):
        pytest.fail(reason)
    pytest.skip(reason)


def _scan_reference(check, axes, source):
    # RooFit records its full workspace point, which can include axes used
    # only in other PDFs. FlatPPL requires each theta field to name a binding.
    bindings = set(re.findall(r"(?m)^(\w+)\s*=", source))
    reference = {
        name: value
        for name, value in check["reference_point"].items()
        if name in bindings and name not in axes
    }
    names = check["scan_parameters"]
    assert set(names) <= set(reference), (
        f"scanned parameters absent from converted model: {set(names) - set(reference)}"
    )
    points = [dict(zip(names, point, strict=True)) for point in check["scan_points"]]
    return reference, points


def _run_check(folder, fixture, check, numerical, independent, tmp_path):
    source_path = folder / "hs3.json"
    if check["kind"] == "static_integrity":
        raw = source_path.read_bytes()
        canonical = json.dumps(
            json.loads(raw), sort_keys=True, separators=(",", ":")
        ).encode()
        assert hashlib.sha256(raw).hexdigest() == fixture["hashes"]["sha256"]
        assert (
            hashlib.sha256(canonical).hexdigest()
            == fixture["hashes"]["canonical_sha256"]
        )
        return

    if not numerical:
        available = CONFIG.flatppl_bin.is_file()
        if check["kind"] != "structure_import":
            available = available and detjs_exec.engine_available()
        _require_engine("det-js", available)
    source = convert(source_path)
    if check["kind"] == "structure_import":
        names = _names_in_source(source)
        missing = {
            kind: sorted(set(labels).difference(names))
            for kind, labels in check["target"].items()
        }
        assert not any(missing.values()), f"missing named bindings: {missing}"
        return

    assert check["kind"] == "twice_delta_nll_scan", check["kind"]
    document = json.loads(source_path.read_text())
    model, likelihood, axes = _scoreable_source(source, document, check)
    reference, scan_points = _scan_reference(check, axes, source)
    points = [{**reference, **point} for point in scan_points]
    query = tmp_path / "model.flatppl"
    if numerical:
        actual = _score_numerically(
            query, model, likelihood, check, reference, points, independent
        )
    else:
        query.write_text(model)
        actual = score_points(
            query,
            {"binding": likelihood, "reference_point": reference, "points": points},
            log_density=detjs_exec.log_density_at,
        )
    assert all(map(math.isfinite, actual)), f"nonfinite scan: {actual}"
    if independent:
        expected = _independent_scan(fixture["test_id"], document, check)
        # A scan subtracts two normalizers and multiplies each log mass by
        # twice the event count. For 2,000 events at rtol 1e-10, first-order
        # propagation is 8e-7. Include float64 rounding and SciPy quadrature.
        compare_vectors(actual, expected, {"atol": 1e-6, "rtol": 0.0})
    try:
        compare_vectors(actual, check["expected"], check["tolerance"])
    except AssertionError as error:
        if independent:
            raise PublishedScanMismatch(str(error)) from error
        raise


@pytest.mark.parametrize("fixture,folder,check,numerical,gap", list(_checks()))
def test_official_hs3_check(fixture, folder, check, numerical, gap, tmp_path):
    if numerical:
        available = find_spec("enzyme_ad") and find_spec("jax")
        if available:
            from flatppl_testsuite.unified import stablehlo_exec

            available = stablehlo_exec.binary_supports_stablehlo()
        _require_engine("stablehlo", available)
    diagnostic = gap.get("diagnostic") if gap else None
    independent = numerical and fixture["test_id"] in _INDEPENDENT
    try:
        _run_check(folder, fixture, check, numerical, independent, tmp_path)
    except (RuntimeError, SkipUnimplemented) as error:
        detail = getattr(error, "detail", None) or str(error)
        if diagnostic and diagnostic in detail:
            raise KnownGap(detail) from error
        raise


def _score_numerically(query, model, likelihood, check, reference, points, independent):
    from flatppl_testsuite.unified import stablehlo_exec

    scanned = check["scan_parameters"]
    inputs = [f"__hs3_scan_{i}__" for i in range(len(scanned))]
    input_parameters = dict(zip(scanned, inputs, strict=True))
    fields = ", ".join(
        f"{name} = {input_parameters.get(name, str(value))}"
        for name, value in reference.items()
    )
    declarations = "\n".join(f"{name} = elementof(reals)" for name in inputs)
    query.write_text(
        f"{model}\n{declarations}\n__hs3_lp__ = logdensityof({likelihood}, record({fields}))\n"
        f"inputs = ({', '.join(inputs)})\noutputs = (__hs3_lp__)\n"
    )
    hlo = stablehlo_exec.emit(
        query,
        "logdensity",
        dtype="f64",
        target="cpu",
        restrict_enzyme_compatible=False,
        numerical_integrals=True,
        integration_rtol=1e-10 if independent else None,
        integration_atol=1e-14 if independent else None,
    )
    base = float(stablehlo_exec.value(hlo, [reference[name] for name in scanned]))
    return [
        2 * (base - float(stablehlo_exec.value(hlo, [point[name] for name in scanned])))
        for point in points
    ]


def _independent_scan(case, document, check):
    """Integrate the raw HS3 shapes with QUADPACK, without converter output."""
    from scipy.integrate import quad
    from scipy.special import ndtr

    data = next(d for d in document["data"] if d["name"] == check["target"]["data"])
    axes = {a["name"]: a for a in data["axes"]}
    columns = dict(zip(axes, zip(*data["entries"], strict=True), strict=True))
    count = len(data["entries"])
    reference = check["reference_point"]
    parameter, = check["scan_parameters"]

    def integral(shape, axis, splits=()):
        return quad(
            shape, axes[axis]["min"], axes[axis]["max"],
            points=splits, epsabs=1e-12, epsrel=1e-12,
        )[0]

    def nll(point):
        if case == "rf103_interprfuncs":
            # genpdf's abs(x) and sqrt(abs(x*alpha + 0.1)) have different cusps.
            def shape(x):
                return 1.0 + 0.1 * abs(x) + math.sin(math.sqrt(abs(x * point + 0.1)))

            splits = [0.0, -0.1 / point] if point else [0.0]
            mass = integral(shape, "x", splits)
            return count * math.log(mass) - math.fsum(
                math.log(shape(x)) for x in columns["x"]
            )
        if case == "rf703_effpdfprod":
            # modelEff combines exp(tau*t) with the efficiency from eff.
            def efficiency_shape(t):
                return 0.5 * (math.erf((t - 1.0) / 0.5) + 1.0) * math.exp(point * t)

            mass = integral(efficiency_shape, "t")
            return count * math.log(mass) - math.fsum(
                math.log(efficiency_shape(t)) for t in columns["t"]
            )

        assert case in {"rf301_composition", "rf302_utilfuncs", "rf309_ndimplot"}
        sigma, slope = reference["sigma"], reference["a1"]

        def mean(y):
            # fy for rf301 and fy_2 for rf302 are affine polynomials.
            if case == "rf309_ndimplot":
                return point - slope * math.sqrt(10.0 * abs(y))
            return point + slope * y

        def mass_in_x(y):
            mu = mean(y)
            lo = (axes["x"]["min"] - mu) / sigma
            hi = (axes["x"]["max"] - mu) / sigma
            return float(ndtr(hi) - ndtr(lo))

        # Normal x masses are analytic on the observation interval. Integrate
        # out y to normalize jointly. rf309's independent z density cancels.
        mass = integral(mass_in_x, "y", (0.0,))
        return count * math.log(mass) + 0.5 * math.fsum(
            ((x - mean(y)) / sigma) ** 2
            for x, y in zip(columns["x"], columns["y"], strict=True)
        )

    base = nll(reference[parameter])
    return [2.0 * (nll(point) - base) for (point,) in check["scan_points"]]


def test_official_hs3_inventory():
    fixtures = _MANIFEST["fixtures"]
    assert len(fixtures) == 19
    assert sum(len(f["checks"]) for f in fixtures) == 56
    labels = set()
    for fixture in fixtures:
        folder = _CORPUS / fixture["path"]
        body = json.loads((folder / "expected.json").read_text())
        assert body["test_id"] == fixture["test_id"]
        assert [c["kind"] for c in body["checks"]] == fixture["checks"]
        assert (
            json.loads((folder / "hs3.json").read_text())["metadata"]["hs3_version"]
            == "0.2"
        )
        labels.update(f"{fixture['test_id']}/{c['id']}" for c in body["checks"])
    assert set(_GAPS) <= labels
