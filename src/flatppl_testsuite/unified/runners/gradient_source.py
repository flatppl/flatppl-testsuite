"""Runner: test_type=gradient, engine=stablehlo-source.

The `stablehlo` gradient runner differentiates the emitted module with Enzyme.
This runner checks the source transform instead: `flatppl autodiff` writes a
FlatPPL derivative query, and `flatppl stablehlo --dtype f64` emits it with no
Enzyme pass. It reuses the frozen `expected_grad`, `grad_params`, `points` and
`grad_atol`/`grad_rtol` of the unit.

Gradient mode returns `(value, d_1, ..., d_n)` in `grad_params` order. Jvp mode
takes one tangent argument per selected input after the ABI arguments and
returns `(value, tangent)`. The tangent is checked against `expected_grad . v`
for a fixed direction `v`, so jvp needs no frozen numbers of its own.

A `simplex_inputs` gradient is defined only on the tangent space. Both the
gradient and `expected_grad` are projected there, and the jvp direction has its
mean removed, since a constant direction leaves the simplex.

A refusal of either verb is a failure with its stderr, never a skip.

`size_counts` serves the size checks in `tests/test_source_sizes.py`. It
scales the named lengths and counts StableHLO ops. An integer binding is
multiplied, and each data axis of that length is repeated. An array literal is
repeated.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np

from flatppl_testsuite.scoring.result import CheckResult, NUMERIC_MISMATCH, UNSCOREABLE
from flatppl_testsuite.unified import stablehlo_exec as ex
from flatppl_testsuite.unified.loader import TestSpec

MODES = ("gradient", "jvp")


class Refused(RuntimeError):
    """`flatppl autodiff` or `flatppl stablehlo` exited nonzero."""


def _run(cmd: list, cwd: Path) -> str:
    proc = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, cwd=cwd)
    if proc.returncode != 0:
        raise Refused(f"`flatppl {cmd[1]}` exited {proc.returncode}: "
                      f"{proc.stderr.strip() or proc.stdout.strip()}")
    return proc.stdout


def source_text(dir: Path, model_name: str) -> str:
    """Model and query in one module, as `stablehlo_exec.emit_concat` joins them."""
    text = (dir / model_name).read_text()
    query = dir / "query.flatppl"
    if query.exists():
        text = text.rstrip() + "\n" + query.read_text().lstrip()
    return text


def derivative(dir: Path, text: str, mode: str, wrt: list[str],
               target: str | None = None) -> str:
    """StableHLO text of the `mode` derivative, entry renamed to `@main`.

    Temporary files go inside `dir`, since `load_data` paths resolve against
    the model file."""
    with tempfile.NamedTemporaryFile("w", suffix=".flatppl", prefix=".source-ad-",
                                     dir=dir, delete=False) as f:
        f.write(text)
        query = Path(f.name)
    derived = query.with_suffix(f".{mode}.flatppl")
    try:
        binary = ex.flatppl_bin()
        _run([binary, "autodiff", query, "--mode", mode, "-o", derived]
             + [arg for name in wrt for arg in ("--wrt", name)], dir)
        hlo = _run([binary, "stablehlo", derived, "--dtype", "f64",
                    "--restrict-enzyme-compatible=false"]
                   + (["--target", target] if target else []), dir)
    finally:
        query.unlink(missing_ok=True)
        derived.unlink(missing_ok=True)
    return re.sub(r"@(logdensity|sample)\b", "@main", hlo)


@lru_cache(maxsize=64)
def _jitted(src: str):
    jax, _, _ = ex._jax()
    return jax.jit(ex.call_with_status(src))


def execute(src: str, args: list) -> list[np.ndarray]:
    _, jnp, _ = ex._jax()
    results = ex.expect_valid(_jitted(src)(*ex._arguments(jnp, src, args)))
    return [np.asarray(r, dtype=float) for r in results]


def direction(value, k: int, simplex: bool) -> np.ndarray:
    """Tangent for the k-th selected input: 0.3 + 0.1k in every element.

    A constant direction is normal to a simplex, so a simplex input gets a
    zero-sum direction along its last axis instead."""
    shape = np.shape(value)
    c = 0.3 + 0.1 * k
    if not simplex:
        return np.full(shape, c)
    ramp = np.arange(shape[-1], dtype=float)
    return np.broadcast_to(c * (ramp - ramp.mean()), shape).copy()


def jvp_bound(grads: list, dirs: list, atol: float, rtol: float) -> float:
    """The tangent error that per-element `atol + rtol*|g|` gradient errors allow."""
    return float(sum(np.sum(np.abs(v) * (atol + rtol * np.abs(g)))
                     for g, v in zip(grads, dirs)))


def _abi_args(inputs: list[str], point: dict, sources: dict) -> list:
    """ABI order; a load_data input absent from the point expands to its columns."""
    args: list = []
    for name in inputs:
        if name in point:
            args.append(point[name])
        else:
            args.extend(ex.data_columns(sources[name]))
    return args


# --- size check -------------------------------------------------------------

_OP = re.compile(r"(?<![#!\w])\"?stablehlo\.([a-z_]+)")


def op_count(hlo: str) -> int:
    return len(_OP.findall(hlo))


def _repeat_axis(x, n: int, scale: int):
    """Repeat every list of length `n` `scale` times, outermost match first."""
    if isinstance(x, list):
        if len(x) == n:
            return x * scale
        return [_repeat_axis(v, n, scale) for v in x]
    if isinstance(x, dict):
        return {k: _repeat_axis(v, n, scale) for k, v in x.items()}
    return x


def _literal_end(text: str, start: int) -> int:
    """Index just past the bracket that closes the one at `start`."""
    depth = 0
    for i in range(start, len(text)):
        depth += {"[": 1, "]": -1}.get(text[i], 0)
        if depth == 0:
            return i + 1
    raise ValueError("unbalanced array literal")


def scale_text(text: str, param: str, scale: int) -> tuple[str, int | None]:
    """Scale binding `param`. Returns the text and the old length if it was an integer."""
    m = re.search(rf"^({re.escape(param)}\s*=\s*)(\d+)\s*$", text, re.M)
    if m:
        old = int(m[2])
        return text[:m.start(2)] + str(old * scale) + text[m.end(2):], old
    m = re.search(rf"^{re.escape(param)}\s*=\s*\[", text, re.M)
    if m is None:
        raise ValueError(f"size_check: `{param}` is neither an integer nor an array literal")
    open_at = m.end() - 1
    close_at = _literal_end(text, open_at)
    body = text[open_at + 1:close_at - 1].strip().rstrip(",")
    return text[:open_at] + "[" + ", ".join([body] * scale) + "]" + text[close_at:], None


def scaled_unit(dir: Path, model_name: str, params: list[str], scale: int, into: Path) -> Path:
    """A copy of `dir` under `into` with `params` scaled; returns the copy."""
    copy = into / dir.name
    shutil.copytree(dir, copy)
    for entry in dir.parent.iterdir():
        if entry.name.startswith("_"):
            (into / entry.name).symlink_to(entry)
    model = copy / model_name
    text = model.read_text()
    lengths = []
    for param in params:
        text, old = scale_text(text, param, scale)
        if old is not None:
            lengths.append(old)
    model.write_text(text)
    for path in set(ex.load_data_bindings(copy, model_name=model_name).values()):
        if path.suffix != ".json":
            continue
        data = json.loads(path.read_text())
        for n in lengths:
            data = _repeat_axis(data, n, scale)
        path.write_text(json.dumps(data))
    return copy


def size_counts(dir: Path, model_name: str, wrt: list[str], params: list[str],
                scales: list[int], mode: str, target: str | None) -> list[int]:
    """The op count of the `mode` derivative at each scale of `params`."""
    counts = []
    for scale in scales:
        with tempfile.TemporaryDirectory(prefix="flatppl-size-") as tmp:
            unit = dir if scale == 1 else scaled_unit(dir, model_name, params, scale, Path(tmp))
            counts.append(op_count(derivative(unit, source_text(unit, model_name), mode, wrt, target)))
    return counts


# --- runner -----------------------------------------------------------------

def run(spec: TestSpec, dir: Path) -> list[CheckResult]:
    tid = dir.name
    body = spec.body
    model_name = body.get("model", "model.flatppl")
    inputs: list[str] = body["inputs"]
    wrt: list[str] = body.get("grad_params", inputs)
    if "expected_grad" not in body:
        return [CheckResult(tid, "gradient", "failed", UNSCOREABLE, "no expected_grad")]
    return _value_results(tid, dir, body, model_name, inputs, wrt, body["expected_grad"])


def _value_results(tid, dir, body, model_name, inputs, wrt, expected_grad) -> list[CheckResult]:
    points: list[dict] = body["points"]
    tol = body.get("tolerance", {})
    atol = tol.get("grad_atol", 1e-3)
    rtol = tol.get("grad_rtol", 0.0)
    simplex = set(body.get("simplex_inputs", []))
    if len(expected_grad) != len(points):
        return [CheckResult(tid, "gradient", "failed", UNSCOREABLE,
                            f"{len(points)} points but {len(expected_grad)} expected_grad")]

    text = source_text(dir, model_name)
    sources = ex.load_data_bindings(dir, model_name=model_name)
    results: list[CheckResult] = []
    for mode in MODES:
        try:
            src = derivative(dir, text, mode, wrt)
        except Refused as e:
            results.append(CheckResult(tid, mode, "failed", UNSCOREABLE, str(e)))
            continue
        for i, (pt, want) in enumerate(zip(points, expected_grad)):
            args = _abi_args(inputs, pt, sources)
            wants = [np.asarray(want[p], dtype=float) for p in wrt]
            if mode == "jvp":
                dirs = [direction(pt[p], k, p in simplex) for k, p in enumerate(wrt)]
                args = args + [v.tolist() for v in dirs]
            try:
                out = execute(src, args)
            except Exception as e:
                results.append(CheckResult(tid, f"{mode}[{i}]", "failed", UNSCOREABLE,
                                           f"point {pt}: execution failed: {e}"))
                continue
            if mode == "gradient":
                results.extend(_check_gradient(tid, i, pt, wrt, out, wants, simplex, atol, rtol))
            else:
                results.append(_check_jvp(tid, i, pt, out, wants, dirs, atol, rtol))
    return results


def _check_gradient(tid, i, pt, wrt, out, wants, simplex, atol, rtol) -> list[CheckResult]:
    if len(out) != 1 + len(wrt):
        return [CheckResult(tid, f"gradient[{i}]", "failed", UNSCOREABLE,
                            f"{len(out)} outputs, expected value plus {len(wrt)} derivatives")]
    results = []
    for param, got, w in zip(wrt, out[1:], wants):
        if param in simplex:
            # Only the tangent component is defined on a simplex.
            got = got - np.mean(got, axis=-1, keepdims=True)
            w = w - np.mean(w, axis=-1, keepdims=True)
        same = got.shape == w.shape
        delta = np.abs(got - w) if same else np.array(np.inf)
        ok = bool(same and np.all(np.isfinite(got)) and np.all(delta <= atol + rtol * np.abs(w)))
        results.append(CheckResult(
            tid, f"gradient[{i}].{param}", "passed" if ok else "failed",
            "" if ok else NUMERIC_MISMATCH,
            "" if ok else f"point {pt}: got {got.tolist()!r}, want {w.tolist()!r} "
                          f"(worst |Δ|={float(np.max(delta)):.3g}, atol {atol}, rtol {rtol})",
        ))
    return results


def _check_jvp(tid, i, pt, out, wants, dirs, atol, rtol) -> CheckResult:
    if len(out) != 2:
        return CheckResult(tid, f"jvp[{i}]", "failed", UNSCOREABLE,
                           f"{len(out)} outputs, expected value and tangent")
    got = float(out[1])
    want = float(sum(np.sum(w * v) for w, v in zip(wants, dirs)))
    bound = jvp_bound(wants, dirs, atol, rtol)
    ok = bool(np.isfinite(got) and abs(got - want) <= bound)
    return CheckResult(
        tid, f"jvp[{i}]", "passed" if ok else "failed",
        "" if ok else NUMERIC_MISMATCH,
        "" if ok else f"point {pt}: got {got!r}, want {want!r} "
                      f"(|Δ|={abs(got - want):.3g}, bound {bound:.3g})",
    )
