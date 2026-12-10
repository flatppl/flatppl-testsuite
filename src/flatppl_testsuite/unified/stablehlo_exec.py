#!/usr/bin/env python3
"""Execute emitted StableHLO under Enzyme-JAX.

``enzyme_ad.jax.hlo_call(*args, source=<stablehlo text>)`` imports a StableHLO
module (entry ``@main``) as a jit-able + differentiable JAX callable. This
module is the *only* place the gate touches the executor; everything else
compares its output to the independent scipy oracle.

Facts about the wheel that drive the API here:

* the call MUST run under ``jax.jit`` (Enzyme raises "must be JIT'ed"
  otherwise), so both value and gradient are wrapped in ``jax.jit``;
* the emitter names the entry ``@logdensity`` / ``@sample``, but ``hlo_call``
  binds ``@main`` — so we rename the entry symbol before handing the text over.
* ``@sample`` is a THREADED-KEY pure function (spec §07's `rand(m, rstate) ->
  (value, new_rstate)` contract): it takes a leading ``%key: tensor<2xui64>``
  and returns ``(value, new_key)``. A ``tensor<2xui64>`` argument silently
  truncates to ``uint32`` unless ``jax.config.update("jax_enable_x64", True)``
  runs BEFORE the key array is constructed — ``hlo_call`` then asserts on the
  dtype mismatch. Reproducibility (same key -> same draw) replaces the old
  ABI's reliance on XLA's per-call stateless nondeterminism.

Everything is single-precision (``tensor<f32>``): the emitted modules are f32,
so oracle comparisons use an f32-appropriate tolerance. The key itself is
``uint64`` regardless (dtype-independent, per the emitter's `MlirTy::Key`).
"""
from __future__ import annotations

import os
import re
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np


def flatppl_bin() -> Path:
    """The `flatppl` binary to emit with. Must be built with the `stablehlo`
    feature (the subcommand is feature-gated). Taken from FLATPPL_BIN, else the
    setup-installed `.pixi-bin/bin/flatppl` (which will NOT have the subcommand
    unless the pinned rev carries it — hence the explicit env var)."""
    env = os.environ.get("FLATPPL_BIN")
    if env:
        return Path(env)
    # This file lives at <repo>/src/flatppl_testsuite/unified/stablehlo_exec.py,
    # so the repo root is parents[3] (parents[2] is `src`). Getting this wrong
    # silently breaks the `.pixi-bin` fallback → binary_supports_stablehlo()
    # returns False → the whole unified suite skips when FLATPPL_BIN is unset.
    repo = Path(__file__).resolve().parents[3]
    return repo / ".pixi-bin" / "bin" / "flatppl"


class EmitRefused(RuntimeError):
    """`flatppl stablehlo` refused to emit (exit 3) — a determiniser/emitter
    legalisation refusal, surfaced verbatim."""


def emit(
    model_path: Path, mode: str, *, dtype: str | None = None,
    target: str | None = None,
    restrict_enzyme_compatible: bool = True,
    numerical_integrals: bool = False,
    integration_rtol: float | None = None,
    integration_atol: float | None = None,
) -> str:
    """Emit StableHLO text for ``model_path`` in ``mode`` (logdensity|sample),
    with the entry symbol renamed to ``@main`` for ``hlo_call``."""
    proc = subprocess.run(
        [str(flatppl_bin()), "stablehlo", str(model_path), "--mode", mode]
        + (["--dtype", dtype] if dtype is not None else [])
        + (["--target", target] if target is not None else [])
        + ([] if restrict_enzyme_compatible else ["--restrict-enzyme-compatible=false"])
        + (["--numerical-integrals"] if numerical_integrals else [])
        + (["--integration-rtol", str(integration_rtol)] if integration_rtol is not None else [])
        + (["--integration-atol", str(integration_atol)] if integration_atol is not None else []),
        capture_output=True, text=True,
    )
    if proc.returncode == 3:
        raise EmitRefused(proc.stderr.strip() or proc.stdout.strip())
    if proc.returncode != 0:
        raise RuntimeError(
            f"flatppl stablehlo exited {proc.returncode} for {model_path} "
            f"({mode}):\n{proc.stderr}"
        )
    text = proc.stdout
    return re.sub(r"@(logdensity|sample)\b", "@main", text)


def emit_concat(
    dir: Path,
    mode: str,
    query_name: str = "query.flatppl",
    model_name: str = "model.flatppl",
    *, dtype: str | None = None, restrict_enzyme_compatible: bool = True,
    numerical_integrals: bool = False,
) -> str:
    """Emit ``model_name`` + ``query_name`` concatenated into one module.

    ``model_name`` is a parameter because the fragment and bayesian_inference
    corpora name the model after the test id (`superpose.flatppl`), not
    `model.flatppl` — so a StableHLO row can be added to those dirs against
    the file the det-js case already scores, with no second copy of the model
    to drift.

    The combined temporary module is written INSIDE ``dir`` because the CLI
    resolves relative `load_data("x.csv", ...)` sources against the model
    file's own location — a temp file in the system temp dir would break
    every load_data fixture at emit time."""
    model = (dir / model_name).read_text()
    query = (dir / query_name).read_text()
    src_text = model.rstrip() + "\n" + query.lstrip()
    with tempfile.NamedTemporaryFile(
        "w", suffix=".flatppl", prefix=".concat-", dir=dir, delete=False
    ) as f:
        f.write(src_text)
        tmp = Path(f.name)
    try:
        return emit(tmp, mode, dtype=dtype, restrict_enzyme_compatible=restrict_enzyme_compatible,
                    numerical_integrals=numerical_integrals)
    finally:
        tmp.unlink(missing_ok=True)


def load_data_bindings(dir: Path, model_name: str = "model.flatppl") -> dict[str, Path]:
    """``name -> source path`` for the `load_data` bindings of a fixture
    (textual scan; corpus fixtures use literal relative sources). The emitter
    never opens the source (§13: shape from the declared valueset) — the
    harness loads it and feeds it as the runtime argument."""
    src = "".join((dir / f).read_text() for f in (model_name, "query.flatppl"))
    return {m[1]: dir / m[2]
            for m in re.finditer(r'^\s*(\w+)\s*=\s*load_data\(\s*"([^"]+)"', src, re.M)}


def data_columns(path: Path) -> list[list]:
    """A data file's columns, in source order — the feed order, since a table
    input destructures into one tensor arg per column in declared order and
    fixtures declare their columns in source order. JSON struct-of-arrays
    (vector cells allowed) or header-row CSV (scalar cells)."""
    if path.suffix == ".json":
        import json

        return list(json.loads(path.read_text()).values())
    import polars as pl

    df = pl.read_csv(path)
    return [df[c].to_list() for c in df.columns]


# --- JAX/Enzyme plumbing (imported lazily so the module is importable, and the
# gate's manifest/oracle are usable, in an env without jax/enzyme). ---
def _jax():
    import jax
    import jax.numpy as jnp
    from enzyme_ad.jax import hlo_call

    # MUST happen before any tensor<2xui64> key array is constructed, else it
    # silently truncates to uint32 and hlo_call asserts on the dtype mismatch
    # (see the module docstring). Idempotent, so safe to call on every import.
    jax.config.update("jax_enable_x64", True)
    return jax, jnp, hlo_call


DEFAULT_SEED = 0

# §07 makes a random state opaque, and it comes from `rnginit(seed)` or a saved
# state. A THREE_FRY state is `[key, counter]`, so hand-written states that
# differ only in the counter word give overlapping streams. The helpers seed
# only through the engine's own `rnginit`.
_RNGINIT_QUERY = """flatppl_compat = "0.1"
seed = elementof(nonnegintegers)
state = rnginit(seed)
inputs = (seed)
outputs = (state)
"""


@lru_cache(maxsize=None)
def rng_state(seed: int = DEFAULT_SEED) -> np.ndarray:
    """The random state ``rnginit(seed)`` gives, as a ``uint64[2]`` array."""
    with tempfile.TemporaryDirectory() as tmp:
        query = Path(tmp) / "rnginit.flatppl"
        query.write_text(_RNGINIT_QUERY)
        src = emit(query, "logdensity", dtype="f64", restrict_enzyme_compatible=False)
    jax, jnp, _ = _jax()
    results, _ = jax.jit(call_with_status(src))(*_arguments(jnp, src, [int(seed)]))
    state = np.asarray(results[0], dtype=np.uint64)
    state.setflags(write=False)
    return state


@lru_cache(maxsize=64)
def _argument_dtypes(src: str) -> tuple:
    """Read the emitted ABI types; JSON number spelling cannot determine them."""
    from jax.interpreters import mlir
    from jaxlib.mlir import ir

    dtypes = {
        "i1": np.bool_, "i32": np.int32, "i64": np.int64,
        "ui64": np.uint64, "f32": np.float32, "f64": np.float64,
    }
    with mlir.make_ir_context():
        module = ir.Module.parse(src)
        for op in module.body:
            if op.operation.name == "func.func" and op.sym_name.value == "main":
                return tuple(
                    dtypes[str(ir.RankedTensorType(arg.type).element_type)]
                    for arg in op.regions[0].blocks[0].arguments
                )
    raise ValueError("emitted module has no @main function")


def _arguments(jnp, src: str, values: list) -> list:
    dtypes = _argument_dtypes(src)
    if len(values) != len(dtypes):
        raise ValueError(f"ABI expects {len(dtypes)} arguments, got {len(values)}")
    args = []
    for value, dtype in zip(values, dtypes):
        if np.issubdtype(dtype, np.integer):
            limits = np.iinfo(dtype)
            # Preserve Python integers: NumPy's inferred common type can round
            # a mixed-width uint64 key through float64 before validation.
            for scalar in np.asarray(value, dtype=object).flat:
                integral = isinstance(scalar, (int, np.integer))
                integral_float = (isinstance(scalar, (float, np.floating))
                                  and np.isfinite(scalar) and scalar == np.floor(scalar))
                if (isinstance(scalar, (bool, np.bool_))
                        or not (integral or integral_float)
                        or not limits.min <= int(scalar) <= limits.max):
                    raise ValueError(f"value cannot be represented by integer ABI type {np.dtype(dtype)}")
        elif dtype is np.bool_ and np.asarray(value).dtype.kind != "b":
            raise ValueError("Boolean ABI input requires Boolean values")
        args.append(jnp.asarray(np.asarray(value, dtype=dtype)))
    return args


@lru_cache(maxsize=64)
def _runtime_status_index(src: str) -> int | None:
    match = re.search(r"flatppl\.runtime_status\s*=\s*(\d+)\s*:\s*i64", src)
    return int(match[1]) if match else None


def split_runtime_status(src: str, result) -> tuple[tuple, Any]:
    """Split a raw `hlo_call` result of `src` into its authored results and the
    runtime status the module declares, or a zero status when it declares none."""
    _, jnp, _ = _jax()
    result = tuple(result)
    index = _runtime_status_index(src)
    if index is None:
        return result, jnp.zeros((), jnp.int32)
    return result[:index] + result[index + 1:], result[index]


def call_with_status(src: str):
    """`hlo_call` of `src` returning `(results, status)`, see `split_runtime_status`."""
    _, _, hlo_call = _jax()
    return lambda *args: split_runtime_status(src, hlo_call(*args, source=src))


def expect_valid(call_result):
    """The results of a `call_with_status` call that must report no runtime error."""
    results, status = call_result
    status = np.asarray(status)
    assert np.all(status == 0), f"runtime status {status}"
    return results


def _outputs(src: str, *args):
    _, jnp, hlo_call = _jax()
    result, status = split_runtime_status(src, hlo_call(*args, source=src))
    if _runtime_status_index(src) is None:
        return result
    from jax.experimental import checkify

    checkify.check(jnp.all(status != 1), "FlatPPL index out of range")
    checkify.check(jnp.all(status != 2), "FlatPPL integer conversion exceeds the target width")
    checkify.check(jnp.all(status != 3), "FlatPPL quantile probability must be in [0, 1]")
    checkify.check(jnp.all(status != 4), "FlatPPL linear solve requires a nonsingular matrix")
    checkify.check(jnp.all(status != 5), "FlatPPL uniform variate must be in [0, 1]")
    checkify.check(jnp.all(status != 6), "FlatPPL RNG seed is outside its valid range")
    checkify.check(jnp.all(status != 7), "FlatPPL categorical probabilities are not a valid law")
    checkify.check(jnp.all(status != 9),
                   "FlatPPL distribution parameter is outside its declared value set")
    checkify.check(jnp.all(status != 10), "FlatPPL numerical algorithm did not converge")
    checkify.check(jnp.all(status != 11), "FlatPPL eigenvalue extrema require a nonempty real spectrum")
    checkify.check(jnp.all(status != 12), "FlatPPL numeric function arguments are outside their declared domain")
    checkify.check(jnp.all((status >= 0) & (status <= 7) | (status >= 9) & (status <= 12)),
                   "Unknown FlatPPL runtime error")
    return result


def _jit_checked(src: str, function):
    jax, _, _ = _jax()
    if _runtime_status_index(src) is None:
        return jax.jit(function)
    from jax.experimental import checkify

    compiled = jax.jit(checkify.checkify(function))

    def checked(*args):
        error, result = compiled(*args)
        error.throw()
        return result

    return checked


@lru_cache(maxsize=64)
def _jitted_value(src: str):
    """Reuse the compiled module while points remain runtime arguments."""
    def f(*a):
        return _outputs(src, *a)[0]

    return _jit_checked(src, f)


def value(src: str, arg_values: list) -> float:
    """Execute ``@main`` at ``arg_values`` and return the scalar result."""
    _, jnp, _ = _jax()
    args = _arguments(jnp, src, arg_values)
    return float(_jitted_value(src)(*args))


@lru_cache(maxsize=64)
def _jitted_gradient(src: str, argnums: tuple):
    """The `jax.jit`-compiled gradient callable for ``src``, cached by source
    text and argnums — the same lever `_jitted_sample` below pulls, for the same
    reason.

    A gradient case scores one module at MANY points, so without this cache each
    point defines + traces + Enzyme-differentiates + XLA-compiles a fresh
    closure. Adjoint compilation is the expensive half: on
    `stablehlo-gradient/dissimilar_mixture` one compile dominates the whole
    case, so paying it per point multiplied the dir's runtime by its point
    count."""
    jax, _, _ = _jax()

    def f(*a):
        return _outputs(src, *a)[0].sum()

    return _jit_checked(src, jax.grad(f, argnums=argnums))


def gradient(src: str, arg_values: list, argnums: list[int]) -> list:
    """``jax.grad`` of ``@main`` w.r.t. the arguments in ``argnums`` — the HMC
    path. Returns one entry per requested argnum (a float for a scalar arg, a
    list for a vector arg), matching the finite-difference oracle's shape."""
    _, jnp, _ = _jax()
    args = _arguments(jnp, src, arg_values)

    g = _jitted_gradient(src, tuple(argnums))(*args)
    out = []
    for gi in g:
        arr = np.asarray(gi)
        out.append(float(arr) if arr.ndim == 0 else arr.tolist())
    return out


@lru_cache(maxsize=64)
def _jitted_sample(src: str):
    """The `jax.jit`-compiled ``(key, *free_params) -> (value, new_key)``
    callable for ``src``, cached by source text. Chaining calls a threaded
    `@sample` many times (reproducibility/advance/distribution checks all
    do); without this cache each call would define + trace + XLA-compile a
    fresh closure, which is the classic "jit inside a loop" antipattern and
    makes a 100k-draw chain many times slower than compiling once."""
    def f(k, *a):
        return _outputs(src, k, *a)

    return _jit_checked(src, f)


def sample_call(
    src: str, key: tuple | np.ndarray, arg_values: list | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Execute a threaded-key ``@sample`` ONCE at ``key`` (+ any free params).

    Returns ``(value, new_key)`` as numpy arrays — the raw building block for
    reproducibility/advance/chaining/distribution checks. ``key`` is a state
    from `rng_state` or a previous call's ``new_key``, to chain draws."""
    _, jnp, _ = _jax()
    jit_f = _jitted_sample(src)
    args = _arguments(jnp, src, [key, *(arg_values or [])])
    value, new_key = jit_f(*args)
    return np.asarray(value), np.asarray(new_key)


def samples(
    src: str, n: int, arg_values: list | None = None, key: Any = None
) -> np.ndarray:
    """Draw ``n`` independent realisations of a threaded-key ``@sample`` by
    CHAINING the key forward: call 1 uses ``key``, call ``i+1`` uses call
    ``i``'s returned ``new_key`` — the reproducible-ABI replacement for the
    old approach of calling one stateless jitted function ``n`` times and
    relying on XLA's per-call nondeterminism. One call = one draw (scalar or
    length-``k`` vector variate). Returns shape ``(n,)`` or ``(n, k)``."""
    # Parameters stay fixed throughout a chain. Convert them once and retain
    # the returned key on the device instead of round-tripping it per draw.
    key = rng_state() if key is None else key
    _, jnp, _ = _jax()
    jit_f = _jitted_sample(src)
    cur, *args = _arguments(jnp, src, [key, *(arg_values or [])])
    draws = []
    for _ in range(n):
        v, cur = jit_f(cur, *args)
        draws.append(np.asarray(v))
    return np.stack(draws)


def samples_fanned(
    src: str, n: int, arg_values: list | None = None, key: Any = None
) -> np.ndarray:
    """Like `samples`, but for a Tier-1 FANNED ``@sample`` (``iid(K, m)``)
    whose single call already returns an ``[m]`` batch of iid draws from ONE
    ``rng_bit_generator`` advance. Chains calls (each advancing the key once)
    until at least ``n`` draws are collected, then trims to exactly ``n``."""
    draws: list[np.ndarray] = []
    cur = rng_state() if key is None else key
    total = 0
    while total < n:
        v, cur = sample_call(src, cur, arg_values)
        flat = v.reshape(-1)
        draws.append(flat)
        total += flat.size
    return np.concatenate(draws)[:n]


def samples_fanned_multivariate(
    src: str, n: int, d: int, arg_values: list | None = None, key: Any = None
) -> np.ndarray:
    """Like `samples_fanned`, but for a Tier-2 MULTIVARIATE fanned ``@sample``
    (``iid(MvNormal(mu, cov), m)``) whose single call returns an ``[m, d]``
    batch of iid d-vectors from ONE ``rng_bit_generator`` advance. Each call's
    draw is reshaped to ``(-1, d)`` — preserving the per-row d-vector, unlike
    `samples_fanned`'s elementwise flatten, which would scramble rows across
    components — and stacked along axis 0 until at least ``n`` rows are
    collected, then trimmed to exactly ``n``. Returns shape ``(n, d)``."""
    draws: list[np.ndarray] = []
    cur = rng_state() if key is None else key
    total = 0
    while total < n:
        v, cur = sample_call(src, cur, arg_values)
        rows = np.asarray(v).reshape(-1, d)
        draws.append(rows)
        total += rows.shape[0]
    return np.concatenate(draws, axis=0)[:n]


@lru_cache(maxsize=1)
def executor_available() -> bool:
    """True if jax + enzyme_ad import (so the gate can run at all)."""
    try:
        import jax  # noqa: F401
        from enzyme_ad.jax import hlo_call  # noqa: F401

        return True
    except Exception:
        return False


def binary_supports_stablehlo() -> bool:
    """True if the configured binary exposes the (feature-gated) `stablehlo`
    subcommand."""
    return binary_supports("stablehlo")


def binary_supports(verb: str) -> bool:
    """True if the configured binary exposes the feature-gated subcommand `verb`."""
    b = flatppl_bin()
    if not b.exists():
        return False
    try:
        proc = subprocess.run(
            [str(b), verb, "--help"], capture_output=True, text=True
        )
    except OSError:
        return False
    return proc.returncode == 0
