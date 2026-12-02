# flatppl-testsuite

Tests FlatPPL engines against corpora of converted foreign models.

Each case starts as a foreign model — an HS3 fixture, say. The `flatppl` converter
(`flatppl-rust`) imports it to FlatPPL, a FlatPPL engine scores the result, and the
score is checked against a frozen expected value. The loop runs in service of
co-development: a case that won't convert or won't score is a signal to fix the
converter or the engine and re-pin, not to work around.

HS3 is the first corpus, but nothing in the core knows that — corpora and engines
both plug in.

## Layout

```
pixi.toml                        main entry point (envs, tasks)
pytest.ini                       collection pinned to tests/
scripts/setup.sh                 installs the pinned flatppl converter
src/flatppl_testsuite/
  config.py                      generic config (binaries, scorer path)
  scoring/                       engine seam + 2DeltaNLL + compare
    engine.py                    FlatpplEngine ABC + registry + selector
    worker.py                    the one persistent Node score worker per pytest process
    score_worker.cjs             the worker: loads flatppl-js once, answers JSON-line requests
    score_core.cjs               the scoring cores the worker and the scripts below share
    score_js.cjs, score_flatpdl.cjs, score_flatpdl_batch.cjs, sample_sweep.cjs
                                 one-shot command-line forms of the same cores
  formats/                       Importer / Exporter / ForeignEngine ABCs
    hs3/                         HS3 importer + oracles
  suites/
    hs3_import.py                shared HS3 helper library (convert/assemble/score
                                  helpers reused by the unified convert runner)
  unified/                       the unified per-test-directory harness
    loader.py                    load + validate a test.json
    harness.py                   run_test_dir: dispatch to the right runner
    regen.py                     offline oracle -> frozen expected/stat
    runners/                     one runner per (test_type, engine) pair
corpora/<name>/<test_id>/        one directory per test case, everywhere:
  test.json                       test_type, engines, frozen expected/stat, tolerances
  test.py                         independent oracle (oracle()/grad_oracle()/stat())
  model.flatppl (+ query.flatppl / hs3.json / ...)   per test_type
corpora/hs3/                      the one corpus with a foreign-format source
  ATTRIBUTION.md                  source, commit, license
  fixtures/<id>/, conversions/<model>/   test dirs (test_type "convert")
  conversions/gen_expected.py     regenerates the conversions' frozen ROOT
                                  vectors from the ROOT/RooFit oracle (root env)
tests/
  core/                           toolkit tests (engine seam, architecture, ABCs,
                                   the unified loader)
  test_unified.py                 discovers + runs every corpora/**/test.json dir
  test_prenormalized_structural.py, test_skip_classify.py, test_strip_provenance.py
                                   converter-internals unit tests
```

## Extending

**A new test case** is a new `corpora/<corpus>/<test_id>/` directory: a `test.json`
(`test_type`, `engines`, frozen `expected`/`stat`, tolerances) and a `test.py`
independent oracle. `tests/test_unified.py` discovers it automatically — no
registration step. `pixi run regen <dir>` (`-e stablehlo` for stablehlo-only dirs)
freezes the oracle's value into `test.json`.

Formula cases add `"convert": {"source": "model.formula.json", "from": "formula"}`
to an ordinary log-density case. The harness converts into `model.flatppl` in a
temporary copy before scoring on either engine. Keep typed data in the formula
specification; the harness loads the converter's prepared data sidecar. Keep the
query and independent oracle beside it.

**A new `test_type` or engine** gets its own runner under
`src/flatppl_testsuite/unified/runners/`, wired into `unified/harness.py`'s dispatch.

**A new FlatPPL engine** subclasses `FlatpplEngine` in `scoring/engine.py` and calls
`register_engine(...)`. `FLATPPL_ENGINE` (default `js`) selects one for a caller that
asks the registry; no unified runner does, because a runner must score with the engine
its label names (`tests/core/test_detjs_runners_are_det_js.py`). The 2DeltaNLL math is
engine-agnostic: `scoring/flatppl_engine.py` takes the scorer as an argument.
The unified `js` log-density runner evaluates the shared ABI query directly in JS;
`det-js` first runs the Rust determinizer. Both compare against the same frozen values.

## Dependencies

Everything runs through pixi.

`pixi run setup` provisions both. The **converter** (`flatppl-rust`) is installed
via `cargo install --git …/flatppl-rust --features hs3,formula,stablehlo flatppl-cli` at
`FLATPPL_RUST_REF` (a branch or a 40-hex commit); bump the ref and re-run to pull
changes. The default **engine**
(`flatppl-js`) is resolved at scoring time from `FLATPPL_JS_DIR` (default: sibling
`../flatppl-js`), whose `.ts` Node 24 loads directly. Setup clones that location at
`FLATPPL_JS_REF` when it is missing and leaves an existing checkout untouched — so a
co-development checkout with your own engine changes is never clobbered. The **oracles**, ROOT (conda-forge `root`) and
pyHS3 (pip `pyhs3`), live in their own pixi environments (`-e root`, `-e pyhs3`) and
subprocess the upstream HS3TestSuite checkout named by `HS3SUITE`.
The [HS3 0.3 corpus](corpora/hs3/v03/README.md) uses a separate Pixi manifest
for its live ROOT 6.42 oracle.

A run starts **one Node scoring worker per Python process** (so one per pytest-xdist
worker), not one Node process per scored case: the worker loads the engine once and
every JS and det-js score goes to it as a JSON-line request. Each request builds its own
derivation graph, RNG seed and cache, so nothing carries over between cases. A request
that exceeds `FLATPPL_SCORE_TIMEOUT` seconds (default 300) or a worker that dies fails
that request only; the next one starts a fresh worker. The worker restarts once its
resident set passes `FLATPPL_SCORE_RSS_LIMIT` bytes (default 3 GiB). The one-shot
scripts run the same cores, so `node score_flatpdl.cjs <model> <binding>` reproduces any
worker score by hand.

## Use

```sh
pixi run setup                        # install the pinned converter + resolve the JS engine
pixi run test                         # pytest: tests/core/ + the unified harness (JS and det-js cases)
pixi run unified                      # the unified harness alone
pixi run convert <in.json> <out.flatppl>   # convert one fixture (debugging aid)

# StableHLO cases (separate env; needs a `flatppl` built with --features stablehlo):
FLATPPL_BIN=/path/to/flatppl PYTHONPATH=$PWD/src pixi run -e stablehlo unified
# Regenerate a test dir's frozen expected/stat from its test.py oracle:
pixi run -e stablehlo regen corpora/stablehlo/linear_regression

# Stan emitter round trip over corpora/posteriordb (needs a `flatppl` built with
# --features stan and a C++17 compiler; compiled programs cache in .stan-cache/):
FLATPPL_BIN=/path/to/flatppl pixi run -e bridge stan-posteriordb
# The same round trip over the other logdensity corpora and the pyhf cases;
# an emitter refusal skips with its message. A point frozen at -inf or as an
# error passes when Stan rejects it with the matching law or index error.
# When no point input binds a parameter of the `binding` program, the
# `outputs` program is scored instead (tag STAN_OUTPUTS):
FLATPPL_BIN=/path/to/flatppl pixi run -e bridge stan-corpora
# Which Stan tail functions stay exact (pins the emitter's `tail` flags):
pixi run -e bridge stan-tail
# The rejection rule and the Stan Math message forms it reads:
pixi run -e bridge stan-reject
```

## Engine pins

The two sweep tables under `verdicts/` record which build produced their rows:
`density-sweep.json`'s `metadata.determinizer_commit` and `sampler-sweep.json`'s
`metadata.engine_commit`. CI builds both engines at **main**, so those pins fall
behind on the next engine merge.

That skew is **not** a failure. It is metadata, and it says nothing about a
number, so `pixi run test` deselects the two provenance checks (see
`pytest.ini`) and CI reports them in a step that annotates and exits 0:

```sh
pixi run provenance   # report the skew; non-zero means a pin is behind
```

What makes a run red is the verdict comparison — a row whose outcome moved, a
value that no longer matches its oracle, a MALFORMED row. An upstream engine or
converter regression therefore still meets the frozen values on the merge that
introduces it.

```sh
pixi run setup     # only when the DETERMINISER pin is the one to move
pixi run repin     # re-pin both tables to the engines now configured

# Or go the other way — install the engines a frozen table was made with,
# which is how a confusing row diff gets a like-for-like comparison:
eval "$(python3 scripts/engine-pins.py)" && pixi run setup
```

`repin` regenerates both tables and commits only when no verdict moved; a moved
verdict is printed and nothing is committed, because a re-pin must never be the
way a behavioural change gets frozen.
