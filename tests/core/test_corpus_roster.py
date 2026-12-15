"""The corpus inventory is pinned, so a test directory cannot vanish silently.

`tests/test_unified.py` collects by `discover_test_dirs`, i.e. `rglob("test.json")`.
That is convenient -- dropping in a directory is the whole point of the layout --
but it means DELETING one, renaming it, or removing its `test.json` reduces the
collected count with **no failing test**. Coverage silently shrinks and the suite
still reports green.

The legacy per-corpus gates guarded exactly this with literal roster assertions
(`test_all_fragments_are_gated`, `test_all_posteriors_are_gated`,
`test_all_examples_are_gated`, `test_all_sample_models_are_gated`,
`test_conversions_are_gated`, and the `cov_y1_y2` structural check). Those were
deleted with the gates; this module is their replacement, in one place.

Updating these literals is intended when coverage genuinely changes -- adding a
test dir should be a deliberate one-line edit here, not an invisible drift.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

_CORPORA = Path(__file__).resolve().parents[2] / "corpora"

# corpus -> number of test directories it must contain.
EXPECTED_COUNTS = {
    "bayesian_inference": 5,
    "coverage": 25,
    "examples": 24,
    "formula": 90,
    "fragment": 53,
    "hs3": 19,
    "posteriordb": 118,
    "pyhf": 173,
    "pyhf-rejects": 29,
    "regression": 27,
    "sample": 2,
    "stablehlo": 97,
    "stablehlo-gradient": 59,
    "stablehlo-sample": 42,
}
EXPECTED_TOTAL = 763

# corpus -> the engine set EVERY dir in it must declare.
#
# Pinning directory names is not enough: dropping `"stablehlo"` from the 14
# examples dirs removes 14 StableHLO cases with a fully green run, since the
# harness parametrizes over whatever `engines` each dir happens to declare. That
# is the same silent coverage loss the examples corpus already suffered once when
# its StableHLO gate was retired -- so the engine list is pinned too, not just
# the roster.
EXPECTED_ENGINES = {
    "bayesian_inference": {"det-js", "stablehlo"},
    "coverage": {"det-js"},
    "examples": {"det-js", "stablehlo"},
    "formula": {"det-js", "stablehlo"},
    "fragment": {"det-js", "stablehlo"},
    "hs3": {"det-js"},
    "posteriordb": {"det-js", "stablehlo"},
    "pyhf": {"det-js"},
    "pyhf-rejects": {"det-js"},
    "regression": {"det-js", "js", "stablehlo"},
    "sample": {"det-js", "stablehlo"},
    "stablehlo": {"stablehlo"},
    "stablehlo-gradient": {"stablehlo"},
    "stablehlo-sample": {"stablehlo"},
}
# Per-DIR exceptions to the corpus default above, keyed by the dir's path under
# `corpora/`. The coverage corpus is deliberately mixed: a coverage model that
# also lowers to StableHLO carries a `query.flatppl`, which puts BOTH engines on
# the one ABI query, one point set and one frozen oracle (Mode ABI, see
# `unified/runners/logdensity_detjs.py`). The rest of the corpus stays det-js
# only, so the corpus-wide pin cannot express it. An override is as deliberate an
# edit as the corpus default, and a dir that drops an engine still fails here.
ENGINE_OVERRIDES = {
    "regression/glm_gradients": {"stablehlo"},
    "regression/glm_concentration_gradients": {"stablehlo"},
    "regression/glm_response_tail_gradients": {"stablehlo"},
    "stablehlo/binned_truncated_empty": {"det-js", "js", "stablehlo"},
    "stablehlo/binned_truncated_halfline": {"det-js", "js", "stablehlo"},
    "stablehlo/binned_truncated_normalized": {"det-js", "js", "stablehlo"},
    "stablehlo/binned_truncated_raw": {"det-js", "js", "stablehlo"},
    "stablehlo/binned_truncated_tail": {"det-js", "js", "stablehlo"},
    "stablehlo/integration_narrow_interval": {"stablehlo", "js"},
    "formula/thinplate_gaussian_gradient": {"stablehlo"},
    "formula/categorical_default_gradient": {"stablehlo"},
    "formula/categorical_reordered_gradient": {"stablehlo"},
    "formula/categorical_weighted_gradient": {"stablehlo"},
    "formula/cumulative_logit_default_gradient": {"stablehlo"},
    "formula/cumulative_logit_gradient": {"stablehlo"},
    "formula/family_beta_gradient": {"stablehlo"},
    "formula/family_zero_inflated_beta_gradient": {"stablehlo"},
    "formula/family_hurdle_poisson_gradient": {"stablehlo"},
    "formula/family_hurdle_negbinomial_gradient": {"stablehlo"},
    "formula/family_hurdle_gamma_gradient": {"stablehlo"},
    "formula/family_hurdle_lognormal_gradient": {"stablehlo"},
    "formula/family_geometric_gradient": {"stablehlo"},
    "formula/family_lognormal_gradient": {"stablehlo"},
    "formula/family_von_mises_gradient": {"stablehlo"},
    "formula/family_weibull_gradient": {"stablehlo"},
    "formula/se_gaussian_gradient": {"stablehlo"},
    "formula/se_gaussian_residual_gradient": {"stablehlo"},
    "formula/se_student_gradient": {"stablehlo"},
    "formula/se_student_residual_gradient": {"stablehlo"},
    "formula/weighted_binomial_gradient": {"stablehlo"},
    "formula/weighted_gaussian_gradient": {"stablehlo"},
    "formula/weighted_gaussian_se_gradient": {"stablehlo"},
    "formula/weighted_gaussian_se_residual_gradient": {"stablehlo"},
    "formula/weighted_student_se_gradient": {"stablehlo"},
    "formula/weighted_student_se_residual_gradient": {"stablehlo"},
    "formula/weighted_zero_inflated_poisson_gradient": {"stablehlo"},
    "formula/weighted_zero_inflated_negbinomial_gradient": {"stablehlo"},
    "formula/weighted_zero_inflated_binomial_gradient": {"stablehlo"},
    "formula/family_gaussian_gradient": {"stablehlo"},
    "formula/family_student_gradient": {"stablehlo"},
    "formula/family_bernoulli_gradient": {"stablehlo"},
    "formula/family_binomial_gradient": {"stablehlo"},
    "formula/family_poisson_gradient": {"stablehlo"},
    "formula/family_negbinomial_gradient": {"stablehlo"},
    "formula/family_gamma_gradient": {"stablehlo"},
    "formula/family_exponential_gradient": {"stablehlo"},
    "formula/expressions_offset_gradient": {"stablehlo"},
    "formula/slopes_correlated_gradient": {"stablehlo"},
    "formula/slopes_independent_gradient": {"stablehlo"},
    "formula/default_log_offset_gradient": {"stablehlo"},
    "formula/group_priors_gradient": {"stablehlo"},
    "formula/family_gaussian_softit_gradient": {"stablehlo"},
    "formula/dependent_locscale_prior_gradient": {"stablehlo"},
    # JS cannot evaluate nested metricsum or positional cartprod membership.
    "examples/ex_dminus_to_3pi_amplitude": {"stablehlo"},
    "examples/ex_minimal": {"stablehlo"},
    "coverage/abi_fixed_inputs": {"det-js", "stablehlo"},
    "coverage/affine_reference": {"det-js", "stablehlo"},
    "coverage/allele_freq": {"det-js", "stablehlo"},
    "coverage/ar1_drift": {"det-js", "stablehlo"},
    "coverage/beam_bunch": {"det-js", "stablehlo"},
    "coverage/b_mass_peak": {"det-js", "stablehlo"},
    "coverage/censored_lifetimes": {"det-js", "stablehlo"},
    "coverage/constrained_reference": {"det-js", "stablehlo"},
    "coverage/hermite_polynomial": {"det-js", "stablehlo"},
    "coverage/kscan_walk": {"det-js", "stablehlo"},
    "coverage/local_module_density": {"det-js", "stablehlo"},
    "coverage/metric_tensor": {"stablehlo"},
    "coverage/out_of_window": {"det-js", "stablehlo"},
    "coverage/paired_assay": {"det-js", "stablehlo"},
    "coverage/sensor_calibration": {"det-js", "stablehlo"},
    "coverage/spectral_lines": {"det-js", "stablehlo"},
    "coverage/stdmod_interp_poly6": {"det-js", "stablehlo"},
    "coverage/two_instruments": {"det-js", "stablehlo"},
    "coverage/typed_abi_inputs": {"det-js", "stablehlo"},
    # The three coverage dirs with NO StableHLO row, and why. `dose_surface`
    # has a StableHLO twin instead (`corpora/stablehlo/weighted_arity`),
    # because the stablehlo runner requires a `points` list and a `points`
    # list plus a `query.flatppl` puts det-js into Mode ABI, whose declared
    # `inputs` may not be empty. `mv_mixture` refuses in the emitter,
    # `mv_mixture_sample` is a `sample` dir whose det-js row already skips.
    #   mv_mixture: "stablehlo: expected 2 argument(s), got 3" (ops.rs
    #   `lower_get`, a multi-selector `get` the multivariate ksuperpose
    #   lowering emits).
    # The legacy hs3 cases primarily compare a frozen ROOT 2DeltaNLL vector.
    # `histfactory` also has a closed-form Poisson-product oracle
    # (`test_hs3_absolute_density.py`) that reproduces the ROOT vector.
    # It also freezes absolute per-point densities for a
    # StableHLO row on the same grid. Its `"stablehlo"` override block switches
    # the test_type from `convert` to `logdensity` and points at `query.flatppl`.
    "hs3/conversions/histfactory": {"det-js", "stablehlo"},
    # erfc(10) and erfc(26) underflow f32, so the tail row is f64 det-js only.
    "fragment/special_functions_erfc_tail": {"det-js"},
    # Chain sampling on StableHLO is checked by stablehlo-sample/markovchain_ar1.
    "sample/markovchain_ar1": {"det-js"},
    # f32 is a StableHLO precision only.
    "regression/glm_link_overflow_poisson_f32": {"stablehlo"},
    "regression/glm_link_overflow_cpoisson_f32": {"stablehlo"},
    "regression/reduced_overflow_iid_poisson_f32": {"stablehlo"},
    "regression/reduced_overflow_iid_cpoisson_f32": {"stablehlo"},
    "regression/reduced_overflow_gather_poisson_f32": {"stablehlo"},
    # Reverse derivatives run on StableHLO only.
    "regression/logspace_log1mexp_gradients": {"stablehlo"},
    "regression/logspace_softplus_gradients": {"stablehlo"},
    "regression/logspace_logaddexp_gradients": {"stablehlo"},
    # Source derivatives against the frozen independent gradients.
    **{f"posteriordb/{name}": {"det-js", "stablehlo", "stablehlo-source"} for name in (
        "arma11", "garch11", "hmm_example", "hmm_drive_0",
        "bball_drive_event_1-hmm_drive_1", "hmm_gaussian", "dogs", "dogs_log",
        "dogs_hierarchical", "ecdc0401-covid19imperial_v2", "Mb_model",
        "science_irt-grsm_latent_reg_irt", "timssAusTwn_irt-gpcm_latent_reg_irt",
    )},
    **{f"stablehlo-gradient/{name}": {"stablehlo", "stablehlo-source"} for name in (
        "hgf_binary_2level", "hgf_binary_3level", "markovchain_long",
        "kscan_mvnormal_long", "broadcast_cumulative_body_2x5",
        "broadcast_cumulative_body_6x12", "broadcast_cumulative_dotted_2x5",
        "broadcast_cumulative_dotted_6x12", "broadcast_integer_count_4x24",
    )},
}

# Total (dir, engine) pairs the harness must collect -- the number that actually
# determines how many cases run.
EXPECTED_CASES = 1091

# The rosters whose individual membership the legacy gates pinned by name.
EXPECTED_EXAMPLES = {
    "ex_minimal",
    "ex_aggregates", "ex_bayesian_inference_3", "ex_bayesian_inference_4",
    "ex_dminus_to_3pi_amplitude", "ex_hgf_binary_2level", "ex_hgf_binary_3level",
    "ex_bayesian_inference_1", "ex_bayesian_inference_2", "ex_best_estimation",
    "ex_capture_recapture", "ex_dissimilar_mixture", "ex_eight_schools",
    "ex_gamma_reparam", "ex_hierarchical_logistic", "ex_linear_regression",
    "ex_partial_pooling", "ex_poisson_glm_link", "ex_poisson_model",
    "ex_rasch_1pl", "ex_signal_background_counting", "ex_zero_inflated_binomial",
    "ex_ordinal_cheese_tasting", "ex_plant_growth_group_effects",
}
EXPECTED_HS3 = {
    "conversions/gaussian", "conversions/histfactory", "conversions/product",
    "fixtures/rf101_basics", "fixtures/rf103_interprfuncs", "fixtures/rf203_ranges",
    "fixtures/rf207_comptools", "fixtures/rf304_uncorrprod",
    # The four rf30x conditional/composition fixtures. Their scan rows are
    # dark behind two determiniser gaps (see corpora/hs3/README.md), so the
    # convert and structure halves are what they gate today -- which is
    # exactly why the roster has to pin them: an `allow_skip` dir that lost
    # its test.json would take those two checks with it silently.
    "fixtures/rf301_composition", "fixtures/rf302_utilfuncs",
    "fixtures/rf303_conditional", "fixtures/rf305_condcorrprod",
    "v03/bounded_gaussian", "v03/conditional_gaussian", "v03/named_histfactory",
    "v03/response_gaussian", "v03/root_histfactory", "v03/shared_constraint",
    "v03/weighted_channels",
}
# The pyhf corpus is the whole audit matrix, so its roster is pinned by GROUP
# rather than by 167 literal names: the groups are what a reviewer can check,
# and losing a group is the failure that matters. `sw<bins>_<kinds>` is the
# combinatorial sweep over per-sample modifier subsets at 1, 2 and 3 bins;
# `lum<bins>_<kind>` pairs lumi with one other kind; `m_<kind>` is one kind
# alone; `pyhfval_*` are pyhf's own `tests/test_validation.py` workspaces. The
# four `two_<kind>` two-channel fixtures stay in the named set below, because
# a `two_` prefix would also swallow `two_channels`, `two_histosys` and the two
# multi-measurement fixtures, which are distinct surface items.
# See `corpora/pyhf/README.md`.
EXPECTED_PYHF_GROUPS = {
    "sw1_": 36, "sw2_": 36, "sw3_": 36,
    "lum1_": 4, "lum2_": 4,
    "m_": 7,
    "pyhfval_": 10,
}
# The named fixtures outside those prefixes: the surface items and defect
# classes the audit called out one by one.
EXPECTED_PYHF_NAMED = {
    "all_kinds_one_sample", "asimov_fractional_counts", "fixed_normsys",
    "histosys_shapesys",
    "lumi_multi_channel", "lumi_with_normsys", "many_bins", "multichan_old",
    "normfactor_shared_across_channels_diff_bins", "normsys_auxdata_override",
    "normsys_histosys_share_a_name", "one_bin", "parameter_names", "poi_bounds_inits",
    "shapefactor_shared_across_channels", "shapesys_factors_override",
    "shapesys_zero_nominal_bin", "shapesys_zero_unc_bin",
    "shared_histosys_across_samples", "shared_normfactor_across_channels",
    "shared_normsys_across_channels", "staterror_plus_shapesys",
    "staterror_shared_across_channels", "staterror_sigmas_override",
    "staterror_span_aux", "staterror_span_three", "staterror_span_uneq",
    "staterror_two_samples",
    "staterror_zero_err_bin", "staterror_zero_nominal_bin",
    "three_channels_all_kinds", "three_histosys",
    "two_channels", "two_histosys",
    "two_hist", "two_norm", "two_shap", "two_stat",
    "two_measurements_conflicting_auxdata", "two_measurements_diff_poi",
}
# The rejection corpus, pinned by name: 29 documents, one per pyhf
# validation-failure class plus the four the converter and pyhf disagree about.
# A dropped document silently removes a whole failure class from the gate.
EXPECTED_PYHF_REJECTS = {
    "rej_channel_no_samples",
    "rej_duplicate_channel_name",
    "rej_duplicate_sample_name",
    "rej_empty_channels",
    "rej_empty_sample_data",
    "rej_histosys_length_mismatch",
    "rej_histosys_sigmas_override",
    "rej_lumi_without_config",
    "rej_lumi_wrong_modifier_name",
    "rej_measurement_missing_poi",
    "rej_modifier_extra_key",
    "rej_modifier_missing_type",
    "rej_name_reuse_across_types",
    "rej_negative_nominal",
    "rej_no_measurements",
    "rej_no_observation_for_channel",
    "rej_normsys_sigmas_override",
    "rej_obs_length_mismatch",
    "rej_ragged_samples",
    "rej_reserved_param_name",
    "rej_sample_missing_data",
    "rej_shapesys_length_mismatch",
    "rej_shapesys_shared_across_channels",
    "rej_staterror_factors",
    "rej_staterror_length_mismatch",
    "rej_staterror_siglen",
    "rej_undeclared_poi",
    "rej_unknown_modifier_type",
    "shapefactor_shared_diff_bins",
}
# The documents where the converter and pyhf DISAGREE, and must keep
# disagreeing. Each carries a `mismatch_reason` in its test.json and a row in
# `corpora/pyhf-rejects/README.md`. A new name appearing here is a real finding
# and needs a reason before the pin moves.
EXPECTED_PYHF_MISMATCHES = {
    "rej_measurement_missing_poi", "rej_no_measurements",
    "rej_modifier_extra_key", "shapefactor_shared_diff_bins",
}
# Examples deliberately NOT given a test dir (recorded when the legacy
# manifest.json that listed them was deleted).
EXCLUDED_EXAMPLES = {
    "bayesian_inference_common", "bayesian_inference_priors",
}


def _dirs_by_corpus() -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for f in _CORPORA.rglob("test.json"):
        rel = f.parent.relative_to(_CORPORA)
        out.setdefault(rel.parts[0], set()).add(str(Path(*rel.parts[1:])))
    return out


def test_every_corpus_has_its_expected_number_of_test_dirs():
    actual = {k: len(v) for k, v in _dirs_by_corpus().items()}
    assert actual == EXPECTED_COUNTS, (
        "corpus inventory changed. If this is intentional, update EXPECTED_COUNTS "
        f"(and EXPECTED_TOTAL) in this file.\n  expected: {EXPECTED_COUNTS}\n"
        f"  actual:   {actual}"
    )


def test_total_test_dir_count():
    total = sum(len(v) for v in _dirs_by_corpus().values())
    assert total == EXPECTED_TOTAL, (
        f"expected {EXPECTED_TOTAL} test dirs, found {total}"
    )


def test_examples_roster_by_name():
    assert _dirs_by_corpus().get("examples", set()) == EXPECTED_EXAMPLES


def test_vendored_sources_match_their_recorded_hashes():
    for path in _CORPORA.rglob("test.json"):
        body = json.loads(path.read_text())
        source = body.get("source")
        if not isinstance(source, dict) or "sha256" not in source:
            continue
        files = {body.get("model", "model.flatppl"): source["sha256"]}
        files.update(source.get("imports", {}))
        for name, expected in files.items():
            file = path.parent / name
            assert hashlib.sha256(file.read_bytes()).hexdigest() == expected, file


def test_hs3_roster_by_name():
    assert _dirs_by_corpus().get("hs3", set()) == EXPECTED_HS3


def test_pyhf_roster_by_group():
    dirs = _dirs_by_corpus().get("pyhf", set())
    counts = {p: sum(1 for d in dirs if d.startswith(p))
              for p in EXPECTED_PYHF_GROUPS}
    assert counts == EXPECTED_PYHF_GROUPS, (
        f"pyhf sweep group sizes changed:\n  expected: {EXPECTED_PYHF_GROUPS}\n"
        f"  actual:   {counts}"
    )
    named = {d for d in dirs
             if not any(d.startswith(p) for p in EXPECTED_PYHF_GROUPS)}
    assert named == EXPECTED_PYHF_NAMED, (
        f"pyhf named fixtures changed:\n  gained: {sorted(named - EXPECTED_PYHF_NAMED)}\n"
        f"  lost:   {sorted(EXPECTED_PYHF_NAMED - named)}"
    )


def test_pyhf_rejects_roster_by_name():
    assert _dirs_by_corpus().get("pyhf-rejects", set()) == EXPECTED_PYHF_REJECTS


def test_the_pyhf_mismatch_set_is_exactly_the_reasoned_one():
    """A document where the converter and pyhf disagree needs a recorded reason.

    Both directions matter. A NEW mismatch is a finding that must be understood
    before it is pinned; a mismatch that quietly RESOLVES means the converter
    changed behaviour on a document whose divergence was deliberate.
    """
    actual, unreasoned = set(), []
    for dir in sorted((_CORPORA / "pyhf-rejects").iterdir()):
        if not (dir / "test.json").exists():
            continue
        body = json.loads((dir / "test.json").read_text())
        if body.get("pyhf_agrees") is False:
            actual.add(dir.name)
            if not body.get("mismatch_reason"):
                unreasoned.append(dir.name)
    assert actual == EXPECTED_PYHF_MISMATCHES, (
        f"gained: {sorted(actual - EXPECTED_PYHF_MISMATCHES)}, "
        f"resolved: {sorted(EXPECTED_PYHF_MISMATCHES - actual)}"
    )
    assert not unreasoned, f"mismatch with no `mismatch_reason`: {unreasoned}"


def test_every_pyhf_dir_freezes_an_absolute_logpdf_vector():
    """The point of the corpus is an ABSOLUTE comparison with `rtol = 0`.

    A row silently switching to a Delta, or gaining an `rtol`, would keep the
    dir count and the engine list intact while dropping the property that makes
    a normalization defect visible -- which is precisely how the staterror
    defect survived every gate the suite had.
    """
    wrong = {}
    for dir in sorted((_CORPORA / "pyhf").iterdir()):
        if not (dir / "test.json").exists():
            continue
        body = json.loads((dir / "test.json").read_text())
        checks = {c["kind"]: c for c in body["checks"]}
        if body.get("fixture_kind") != "pyhf":
            wrong[dir.name] = f"fixture_kind is {body.get('fixture_kind')!r}"
        elif "logpdf_points" not in checks:
            wrong[dir.name] = f"has no logpdf_points check (have: {sorted(checks)})"
        elif "static_integrity" not in checks:
            wrong[dir.name] = "has no static_integrity check"
        else:
            chk = checks["logpdf_points"]
            tol = chk["tolerance"]
            if tol.get("rtol") != 0:
                wrong[dir.name] = f"rtol is {tol.get('rtol')!r}, must be 0"
            elif len(chk["points"]) != len(chk["expected"]):
                wrong[dir.name] = (
                    f"{len(chk['points'])} points but {len(chk['expected'])} "
                    "expected values"
                )
            elif body.get("oracle", {}).get("tool") != "pyhf":
                wrong[dir.name] = f"oracle is {body.get('oracle', {}).get('tool')!r}"
    assert not wrong, "\n".join(f"  {k}: {v}" for k, v in sorted(wrong.items()))


def test_excluded_examples_have_no_test_dir():
    """The deliberately-excluded examples must not acquire one silently."""
    present = _dirs_by_corpus().get("examples", set())
    leaked = sorted(EXCLUDED_EXAMPLES & {p.removeprefix("ex_") for p in present})
    assert not leaked, f"excluded example(s) gained a test dir: {leaked}"


def test_sample_corpus_still_pins_the_covariance_check():
    """`cov_y1_y2` is the check the sample corpus exists for -- a shared-ancestor
    hierarchical model induces covariance between its leaves, and 100.0 is the
    closed-form value. The legacy suite pinned its id, fields and expected value
    structurally so the check could not be quietly dropped or renamed."""
    body = json.loads((_CORPORA / "sample" / "hier_normal" / "test.json").read_text())
    checks = {c["id"]: c for c in body["checks"]}
    assert "cov_y1_y2" in checks, f"cov_y1_y2 check gone (have: {sorted(checks)})"
    cov = checks["cov_y1_y2"]
    assert cov.get("fields") == ["y1", "y2"], f"unexpected fields: {cov.get('fields')}"
    assert float(cov["expected"]) == 100.0, f"unexpected expected: {cov['expected']}"


def _engines_by_dir() -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for f in _CORPORA.rglob("test.json"):
        rel = f.parent.relative_to(_CORPORA)
        out[str(rel)] = json.loads(f.read_text())["engines"]
    return out


def test_every_dir_declares_the_expected_engines():
    """A dir quietly dropping an engine removes its cases with a green run."""
    wrong = {}
    for rel, engines in _engines_by_dir().items():
        corpus = rel.split("/")[0]
        want = ENGINE_OVERRIDES.get(rel, EXPECTED_ENGINES.get(corpus))
        if want is None:
            wrong[rel] = f"corpus {corpus!r} not in EXPECTED_ENGINES"
        elif set(engines) != want:
            wrong[rel] = f"declares {sorted(engines)}, expected {sorted(want)}"
    assert not wrong, (
        "engine coverage changed. If intentional, update EXPECTED_ENGINES, "
        f"ENGINE_OVERRIDES (and EXPECTED_CASES):\n"
        + "\n".join(f"  {k}: {v}" for k, v in sorted(wrong.items()))
    )


def test_every_engine_override_names_a_live_dir():
    """A stale override silently stops guarding the dir it names."""
    live = set(_engines_by_dir())
    assert not sorted(set(ENGINE_OVERRIDES) - live), (
        f"ENGINE_OVERRIDES names dir(s) with no test.json: "
        f"{sorted(set(ENGINE_OVERRIDES) - live)}"
    )


def test_total_collected_case_count():
    """(dir, engine) pairs -- the number that decides how many cases actually run."""
    cases = sum(len(v) for v in _engines_by_dir().values())
    assert cases == EXPECTED_CASES, (
        f"expected {EXPECTED_CASES} (dir, engine) cases, found {cases}"
    )

# Two stablehlo-gradient dirs score the DERIVATIVE of a model whose VALUE is
# already scored under `examples/`. The harness reads `model.flatppl` from the
# test dir itself (`unified/stablehlo_exec.emit_concat`), so the model has to be
# duplicated rather than referenced -- and a duplicate drifts silently. Pin that
# the pairs stay byte-identical, in both directions: editing either copy fails
# here until both are updated.
GRADIENT_MODEL_TWINS = {
    "stablehlo-gradient/minimal": "examples/ex_minimal",
    "stablehlo-gradient/hgf_binary_2level": "examples/ex_hgf_binary_2level",
    "stablehlo-gradient/hgf_binary_3level": "examples/ex_hgf_binary_3level",
    "stablehlo-gradient/dminus_to_3pi_amplitude": "examples/ex_dminus_to_3pi_amplitude",
    "stablehlo-gradient/dissimilar_mixture":
        "examples/ex_dissimilar_mixture",
    "stablehlo-gradient/signal_background_counting":
        "examples/ex_signal_background_counting",
    "stablehlo-gradient/zero_inflated_binomial":
        "examples/ex_zero_inflated_binomial",
}


def test_gradient_cases_share_their_examples_model_verbatim():
    drifted = []
    for grad_dir, example_dir in GRADIENT_MODEL_TWINS.items():
        for name in ("model.flatppl", "query.flatppl"):
            a = _CORPORA / grad_dir / name
            b = _CORPORA / example_dir / name
            if not a.exists() or not b.exists():
                drifted.append(f"{grad_dir}/{name}: missing a copy")
            elif a.read_bytes() != b.read_bytes():
                drifted.append(f"{grad_dir}/{name} != {example_dir}/{name}")
    assert not drifted, (
        "a gradient case's model/query copy drifted from the examples dir it was "
        "taken from. Update BOTH copies (the frozen vectors in the gradient dir "
        "need a `regen` too):\n" + "\n".join(f"  {d}" for d in drifted)
    )
