# HS3 0.3 likelihood corpus

`pixi run unified -k 'hs3/v03'` freshly converts these workspaces and scores each
named likelihood through the determinizer and JS engine. `pixi run test` also
recomputes the frozen values from the closed-form oracle in each `test.py`.

| Fixture | Coverage |
| --- | --- |
| `bounded_gaussian` | The observation range changes the Gaussian normalizer as the mean varies. |
| `conditional_gaussian` | Each event's covariate changes the Normal mean and its finite-range normalizer. Both det-JS and StableHLO check the three-event likelihood. |
| `named_histfactory` | Two likelihoods share one HistFactory distribution and use different counts. Both use the modifier's declared `mu` parameter. |
| `response_gaussian` | Two fits observe opposite arguments of one RooGaussian. The reading ranges from 0 to 4 and the signal from −1 to 2. Each fit normalizes over its own observed axis. |
| `root_histfactory` | A ROOT export contains an array of continuous-Poisson auxiliary constraints. The scan varies the signal strength and the two independent MC-stat parameters. |
| `shared_constraint` | Combined datasets match by key and axes by name. A shared array component with the same observation contributes once in the union and twice across separate likelihood pairings. |
| `weighted_channels` | Non-integer weights scale event log densities and their sum supplies one extended count. An empty extended channel contributes its zero-count term. An omitted channel contributes no term. The workspace also observes an inline Poisson zero and declares a pure model. |

`bounded_gaussian`, `named_histfactory`, `response_gaussian` and `root_histfactory` use absolute
RooFit scores, including the Poisson normalization. In `root_histfactory` the
global observables are explicitly passed to RooFit so it normalizes each
constraint over its observed variate. At the scan
points, the systematics stay nominal and the likelihood reduces to four Poisson
factors. The other fixtures use the closed-form values. Their selection and
count conventions follow the [HS3 0.3 specification](https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard/releases/tag/v0.3).

`root_histfactory/hs3.json` is the unmodified export from
`RooJSONFactoryWSTool` in ROOT 6.42.00 after importing the [Appendix A HistFactory
example](../conversions/histfactory/histfactory.hs3.json). Its analysis leaves two
fixed `tau` axes in the default domain and the global observables in the default
parameter point. `strict.hs3.json` copies those axes into a domain named by the
analysis and selects that parameter point explicitly. The converter scores both
files at the same points with `--hs3-strict` applied to the amended document.

## Live oracle

From the testsuite root, run the same command as the separate ROOT CI job.

```sh
pixi run --manifest-path corpora/hs3/v03/pixi.toml check-root
```

This imports each original RooFit-backed workspace and checks the frozen vectors.
The [ROOT wheel](https://pypi.org/project/root/6.42.0a1/) is pinned to `6.42.0a1`
and the script requires runtime version `6.42.00`. The default testsuite gate
runs the frozen comparisons without installing ROOT.
