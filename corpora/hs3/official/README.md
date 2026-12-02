# Official HS3TestSuite fixtures

The manifest, model JSON, expected values, metadata and [MIT license](LICENSE)
are copied verbatim from [HS3TestSuite at `26c042da`](https://github.com/hep-statistics-serialization-standard/HS3TestSuite/tree/26c042da7aad9a0f950c231a928cab4718d32c9d).
All 19 upstream models declare HS3 0.2.

`tests/core/test_hs3_official.py` runs the 56 upstream checks. It verifies both
input hashes, checks named bindings in live conversions and compares each scan
at the published reference point and pointwise tolerance. Scans needing numerical
normalization run in the existing f64 StableHLO CPU gate. The remaining scans
use the determinizer and JS scorer. Both gates read the fixtures locally.

`gaps.json` records the affected checks for unsupported FFT convolution, the
upstream `rf209` structural case and published scans that differ from the
numerical results. Each expected failure is tied to its observed diagnostic.

```sh
pixi run python -m pytest tests/core/test_hs3_official.py -m 'not stablehlo_only'
FLATPPL_BIN=/path/to/flatppl pixi run -e stablehlo python -m pytest \
  tests/core/test_hs3_official.py -m stablehlo_only
```
