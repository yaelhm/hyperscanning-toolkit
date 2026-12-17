# Hyperscanning Toolkit 2.0.0: selectable connectivity measure

Version 2.0.0 adds a choice of how each channel pair's coupling is computed: Pearson
(optionally autocorrelation-corrected), wavelet transform coherence (WTC) or circular
correlation (CCorr). With the default configuration, the output is identical to version 1.0.0:
existing configs need no change.

It lives on its own branch, `v2`, built from `master` (1.0.0). `master` and `validation/chen2025`
are unchanged.

## What changed relative to 1.0.0

| File | Change |
|---|---|
| `hyperscanning_toolkit/methods.py` | **new**: the measures: `Pearson` (optional effective-df correction), `WaveletCoherence`, `CircularCorrelation` |
| `hyperscanning_toolkit/config.py` | new `ConnectivityConfig` (`connectivity:` block in the YAML); `ToolkitConfig.connectivity` |
| `hyperscanning_toolkit/connectivity.py` | per-channel preparation once, then pairs; measure-dependent edge rule; extra columns (`n_eff`, `n_points`, `n_windows`) |
| `hyperscanning_toolkit/pipeline.py` | passes `cfg.connectivity`; validates it before any graph is built |
| `hyperscanning_toolkit/metadata.py` | `connectivity_method` reflects the measure; new `connectivity_parameters` |
| `hyperscanning_toolkit/_version.py` | `2.0.0` |
| `hyperscanning_toolkit/diagnostics.py` | docstring only |
| `tests/test_connectivity_methods.py`, `tests/conftest.py` | **new** tests; non-interactive plotting backend for tests |
| `examples/connectivity_methods/demo_one_dyad.py` | **new**: runs each measure on one dyad of the Chen et al. (2025) data |
| `README.md` | documents the options |

## Configuration

```yaml
connectivity:            # optional; omitted = Pearson exactly as in 1.0.0
  method: pearson        # "pearson" | "wtc" | "ccorr"
  # autocorrelation_correction: none   # pearson only: "none" | "effective_df"
  # sampling_rate: 7.8125              # Hz; needed for wtc, and for ccorr with a band or windows
  # frequency_band: [0.02, 0.1]        # wtc: band averaged over; ccorr: optional band-pass
  # window_seconds: 4                  # ccorr only
  # ccorr_absolute: true               # ccorr only; true = |r| per window, as HyPyP
```

## Checks

- All 13 tests pass, including the unchanged end-to-end test of 1.0.0.
- **Pearson (default):** identical to toolkit 1.0.0 on real data. For Chen et al. dyad 1003,
  notouch_neg and touch_neg, all 400 inter-brain edges match: r, p and kept/not kept.
- **Effective df:** matches the direct formula, and keeps false positives near 5% on independent
  autocorrelated signals, where the uncorrected test exceeds 30%.
- **CCorr:** identical to HyPyP 0.6.2 `compute_sync(..., "ccorr", epochs_average=True)`,
  to within 1e-9.
- **WTC:** equals 1 for identical signals and is high for signals sharing a band-limited
  component. It is low for independent signals.

## Things to know before using WTC or CCorr

- Neither gives a p-value. Edges are kept when the value exceeds `r_threshold`, which should come
  from pseudo-dyads or surrogates (`all_tested_edges.csv` keeps every value).
- HyPyP's CCorr takes the **absolute value** per epoch before averaging. `ccorr_absolute: true`
  (default) matches that; `false` averages the signed value.
- In windows shorter than one cycle of the signal, CCorr is high for **unrelated** slow signals,
  because the phase of any slow signal simply advances within the window. 4-s windows of fNIRS
  are such windows. A test documents this. Compare against pseudo-dyads.
- CCorr windows are consecutive. For event-locked epochs (e.g. 4 s around stimulus onset), cut
  the epochs into the input tables first.
