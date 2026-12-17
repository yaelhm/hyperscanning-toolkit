# Hyperscanning Toolkit 2.0.0: selectable connectivity measure

Version 2.0.0 adds a choice of how each channel pair's coupling is computed: Pearson
(optionally autocorrelation-corrected), wavelet transform coherence (WTC) or circular
correlation (CCorr). With the default configuration, the output is identical to version 1.0.0:
existing configs need no change.

It lives on its own branch, `v2`, built from `master` (1.0.0); `master` is unchanged. The
validation of 2.0.0 on the Chen et al. (2025) data is on the `validation/chen2025` branch
(`examples/chen2025/run_toolkit_v2.py` and `analysis/v2_*.py`); results are summarised below.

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
| `README.md` | documents the options, thresholds from pseudo-dyads, run time, validation |
| `CITATION.cff` | version `2.0.0` |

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
- WTC is the slow measure: about 0.03–0.15 s per channel pair for a few thousand samples, so
  0.5–2 minutes per session of two 20-channel participants. Run large datasets in parallel by
  splitting `session_glob`.

## Validation on the Chen et al. (2025) dataset

Run with this version, installed from this branch, on the four task segments (47 real dyads;
pseudo-dyads = participant A of one dyad with participant B of another). Code and outputs:
`validation/chen2025` branch, `examples/chen2025/run_toolkit_v2.py`,
`analysis/v2_methods_tests.py`, `analysis/v2_level_tests.py`.

| Measure | Result |
|---|---|
| Pearson + effective df (real dyads) | all 146,640 inter- and intra-brain edges identical to the 1.0.0-based analysis (r, p, kept/not kept) |
| CCorr, consecutive 4-s windows, \|r\| per window (47 real, 282 pseudo-dyads) | level real 1.450 z vs within-group pseudo 1.439 (p = .21); touch change +0.013 z in both (difference p = .98); no touch × relationship interaction beyond pseudo-dyads; combined-graph inter/within ratio higher in real dyads (2.70 vs 1.96, p = .0008) |
| WTC, 0.02–0.1 Hz (47 real, 141 within-group pseudo-dyads) | level above pseudo-dyads (mean coherence 0.344 vs 0.337, inter-brain edges kept 8.3% vs 5.3%, both p ≤ .0001); no touch effect; touch × relationship only for the share of two-brain modules (real − pseudo 8.7 points, one-sided p = .016, 95% CI −0.5 to 17.8) |

WTC and CCorr edges were kept above the 95th percentile of the same edge over segment-aligned
pseudo-dyads. Permutation tests: 10,000 permutations, seed 20251208. The task segments join
several picture blocks, so some WTC and CCorr windows span a junction between blocks.
