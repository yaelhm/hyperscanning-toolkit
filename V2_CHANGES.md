# Hyperscanning Toolkit 2.x: selectable connectivity measure

Version 2.0.0 adds a choice of how each channel pair's coupling is computed: Pearson
(optionally autocorrelation-corrected), wavelet transform coherence (WTC) or circular
correlation (CCorr). With the default configuration, the output is identical to version 1.0.0:
existing configs need no change.

It lives on its own branch, `v2`, built from `master` (1.0.0); `master` is unchanged. The
validation of 2.0.0 on the Chen et al. (2025) data is on the `validation/chen2025` branch
(`examples/chen2025/run_toolkit_v2.py` and `analysis/v2_*.py`); results are summarised below.

## 2.4.1: corrections after review

| File | Change |
|---|---|
| `hyperscanning_toolkit/graphs.py` | **`eigenvector_centrality` corrected**: computed within the largest connected component, NaN elsewhere. Before, every node of a graph without edges got 1/sqrt(N), bad channels and smaller components got about 0, and some graphs were blank because the iteration did not converge |
| `hyperscanning_toolkit/graphs.py`, `measures.py` | equally large components: the one with the largest sum of weights is used, so results no longer depend on node order; `n_largest_components` |
| `hyperscanning_toolkit/measures.py` | `average_clustering_weighted_usable`, `average_node_strength_usable`, `average_degree_usable`: bad channels left out |
| `hyperscanning_toolkit/methods.py` | n_eff is n when the inflation factor 1 + 2s is 0 or negative (it was an error, or 3) |
| `examples/3hyper_mother_infant/network_measures.py` | unusable channels are blank in the `_nodes.csv` tables |
| `examples/3hyper_mother_infant/aq_threshold_analysis.py` | **invalid test removed** (below) |
| `tests/test_review_fixes.py` | **new**: 11 tests |

In a default run (simulated data) only the column `eigenvector_centrality` differs from 2.4.0.

**AQ slopes against re-paired dyads (`p_real_vs_random`, 2.3.0 and 2.4.0): do not use.** The test
assumed that, without an AQ effect, real pairs behave like random ones. When real pairs are coupled,
their strengths also vary more, so real slopes vary more than re-paired ones. In simulations with
coupling but no AQ effect it was significant in 14-37% of tests. The 2.3.0 checks below did not
include coupling of real pairs that was unrelated to AQ. `p_real_vs_random` remains in
`real_vs_random_level.csv`, where it tests the mean level.

The replacement subtracts what each member shows with unrelated partners and fits the ordinary model.
Significant at .05, per condition, in 1,000 simulated studies each: no coupling 5.6-6.4%; coupling
unrelated to AQ 5.3-5.6%; AQ effect of the mother with every partner 5.3-5.6%; AQ effect on real pairs
only 83% in the affected condition. For thresholded strength see the limit in the example README.

## 2.4.0: separate edge rules per network, small-worldness, ROIs

| File | Change |
|---|---|
| `hyperscanning_toolkit/measures.py` | **new**: path length, weighted efficiency, local efficiency, small-world index, bipartite clustering / small-world / modularity, ROI averages |
| `hyperscanning_toolkit/config.py` | `thresholds.inter_use_p_value`, `intra_fdr`, `null_n_surrogates: 0`; `discovery.family_file`; `graphs.extended_measures`, `small_world_n_random`, `roi_file` |
| `hyperscanning_toolkit/connectivity.py`, `null_models.py`, `pseudo_dyads.py`, `pipeline.py` | use the above |
| `examples/3hyper_mother_infant/config_network_thresholds.yaml`, `network_measures.py` | **new**: the agreed rule, and one table per network and level |
| `examples/3hyper_mother_infant/aq_threshold_analysis.py` | specification `recommended`; families; density of the whole network; unusable channels are left out instead of counted as 0 |
| `tests/test_network_thresholds_and_measures.py` | **new**: 17 tests |

All options are off by default. The CSV tables and figures of a default run, and of a run with
pseudo-dyad thresholds and pseudo-dyad graphs, are byte-identical to 2.3.0 (simulated data).

Checks on simulated data (no real mother-infant data was used):
- Null thresholds equal a direct calculation from the raw files, without same-family pairs.
- Path length, efficiency, clustering and centralities equal networkx; bipartite modularity
  is at least that of an exhaustive search over partitions into up to 3 modules.
- Inter-brain graphs of 18 + 18 channels with 7-11% of edges kept: the bipartite small-world index
  could be computed in 64-93% of graphs, and the largest component held 50-66% of the channels.

## 2.3.0: threshold sensitivity and pseudo-dyad graphs

| File | Change |
|---|---|
| `hyperscanning_toolkit/pseudo_dyads.py` | **new**: inter-brain edges and node strengths of real pairs and pseudo-dyads, computed by one function with one set of settings; `graphs/pseudo_dyads/pair_summary.csv`, `node_metrics.csv` |
| `hyperscanning_toolkit/connectivity.py` | `thresholds.edge_rule: density` (strongest positive edges of each graph), `thresholds.edge_weight: fisher_z`; checks of these settings |
| `hyperscanning_toolkit/graphs.py` | `all_edges_strength`: node strength over all tested edges, with no selection |
| `hyperscanning_toolkit/config.py` | `thresholds.edge_rule`, `density`, `edge_weight`; `graphs.all_edges_strength`, `pseudo_dyads`, `pseudo_pair_level`, `pseudo_max_pairs`, `pseudo_seed` |
| `hyperscanning_toolkit/pipeline.py` | uses the above; warns when a graph has fewer positive edges than the density asks for |
| `examples/3hyper_mother_infant/aq_threshold_analysis.py` | **new** study script: AQ and node strength in real vs randomly re-paired dyads, for each edge specification |
| `tests/test_thresholds_and_pseudo_dyads.py` | **new**: 26 tests |

All options are off by default, and the output is then that of 2.2.0.

Checks on simulated data (no real mother-infant data was used):
- In 200 simulated studies in which the AQ effect did not depend on who was paired with whom, the
  re-pairing test gave p <= .05 in 7%, 2% and 3.5% of them (three conditions, 99 re-pairings).
- An AQ effect on a signal shared only by real partners was found in the right condition
  (p = .01, 199 re-pairings). An AQ effect on a task signal shared by everyone was significant in the ordinary
  mixed model (p < .001) but not against random dyads (p = .17).
- At a fixed density of 20% the first effect was missed (p = .21), as expected for a rule that
  removes differences in the amount of coupling.

## 2.2.0: combined two-brain graph

Graphs of one brain, or only of the links between two, cannot show whether the two brains form
shared modules. Version 2.2.0 adds:

| File | Change |
|---|---|
| `hyperscanning_toolkit/graphs.py` | `build_combined_graph`, `detect_communities` (greedy or Louvain, resolution, seed), `compute_combined_graph_metrics` (modularity, global efficiency, modules, mixed modules, `inter_within_ratio`); `valid_pair_density`, added as `density_valid_pairs` to every intra- and inter-brain `graph_metrics.csv` |
| `hyperscanning_toolkit/config.py` | new `graphs` section: `combined` (default false), `community_method`, `resolution`, `louvain_runs`, `seed` |
| `hyperscanning_toolkit/pipeline.py` | with `graphs.combined: true`, one combined graph per pair of participants, from the edges already computed; `graphs/combined/...` and `graphs/combined_graph_summary.csv` |
| `hyperscanning_toolkit/metadata.py` | graph settings in every `run_metadata.json` |
| `tests/test_combined_graph.py` | **new**: 7 tests |
| `README.md`, `CITATION.cff`, `_version.py` | documentation; version `2.2.0` |

With `graphs.combined` left false, outputs are those of 2.1.0 plus the `density_valid_pairs`
column. Check on the Chen et al. (2025) data: the combined graphs built from the validation's
effective-df edges give the same `inter_within_ratio`, modularity, global efficiency and number of
mixed modules as the validation's own analysis code (`examples/chen2025/analysis/combined_graph.py`)
for all 328 graphs (difference 0).

## 2.1.0: safeguards for measures without a p-value

The validation showed that circular correlation (CCorr) in short windows is high even for people
who never interacted, so its edges mean little without a null distribution. Version 2.1.0 adds:

| File | Change |
|---|---|
| `hyperscanning_toolkit/null_models.py` | **new**: per-edge thresholds for inter-brain edges from **pseudo-dyads** (participant 1 of one session with participant 2 of another session in the same group) or **circular-shift surrogates** (participant 2 shifted in time) |
| `hyperscanning_toolkit/config.py` | `thresholds.null_model`, `null_pair_level`, `null_percentile`, `null_n_surrogates`, `null_seed`, `null_min_shift`; `connectivity.ccorr_event_column`, `ccorr_event_pattern`, `ccorr_event_window` |
| `hyperscanning_toolkit/methods.py` | CCorr windows **locked to events** (one window per marker onset, k-th paired with k-th); `window_check()` **warns** when windows are shorter than one cycle at the band's low edge or, without a band, at the median frequency of the signal's power |
| `hyperscanning_toolkit/connectivity.py` | optional per-edge null thresholds; `null_threshold` column in the edge table when used |
| `hyperscanning_toolkit/pipeline.py` | loads all sessions first, computes pseudo-dyad thresholds per group (`null_thresholds/<group>/null_thresholds.csv`) or surrogate thresholds per session (in the graph folder); runs the window check once |
| `hyperscanning_toolkit/run_summary.py`, `metadata.py` | warnings in the run summary and in every `run_metadata.json`; all threshold settings recorded |
| `tests/test_ccorr_safeguards.py` | **new**: 14 tests |
| `README.md`, `CITATION.cff`, `_version.py` | documentation; version `2.1.0` |

```yaml
thresholds:
  r_threshold: 0.0
  null_model: pseudo_dyads      # "none" (default) | "pseudo_dyads" | "circular_shift"
  null_pair_level: dyad         # the discovery level that identifies the dyad
  null_percentile: 95
  null_n_surrogates: 282        # pseudo-dyads per group, or shifts per session
  null_seed: 20251208
connectivity:
  method: ccorr
  sampling_rate: 7.8125
  ccorr_event_column: marker    # instead of window_seconds: windows locked to events
  ccorr_event_pattern: "22"
  ccorr_event_window: [-2, 2]
```

Checks for 2.1.0:
- All 27 tests pass, including the 13 of 2.0.0 and the unchanged end-to-end test of 1.0.0.
  With the default settings the output is still identical to 1.0.0 (no extra columns or files).
- Event-locked CCorr equals a window-by-window computation to within 1e-12, and windows that
  run past the end of the table are dropped.
- On simulated data where everyone follows the same task signal and only real partners share
  a second signal, pseudo-dyad thresholds keep the partner edge in at least 5 of 6 dyads and
  the shared-task edge in at most 2. Circular-shift thresholds keep the partner edge and drop
  independent channels. Thresholds are identical on re-runs with the same seed.
- On the Chen et al. data (four task segments, 47 dyads, CCorr in consecutive 4-s windows,
  282 pseudo-dyads per segment, 95th percentile), the run printed the short-window warning
  (median frequency 0.021 Hz, a 47-s cycle) and kept 6.8% of real inter-brain edges, against
  6.9% in the separate pseudo-dyad analysis of the 2.0.0 validation. Run time 6 minutes.

## What changed in 2.0.0 relative to 1.0.0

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

- All 13 tests of 2.0.0 pass, including the unchanged end-to-end test of 1.0.0.
- **Pearson (default):** identical to toolkit 1.0.0 on real data. For Chen et al. dyad 1003,
  notouch_neg and touch_neg, all 400 inter-brain edges match: r, p and kept/not kept.
- **Effective df:** matches the direct formula, and keeps false positives near 5% on independent
  autocorrelated signals, where the uncorrected test exceeds 30%.
- **CCorr:** identical to HyPyP 0.6.2 `compute_sync(..., "ccorr", epochs_average=True)`,
  to within 1e-9.
- **WTC:** equals 1 for identical signals and is high for signals sharing a band-limited
  component. It is low for independent signals.

## Things to know before using WTC or CCorr

- Neither gives a p-value. Use `thresholds.null_model` (2.1.0) so that each inter-brain edge is
  judged against pseudo-dyads or surrogates rather than a fixed `r_threshold`.
- HyPyP's CCorr takes the **absolute value** per epoch before averaging. `ccorr_absolute: true`
  (default) matches that; `false` averages the signed value.
- In windows shorter than one cycle of the signal, CCorr is high for **unrelated** slow signals,
  because the phase of any slow signal simply advances within the window. 4-s windows of fNIRS
  are such windows. A test documents this, and from 2.1.0 the toolkit warns about it.
- CCorr windows are consecutive by default; from 2.1.0 they can be locked to events
  (`ccorr_event_column`, `ccorr_event_pattern`, `ccorr_event_window`).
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
