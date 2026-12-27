# Hyperscanning Toolkit

**Version 2.4.1** — version 2.0 added a choice of connectivity measure:
Pearson (as in 1.0.0, optionally with an autocorrelation correction), wavelet transform
coherence (WTC) or circular correlation (CCorr). Version 2.1 adds safeguards for measures
without a p-value: per-edge thresholds from pseudo-dyads or surrogates, CCorr windows locked to
events, and a warning when CCorr windows are too short. Version 2.2 adds the combined two-brain
("hyper-brain") graph with its module measures, and density over valid channel pairs. Version 2.3
adds density thresholds, Fisher z weights, node strength without edge selection, and inter-brain
graphs of pseudo-dyads (see [Threshold sensitivity](#threshold-sensitivity-and-pseudo-dyad-graphs)). Version 2.4 lets inter- and
intra-brain graphs use different edge rules and adds small-worldness, path length, local
efficiency and ROI averages (see [Separate rules](#separate-rules-for-inter--and-intra-brain-graphs)). With the
default settings the output is identical to version 1.0.0, apart from one added column. See [Connectivity measures](#connectivity-measures)
and `V2_CHANGES.md`.

A config-driven pipeline for building inter-brain (dyadic) and intra-brain
functional connectivity graphs from hyperscanning timeseries data. The core
package makes no assumptions about signal modality (fNIRS, EEG, ECG, GSR, ...),
epoch/marker scheme, or folder layout — every dataset-specific detail lives in
one YAML config file.

See [`examples/3hyper_mother_infant/`](examples/3hyper_mother_infant/) for a
full worked example (a mother-infant fNIRS hyperscanning dataset) including
the adapter script and config that reproduce it.

## Pipeline Overview

The toolkit provides an end-to-end workflow from fNIRS hyperscanning data organization and quality inspection to epoch extraction, inter- and intra-brain graph construction, network metrics, adjacency matrices, and visualizations.

![Hyperscanning Toolkit pipeline](pipeline_overview.png)

## Install

```bash
pip install -e .
```

## Basic usage example

```python
from hyperscanning_toolkit.config import ToolkitConfig
from hyperscanning_toolkit.pipeline import run_all

cfg = ToolkitConfig.from_yaml("config.yaml")
result = run_all(cfg)          # runs inspect -> extract -> graphs

print(result["summary"].render())   # human-readable run summary
result["intra"]                      # DataFrame of intra-brain graph metrics
result["inter"]                      # DataFrame of inter-brain graph metrics
```

## CLI usage

```bash
python -m hyperscanning_toolkit --config config.yaml run     # inspect -> extract -> graphs
python -m hyperscanning_toolkit --config config.yaml inspect  # just scan channels/rows per file
python -m hyperscanning_toolkit --config config.yaml extract  # just apply epoching, write cleaned CSVs
python -m hyperscanning_toolkit --config config.yaml graphs   # just build graphs from cleaned CSVs
python -m hyperscanning_toolkit --version                     # print the installed toolkit version
```

Every run prints its version banner first and ends with a run summary
(sessions discovered/processed/skipped, participant files, graphs built,
failed correlations, all-NaN files, constant channels, duplicate subjects
skipped, total runtime). Every individual graph's output folder also gets a
`run_metadata.json` — toolkit version, git commit, timestamp, the exact
command and config file used, the connectivity method and thresholds, the
channels tested, and the Python/numpy/scipy/networkx/pandas versions — so any
single graph's folder is self-describing for reproducibility even in
isolation.

Pointing the toolkit at a new dataset means writing a new `config.yaml` —
no source changes. See `hyperscanning_toolkit/config.py` for the full schema;
in short:

```yaml
channels:
  mode: auto            # "auto" (all numeric cols) | "regex" | "explicit"
  # pattern: "^EEG_.*$"
  # columns: [ch1, ch2]
  exclude: []            # numeric columns to skip in "auto" mode

epoching:
  mode: none             # "none" | "fixed_window" | "event_marker"
  # window_size: 100
  # start_column: StartEvent
  # end_column: EndEvent
  # start_pattern: "^EPOCH(\\d+)$"
  # end_pattern: "^EPOCH(\\d+)_END$"

discovery:
  root: data
  session_glob: "*/dyad_*/session_*"   # one glob match = one recording session
  level_names: [condition, dyad, session]  # labels for each path segment matched above
  file_glob: "subject_*.xlsx"
  filename_subject_regex: "subject_(\\d+)"

thresholds:
  p_threshold: 0.05
  r_threshold: 0.0
  # null_model: none                   # "none" | "pseudo_dyads" | "circular_shift" (inter-brain edges)
  # null_pair_level: dyad              # pseudo_dyads: the level that identifies the dyad
  # null_percentile: 95                # edge kept above this percentile of its null values
  # null_n_surrogates: 200             # pseudo-dyads per group, or shifts per session
  # null_seed: 0
  # edge_rule: significance            # "significance" | "density" (strongest edges of each graph)
  # density: 0.2                       # with edge_rule: density
  # edge_weight: value                 # "value" | "fisher_z" (pearson, ccorr)
  # inter_use_p_value: true            # false = inter-brain edges by the null threshold alone
  # intra_fdr: false                   # true = FDR over the channel pairs of each intra-brain graph

connectivity:            # optional; omitted = Pearson exactly as in 1.0.0
  method: pearson        # "pearson" | "wtc" | "ccorr"
  # autocorrelation_correction: none   # pearson only: "none" | "effective_df"
  # sampling_rate: 7.8125              # Hz; needed for wtc, and for ccorr with a band or windows
  # frequency_band: [0.02, 0.1]        # wtc: band averaged over; ccorr: optional band-pass
  # window_seconds: 4                  # ccorr only
  # ccorr_absolute: true               # ccorr only; true = |r| per window, as HyPyP
  # ccorr_event_column: marker         # ccorr only: windows locked to events in this column
  # ccorr_event_pattern: "22"          #   marker values (regex) whose onsets start a window
  # ccorr_event_window: [-2, 2]        #   seconds around each onset

output_dir: outputs
```

### Threshold sensitivity and pseudo-dyad graphs

Added in 2.3; all off by default.

| Setting | What it does |
|---|---|
| `thresholds.edge_rule: density` with `thresholds.density: 0.2` | keeps the strongest positive 20% of the valid channel pairs, separately in each intra- and inter-brain graph; p-values are not used |
| `thresholds.edge_weight: fisher_z` | weights kept edges by Fisher z; the kept edges do not change |
| `graphs.all_edges_strength: true` | adds node strength over **all** tested edges, negative ones included, to `node_metrics.csv` (`strength_all_edges_z`, `mean_all_edges_z`) |
| `graphs.pseudo_dyads: true` with `graphs.pseudo_pair_level: dyad` | computes real pairs and pseudo-dyads with identical settings: `graphs/pseudo_dyads/pair_summary.csv` and `node_metrics.csv` |

`graphs.pseudo_dyads` and `thresholds.null_model: pseudo_dyads` answer different questions. The
first leaves the real graphs as they are and lets you test whether a graph result differs between
real and unrelated pairs. The second decides which single edges of the real graphs to keep.

- Fixing the density removes real differences between dyads in how much coupling there is, so an
  effect on overall coupling can disappear under it.
- Pseudo-dyads that share a person are not independent; do not count them as extra participants.
  Re-pairing can test whether the mean level of real pairs exceeds chance. It is **not** a valid test
  of a between-dyad predictor (see `V2_CHANGES.md`, 2.4.1).

### Separate rules for inter- and intra-brain graphs

Added in 2.4; all off by default. An inter-brain edge can be judged against unrelated pairs, but
an intra-brain edge cannot, because both channels belong to one person.

| Setting | What it does |
|---|---|
| `thresholds.inter_use_p_value: false` with `null_model: pseudo_dyads` | an inter-brain edge is kept when it is above `r_threshold` and above its null threshold; the p-value is ignored. Intra-brain edges still use `p_threshold` |
| `thresholds.null_n_surrogates: 0` | the null uses all unrelated pairs |
| `discovery.family_file` | CSV with the pair level (e.g. `dyad`) and `family`: sessions of one family are never treated as unrelated, in the null thresholds and in `graphs.pseudo_dyads` |
| `thresholds.intra_fdr: true` | Benjamini-Hochberg over the channel pairs of each intra-brain graph |
| `graphs.extended_measures: true` | the measures below, in `graph_metrics.csv` and `node_metrics.csv` |
| `graphs.roi_file` | CSV with `channel`, `roi`: adds `roi_metrics.csv`, node measures averaged over the usable channels of each ROI |

| Measure | Intra-brain | Inter-brain |
|---|---|---|
| Density, node strength, degree, global efficiency, path length, betweenness, closeness | yes | yes |
| Eigenvector centrality | yes, within the largest connected part; NaN elsewhere | not advised: most channels are usually outside the largest part |
| Clustering, transitivity, local efficiency | yes | **0 by construction** (no triangles). Use `bipartite_clustering_coefficient`, `bipartite_clustering` |
| Small-world index | `small_world_index` | undefined. `bipartite_small_world_index` is a bipartite analogue, a different quantity |
| Modularity | `modularity` | `bipartite_modularity` (Barber 2007) |

- `global_efficiency_weighted`, `characteristic_path_length_weighted`, `betweenness_centrality_weighted`,
  `closeness_centrality_weighted` and `local_efficiency_weighted` use 1 / weight as the distance.
  The older `betweenness_centrality` and `closeness_centrality` use the weight itself, so a
  stronger edge counts as **longer**; they are unchanged for comparability. Prefer the new columns.
- `density`, `average_node_strength`, `average_degree`, `average_clustering_coefficient` and
  `global_efficiency` divide by all channels, bad ones included. Use `density_valid_pairs`,
  `average_node_strength_usable`, `average_degree_usable`, `average_clustering_usable`
  (unweighted) or `average_clustering_weighted_usable`, and `global_efficiency_usable`.
- The Pearson p-value is two-sided and only positive edges are kept, so p < .05 is a one-sided
  test at .025: about 2.5% of truly absent intra-brain edges are kept, against about 5% for an
  inter-brain edge above the 95th null percentile.
- Path length, small-worldness and eigenvector centrality describe the largest connected
  component; report `largest_component_share` with them. `n_largest_components` above 1 means a
  tie, settled by the largest sum of weights. A blank small-world index means it could not be computed.
- The small-world index compares each graph with `small_world_n_random` random graphs that have the
  same node degrees. It is noisy for sparse graphs of few channels.

## Connectivity measures

| `method` | Value per channel pair | p-value | Edge kept when | Required settings |
|---|---|---|---|---|
| `pearson` (default) | Pearson's r | yes | p < `p_threshold` and r > `r_threshold` | none |
| `pearson` + `autocorrelation_correction: effective_df` | Pearson's r | yes, from an effective sample size (Bartlett; Pyper & Peterman), column `n_eff` | as above | none |
| `wtc` | wavelet transform coherence (Morlet ω0 = 6; Torrence & Compo 1998, Grinsted et al. 2004), mean over `frequency_band` and over time inside the cone of influence; 0..1 | no | value > `r_threshold` | `sampling_rate`, `frequency_band` |
| `ccorr` | circular correlation of instantaneous (Hilbert) phase, as in HyPyP; per `window_seconds` window, or per event-locked window, and averaged; 0..1 with `ccorr_absolute: true` | no | value > `r_threshold` | `sampling_rate` if a band or windows are set |

With `thresholds.null_model` set, an inter-brain edge must also exceed its own null threshold
(see [Thresholds from pseudo-dyads or surrogates](#thresholds-from-pseudo-dyads-or-surrogates)).

Notes:
- `raw_r` in the edge tables holds the value of whichever measure was used; `run_metadata.json`
  records `connectivity_method` and all `connectivity_parameters`.
- WTC and CCorr have no analytic p-value. Set `thresholds.null_model` so that each inter-brain
  edge is judged against a null distribution, rather than relying on a fixed `r_threshold`.
- CCorr in short windows is high even for unrelated slow signals: within a window shorter than
  one cycle, the phase of any slow signal simply advances, so independent signals correlate.
  HyPyP also takes |r| per window. The toolkit prints a warning, repeats it in the run summary
  and writes it to every `run_metadata.json` (`warnings`) when the windows are shorter than one
  cycle at the band's low edge or, without a band, at the median frequency of the signal's power.
- CCorr windows are consecutive fixed-length windows by default. For windows locked to events
  (e.g. 4 s around picture onset), set `ccorr_event_column`, `ccorr_event_pattern` and
  `ccorr_event_window`: one window starts at each onset of a matching marker (a marker held over
  several rows counts once), and the k-th window of one participant is paired with the k-th of
  the other. Windows that would run past the table's ends are dropped; `n_windows` records how
  many were used. Exclude the marker column from the channels (e.g. `channels.exclude`).
- `wtc` and `ccorr` treat a channel with any missing value as unusable (value NaN), as
  Pearson does.
- Segments that join separate pieces of recording end to end: WTC and CCorr windows can span
  the joins. Prefer one table per continuous piece where the design allows it.

### Thresholds from pseudo-dyads or surrogates

`thresholds.null_model` gives every inter-brain edge its own threshold, the `null_percentile`
percentile of the same channel pair's values in a null distribution:

- `pseudo_dyads`: participant 1 of one session is paired with participant 2 of another session
  that has the same values of every level except `null_pair_level` (e.g. the same condition,
  another dyad). Pseudo-dyads keep each person's signal, the task timeline and the responses to
  shared events, and remove only the partner, so they are the right control when partners do
  the same task at the same time. Up to `null_n_surrogates` pseudo-dyads are drawn per group;
  thresholds are written to `null_thresholds/<group>/null_thresholds.csv`.
- `circular_shift`: participant 2's channels are shifted in time by a random offset (between
  `null_min_shift` and 1 − `null_min_shift` of the length), `null_n_surrogates` times per
  session. This keeps each signal's spectrum and autocorrelation but also removes alignment to
  shared events, so it does not control for a shared task. Thresholds are written to the graph's
  folder (`null_thresholds.csv`).

The edge table then has a `null_threshold` column. Intra-brain edges are not affected. Draws
depend only on `null_seed` and the group or session, so re-runs give the same thresholds. A null
pair runs the same computation as a real one, so WTC with many surrogates is slow.

### Combined two-brain graph (2.2)

The inter-brain graph holds only edges between the two participants, and each intra-brain graph
only edges within one. The combined graph puts both participants' channels in one graph with the
kept edges of all three, so community detection can find modules that span both brains:

```yaml
graphs:
  combined: true              # default false
  community_method: greedy    # "greedy" (deterministic; default) | "louvain"
  resolution: 1.0             # higher = smaller modules
  louvain_runs: 1             # louvain only: best of n runs (by modularity)
  seed: 0
```

Per pair of participants, `graphs/combined/<levels>/subject_a_vs_subject_b/` holds
`edge_table.csv` (each edge marked `inter` or `within`), `modules.csv`, `adjacency_matrix.csv`,
`node_metrics.csv`, `graph_metrics.csv` and `run_metadata.json`; `graphs/combined_graph_summary.csv`
has one row per pair. Measures: modularity, global efficiency, number of modules, modules
containing both participants (`n_mixed_modules`, `mixed_module_share`), and
`inter_within_ratio` = inter-brain edges inside modules / within-brain edges inside modules.
Channels whose pairs could not be computed (e.g. an all-NaN channel) are left out as nodes.
No coupling value is computed twice: the combined graph reuses the intra- and inter-brain edges.

Module measures depend on the edge test and the community method; report both, and compare with
pseudo-dyads. On the Chen et al. (2025) data a touch effect on `inter_within_ratio` appeared with
effective-df edges and greedy modules but not with weighted graphs or a fixed share of edges per
graph (see `examples/chen2025/analysis/hyperbrain_robustness.py` on `validation/chen2025`).

Every intra- and inter-brain `graph_metrics.csv` now also has `density_valid_pairs`: kept edges
divided by the channel pairs that have a value, so a bad channel does not count as missing edges
(`density` is unchanged).

### Run time

Pearson and CCorr take well under a millisecond per channel pair. WTC takes about 0.03–0.15 s
per pair (a few thousand samples, 0.02–0.1 Hz band), so two 20-channel participants (780 pairs)
take about 0.5–2 minutes per session. For hundreds of sessions, split the data into several
`session_glob` patterns and run them in parallel.

### Validation

On the Chen et al. (2025) social-touch fNIRS dataset (47 dyads, OSF sm7yt), version 2.0.0:
- **Pearson** with the effective-df correction reproduced all 146,640 edges of the 1.0.0-based
  analysis exactly (r, p and kept/not kept).
- **CCorr** in 4-s windows over whole task segments gave very high values in real dyads and in
  pseudo-dyads alike (Fisher z 1.45 vs 1.44, r ≈ 0.90), and the touch increase was the same in
  both (+0.013 z). With pseudo-dyad thresholds, only the combined two-brain graph differed
  from pseudo-dyads.
- **WTC** (0.02–0.1 Hz) was higher in real dyads than in pseudo-dyads (mean coherence 0.344 vs
  0.337; inter-brain edges kept 8.3% vs 5.3%; both p ≤ .0001), with no touch effect.

Scripts and full results are on the `validation/chen2025` branch (`examples/chen2025/`).

## Input and output overview

**Input:** one CSV/XLSX file per participant per session, containing a time
column-free table of numeric signal channels (plus, optionally, epoch/event
marker columns) — see the `config.yaml` schema above for how a dataset's
folder layout, channel columns, and epoching scheme are described without
touching any code.

**Output**, written under `output_dir`:
- `channel_inspection/valid_channels_all_sessions.csv` — one row per file scanned.
- `cleaned_epochs/*.csv` — one epoched CSV per participant/session, plus `epoch_summary.csv`.
- `graphs/{inter,intra}/.../` — per-graph `adjacency_matrix.csv`, `edge_table.csv`,
  `all_tested_edges.csv`, `graph_metrics.csv`, `node_metrics.csv`, `graph.png`,
  and `run_metadata.json`, plus dataset-wide `graphs/{inter,intra}_graph_summary.csv`.
- `graphs/combined/.../` and `graphs/combined_graph_summary.csv` — with `graphs.combined: true`.

## Pipeline stages

1. **inspect** — scans `discovery.root` for session folders/participant files
   and reports channel counts per file
   (`outputs/channel_inspection/valid_channels_all_sessions.csv`).
2. **extract** — applies the configured epoching strategy per file and writes
   cleaned CSVs (`outputs/cleaned_epochs/`).
3. **graphs** — computes connectivity (Pearson by default; WTC or CCorr if configured) between every pair
   of channels (within a participant for intra-brain, across each pair of
   participants in a session for inter-brain), thresholds by
   `p_threshold`/`r_threshold`, and writes adjacency matrices, edge tables,
   node/graph-level metrics (degree, centrality, density, clustering,
   modularity, global efficiency, ...) and a graph visualization per
   participant/pair, plus `outputs/graphs/{inter,intra}_graph_summary.csv`
   across the whole dataset.

## Package layout

```
hyperscanning_toolkit/
├── _version.py        # single source of truth for the version string
├── config.py           # YAML config schema
├── discovery.py         # generic file discovery + cleaned-filename encoding + duplicate-subject detection
├── channels.py          # channel/column selection
├── epoching.py           # epoch-extraction strategies
├── connectivity.py       # pairwise connectivity tables + thresholding
├── methods.py            # connectivity measures: pearson (+ effective df), wtc, ccorr
├── null_models.py        # per-edge null thresholds: pseudo-dyads, circular-shift surrogates
├── graphs.py              # graph construction, metrics, visualization
├── diagnostics.py         # constant-channel / all-NaN-file detection (reporting only, no math change)
├── run_summary.py         # aggregate run counters + human-readable summary
├── metadata.py             # run_metadata.json generation (versions, environment, config, timestamps)
├── pipeline.py             # orchestration (inspect / extract / graphs / run)
└── cli.py                  # `python -m hyperscanning_toolkit`
```

## Tests

```bash
python -m pytest tests/
```

`tests/test_connectivity_methods.py` checks each measure (Pearson against scipy, the
effective-df formula, CCorr against HyPyP, WTC on synthetic coupled signals) and runs the
pipeline once per measure. `tests/test_combined_graph.py` checks that the combined graph finds a
module shared by both brains, its measures, bad-channel handling and the pipeline outputs.
`tests/test_ccorr_safeguards.py` checks the short-window warning,
event-locked windows against a window-by-window computation, and that pseudo-dyad thresholds keep
partner-specific coupling but not coupling from a shared task. `tests/test_pipeline.py` runs the full pipeline against a synthetic dataset
with made-up column names and epoch markers, to confirm the toolkit isn't
secretly fNIRS-specific. `tests/test_thresholds_and_pseudo_dyads.py` checks the density rule, Fisher z
weights, strength over all edges, pseudo-dyad graphs against a direct computation, and the mixed
model of the mother-infant study script.

## Status

Implemented: config-driven channel selection, pluggable epoching, generic
file discovery, a choice of connectivity measure (Pearson, Pearson with
effective-df correction, wavelet transform coherence, circular correlation),
inter/intra-brain graph construction with node/graph metrics
and visualization, CLI.

Implemented in 2.1: per-edge null thresholds from pseudo-dyads or circular-shift
surrogates; event-locked windows for circular correlation; a warning for circular
correlation in windows shorter than one cycle of the signal.

Implemented in 2.2: the combined two-brain graph with module measures (greedy or Louvain);
density over valid channel pairs. On the Chen et al. (2025) data the combined-graph measures
equal those of the validation's own analysis code for all 328 graphs.

Planned: further connectivity measures (e.g. mutual information); N-participant hyperbrain graphs (currently pairwise-only); statistical
group comparisons.

## Citation

If you use the Hyperscanning Toolkit in your research, please cite the accompanying preprint:

Moshe, Y. H., Sharma, M., Dahan, A., & Gvirts, H. (2026).
*From Channel-Pair Connectivity to Brain Networks: An Open Graph Theoretical
Pipeline for fNIRS Hyperscanning*. bioRxiv.
https://doi.org/10.64898/2026.08.25.746918

If you would also like to cite the software directly, please use the metadata
provided in [`CITATION.cff`](CITATION.cff):

Moshe, Y. H. (2026). *Hyperscanning Toolkit* (Version 2.2.0) [Computer software].
https://github.com/yaelhm/hyperscanning-toolkit

## Development and attribution

### Lead Developer

**Dr. Yael Hodaya Moshe**

Responsible for the software architecture, pipeline design, Python
implementation, testing, documentation, releases, and maintenance of the
toolkit.

### Scientific Supervision

- Dr. Hila Gvirts
- Dr. Anat Dahan

Developed in collaboration with the Social Neuroscience Lab as part of an
academic research collaboration.

See [`AUTHORS.md`](AUTHORS.md) for the full contributor list.

## License


This project is released under the MIT License.
See the LICENSE file for details.
