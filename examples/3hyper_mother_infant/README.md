# Example: 3HYPER mother-infant fNIRS hyperscanning

Worked example of pointing the generic `hyperscanning_toolkit` package at the
3HYPER mother-infant dataset. Nothing in here is imported by the toolkit
itself; it exists to show how this dataset gets adapted.

See `3HYPER_Dataset_Documentation.md` (provided alongside the dataset, not
part of this repo) for the full description of the source files. Two things
in that documentation are worth calling out explicitly here because they
affect this adapter:

- **Two undocumented files.** Alongside the two files the documentation
  names (`baby_HBO_HBR.mat`, `MOM_HBO_HBR.mat`), the actual data drop also
  included `Baby_HBR_condition.mat` and `MOM_HBR_condition.mat`. These
  aren't mentioned in the documentation, but they exactly fill the HbR gaps
  in the two main files (no overlap, no duplication) — later-batch subjects
  are HbO-only in the main files and get their HbR from these two. The
  adapter reads all four; using only the two documented files would silently
  produce HbO-only data for most later-batch dyads.
- **Zero-padded IDs.** The mother file uses 4-digit IDs for some dyads
  (`MOM0100_...`) while the infant file uses 3-digit IDs for the same dyads
  (`Baby100_...`). The adapter normalizes every ID to a plain integer before
  building output paths, so `0100` and `100` collapse into the same
  `dyad_100` — otherwise those 3 dyads would silently split into two
  half-empty "dyads" each.

## 1. Reshape the .mat files into the toolkit's expected layout

```bash
python reshape_mat_to_csv.py \
    --baby-hbo-hbr "<path to baby_HBO_HBR.mat>" \
    --mom-hbo-hbr "<path to MOM_HBO_HBR.mat>" \
    --baby-hbr-condition "<path to Baby_HBR_condition.mat>" \
    --mom-hbr-condition "<path to MOM_HBR_condition.mat>"
```

This writes, by default, to `../../data`:

```
data/
└── dyad_<ID>/
    └── condition_<E|F|I>/
        ├── subject_baby.csv   # HbO_CH1..HbO_CH18, HbR_CH1..HbR_CH18 (whichever chromophores exist)
        └── subject_mom.csv
```

and prints + saves a validation report (default
`../../outputs/3hyper_mother_infant/3hyper_reshape_report.md`) listing
discovered dyads, matched mother-baby pairs, missing participants, missing
conditions, missing chromophores, and every file written.

Expect a handful of genuine gaps reflecting real data-collection issues
(not adapter bugs) — e.g. dyads with a session that was never fully
recorded end up missing the Elicited/Instructed condition for both roles.
Check the report rather than assuming full coverage.

## 2. Run the generic toolkit against the reshaped data

Everything dataset-specific lives in `config.yaml`: the `HbO_CH<N>` channel
regex, `epoching.mode: none` (the `.mat` arrays are already condition-segmented,
so there's nothing left to epoch), and the `dyad/condition` folder layout.

```bash
pip install -e ../..
python -m hyperscanning_toolkit --config config.yaml run
```

Swap the channel `pattern` to `^HbR_CH\d+$` to re-run the same reshaped CSVs
against HbR instead of HbO — no need to re-run the adapter.

## 3. AQ and inter-brain node strength: random dyads and alternative thresholds

```bash
python aq_threshold_analysis.py --config config.yaml --participants participants.csv --output ../../outputs/aq_thresholds
```

`participants.csv` has one row per dyad with the columns `dyad`, `AQ`, `infant_age` and
`infant_sex` (0/1). It holds personal data: keep it out of the repository. Add
`--roi-map rois.csv` (columns `channel`, `roi`) to average channels within ROI.

The script runs the original threshold, Fisher z weights, the autocorrelation-corrected
threshold, densities of 10-50% and "all edges", and (2.4) the agreed rule `recommended`, then tests whether the AQ slope is
specific to real pairs: the same model is fitted to each real pair's strength minus the value its two
members show with unrelated partners (changed in 2.4.1).

| Output | Content |
|---|---|
| `aq_slopes.csv` | AQ slope per node and condition, 95% CI and `p_wald`; the slope after removing what unrelated partners show (`slope_vs_unrelated`, `p_vs_unrelated`); BH-corrected values; `pct_zero` = share of dyads whose node strength is 0 |
| `aq_condition_interaction.csv` | AQ x Condition test |
| `real_vs_random_level.csv` | mean node strength, real vs random |
| `edges_kept.csv` | percentage of edges kept per graph and condition |
| `intra_node_strength.csv` | intra-brain node strengths of every run, for the intra-brain models |

Mother-side and infant-side nodes are reported separately, and the BH correction covers all
nodes and conditions of one side within one specification. The density of the whole network is
tested as well (`whole network`). Unusable channels are left out, not counted as 0 (changed in 2.4). The confidence intervals are Wald
intervals; use the R (lmerTest) model for the tables of the paper.

## 4. All graph measures with separate inter- and intra-brain thresholds (2.4)

`config_network_thresholds.yaml` holds the rule:

- **Inter-brain:** positive and above the 95th percentile of the same channel pair over all
  unrelated mother-infant pairs in the same task.
- **Intra-brain** (mother and infant separately): positive and p < .05 after correcting the degrees
  of freedom for autocorrelation.
- No FDR over channel pairs, and no combined ("hyper-brain") network.

1. Make `rois.csv` with the columns `channel` (e.g. `HbO_CH1`) and `roi`.
2. Make `families.csv` with the columns `dyad` and `family`, one row per dyad. Repeat visits and
   siblings share a family. Keep it out of the repository.
3. Compute the measures:

```bash
python network_measures.py --config config_network_thresholds.yaml --roi-map rois.csv --families families.csv --output ../../outputs/network_measures
```

4. Compare the AQ effect in real and random dyads. `participants.csv` is as in section 3, plus the
   column `family`:

```bash
python aq_threshold_analysis.py --config config_network_thresholds.yaml --participants participants.csv --roi-map rois.csv --specs recommended --output ../../outputs/aq_recommended
```

| Output of step 3 | Content |
|---|---|
| `intra_mother_graph.csv`, `intra_infant_graph.csv`, `inter_graph.csv` | one row per dyad and condition: density, efficiency, path length, modularity, small-world index and the other graph measures |
| `..._nodes.csv` | one row per channel |
| `..._roi.csv` | one row per ROI. In the inter-brain tables `side` is `mother` or `infant` |
| `edges_kept.csv` | percentage of edges kept per network and condition |

The column `specification` is `main`, or `edge_fdr` for the intra-brain sensitivity analysis with
FDR over channel pairs. `strength_all_edges_z` and `mean_all_edges_z` are node strength over all
connections (Fisher z), with no threshold. The main README lists the measures that are 0 by
construction in an inter-brain network: do not test or interpret those.

- In the `_nodes.csv` tables an unusable channel is blank, not 0.
- For whole-network clustering use `average_clustering_usable` (unweighted) or
  `average_clustering_weighted_usable`; `average_clustering_coefficient` counts bad channels as 0.
- For the comparison with unrelated partners, rely on `all_edges_z` in `aq_slopes.csv`. With
  thresholded strength, `p_vs_unrelated` can still be significant when AQ only changes how strongly
  a mother responds to the shared task (7% of simulated studies with a moderate task signal and
  45% with a strong one, against 5% with all edges).
