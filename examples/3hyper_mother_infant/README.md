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
threshold, densities of 10-50% and "all edges", then compares the AQ slope in real pairs with
1,000 random one-to-one re-pairings of mothers and infants.

| Output | Content |
|---|---|
| `aq_slopes.csv` | AQ slope per node and condition, 95% CI, random-dyad range, `p_real_vs_random` and its BH-corrected value; `pct_zero` = share of dyads whose node strength is 0 |
| `aq_condition_interaction.csv` | AQ x Condition test |
| `real_vs_random_level.csv` | mean node strength, real vs random |
| `edges_kept.csv` | percentage of edges kept per graph and condition |
| `intra_node_strength.csv` | intra-brain node strengths of every run, for the intra-brain models |

Mother-side and infant-side nodes are reported separately, and the BH correction covers all
nodes and conditions of one side within one specification. The confidence intervals are Wald
intervals; use the R (lmerTest) model for the tables of the paper.
