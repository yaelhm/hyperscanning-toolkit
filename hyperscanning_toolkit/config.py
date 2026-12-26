"""
Hyperscanning Toolkit

Copyright (c) 2026 Dr. Yael Hodaya Moshe.

Lead Developer:
    Dr. Yael Hodaya Moshe

Developed in collaboration with the Social Neuroscience Lab.

Scientific Supervision:
    Dr. Hila Gvirts
    Dr. Anat Dahan

This file is part of the Hyperscanning Toolkit.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import yaml


@dataclass
class ChannelConfig:
    """How to select signal/channel columns out of a loaded table.

    mode:
        "regex"    - columns whose name matches `pattern` are channels.
        "explicit" - `columns` is the exact list of channel names.
        "auto"     - every numeric column not in `exclude` is a channel.
    """

    mode: str = "auto"
    pattern: Optional[str] = None
    columns: Optional[List[str]] = None
    exclude: List[str] = field(default_factory=list)


@dataclass
class EpochingConfig:
    """How to restrict a loaded table to the rows of interest before connectivity is computed.

    mode:
        "none"         - use every row as-is.
        "fixed_window" - keep the first N rows that divide evenly into `window_size`-row blocks.
        "event_marker" - keep rows where `start_column`/`end_column` match a paired
                         start/end marker, e.g. StartEvent="NFB3", EndEvent="NFB3_End".
                         `start_pattern`/`end_pattern` are regexes; if both have a capturing
                         group, the captured values must match for the row to be kept.
    """

    mode: str = "none"
    start_column: Optional[str] = None
    end_column: Optional[str] = None
    start_pattern: Optional[str] = None
    end_pattern: Optional[str] = None
    window_size: Optional[int] = None


@dataclass
class DiscoveryConfig:
    """How to find participant files under a data root and label them.

    `session_glob` is a glob (relative to `root`) whose matched directories each
    represent one recording session; the directory's path parts relative to
    `root` are labelled left-to-right using `level_names`.

    `file_glob` finds participant files inside each session directory;
    `filename_subject_regex` pulls the subject/participant id out of each
    filename's stem (first capturing group).
    """

    root: str = "data"
    session_glob: str = "*/dyad_*/session_*"
    level_names: List[str] = field(default_factory=lambda: ["condition", "dyad", "session"])
    file_glob: str = "subject_*.xlsx"
    filename_subject_regex: str = r"subject_(\d+)"
    family_file: Optional[str] = None
    """v2.4: CSV with a column named after the pair level (e.g. dyad) and a column `family`.
    Pseudo-dyads are then never formed between two sessions of one family (siblings, repeat
    visits). It may hold other columns."""


@dataclass
class ThresholdConfig:
    """Edge thresholds.

    p_threshold, r_threshold: an edge is kept when value > r_threshold (and, for Pearson,
    p < p_threshold).

    null_model (v2.1): an extra, per-edge threshold for inter-brain edges taken from a null
    distribution, needed for measures without a p-value (WTC, CCorr):
        "none"          - no null threshold (default).
        "pseudo_dyads"  - participant 1 of one session paired with participant 2 of another
                          session that has the same values of every level except
                          `null_pair_level` (e.g. same condition, different dyad).
        "circular_shift"- participant 2's channels circularly shifted in time by a random
                          offset (between null_min_shift and 1 - null_min_shift of the length),
                          within the same session. Event markers are not shifted.
    An inter-brain edge is then kept only if its value also exceeds the `null_percentile`
    percentile of the same channel pair's null values. Intra-brain edges are not affected.
    null_n_surrogates: pseudo-dyads per group (sampled without replacement from all possible
    pairs if there are more), or shifts per session. null_seed fixes the random draws.

    edge_rule (v2.3): how edges are selected, applied to each intra- and inter-brain graph on its own:
        "significance"  - p_threshold / r_threshold / null_model as described above (default).
        "density"       - keep the strongest positive edges, `density` (0..1) of the channel pairs
                          with a finite value; p_threshold, r_threshold are not used. If a graph has
                          fewer positive edges than that, all of them are kept and a warning is given.
    edge_weight (v2.3): weight of a kept edge: "value" (the coupling value, default) or "fisher_z"
        (arctanh of it; "pearson" and "ccorr" only). It never changes which edges are kept.

    inter_use_p_value (v2.4): False = inter-brain edges are selected by r_threshold and the null
        threshold alone, without p_threshold (needs a null_model). Intra-brain edges still use
        p_threshold. Default True.
    intra_fdr (v2.4): True = intra-brain edges need a Benjamini-Hochberg corrected p-value below
        p_threshold, over all valid channel pairs of that graph (column p_fdr). Default False.
    null_n_surrogates may be 0 with "pseudo_dyads" (v2.4): all possible pseudo-dyads.
    """

    p_threshold: float = 0.05
    r_threshold: float = 0.0
    null_model: str = "none"
    null_percentile: float = 95.0
    null_n_surrogates: int = 200
    null_pair_level: Optional[str] = None
    null_seed: int = 0
    null_min_shift: float = 0.1
    edge_rule: str = "significance"
    density: Optional[float] = None
    edge_weight: str = "value"
    inter_use_p_value: bool = True
    intra_fdr: bool = False


@dataclass
class ConnectivityConfig:
    """How the coupling of each channel pair is computed (v2).

    method:
        "pearson" - Pearson's r with its p-value (default; identical to v1.0).
        "wtc"     - wavelet transform coherence, averaged over `frequency_band` and over time
                    inside the cone of influence. Values 0..1; no p-value.
        "ccorr"   - circular correlation of instantaneous phase (as in HyPyP). Values -1..1;
                    no p-value. With `window_seconds`, computed per window and averaged.

    sampling_rate:              Hz. Required for "wtc", and for "ccorr" with a band or windows.
    autocorrelation_correction: "pearson" only: "none" (default) or "effective_df".
    frequency_band:             [low, high] Hz. "wtc": band averaged over (required).
                                "ccorr": optional zero-phase band-pass before phase extraction.
    window_seconds:             "ccorr" only: non-overlapping window length (e.g. 4).
    ccorr_absolute:             "ccorr" only: True (default, as HyPyP) averages |r| over windows
                                (0..1); False averages the signed r (-1..1).
    ccorr_event_column,         "ccorr" only (v2.1): windows locked to events instead of
    ccorr_event_pattern,        consecutive windows. One window per onset of a marker in
    ccorr_event_window:         `ccorr_event_column` that fully matches the regex
                                `ccorr_event_pattern`, spanning `ccorr_event_window` = [start, end]
                                seconds around it (e.g. [-2, 2]). The k-th window of one
                                participant is paired with the k-th window of the other. Exclude
                                the marker column from the channels.

    Edge thresholds: for "pearson" an edge is kept when p < p_threshold and r > r_threshold.
    "wtc" and "ccorr" have no p-value, so an edge is kept when its value > r_threshold; use
    thresholds.null_model to set it from pseudo-dyads or surrogates.
    """

    method: str = "pearson"
    sampling_rate: Optional[float] = None
    autocorrelation_correction: str = "none"
    frequency_band: Optional[List[float]] = None
    window_seconds: Optional[float] = None
    ccorr_absolute: bool = True
    ccorr_event_column: Optional[str] = None
    ccorr_event_pattern: Optional[str] = None
    ccorr_event_window: Optional[List[float]] = None


@dataclass
class GraphConfig:
    """Graph outputs (v2.2).

    combined:         also build, for every pair of participants in a session, one combined
                      two-brain ("hyper-brain") graph: both participants' channels as nodes, with
                      the kept edges of both intra-brain graphs and of the inter-brain graph.
                      Written to graphs/combined/; off by default.
    community_method: "greedy" (Clauset-Newman-Moore, deterministic; default) or "louvain".
    resolution:       modularity resolution (1 = standard modularity; higher = smaller modules).
    louvain_runs:     "louvain" only: runs with seeds seed, seed+1, ...; the partition with the
                      highest modularity is kept.
    seed:             random seed for "louvain".

    all_edges_strength (v2.3): add three columns to every intra- and inter-brain node_metrics.csv,
                      computed from ALL tested edges of the node, kept or not, negative ones
                      included: n_all_edges, strength_all_edges_z (sum of Fisher z) and
                      mean_all_edges_z (their mean). "pearson" and "ccorr" only.
    pseudo_dyads (v2.3): also compute the inter-brain graph of pseudo-dyads (participant 1 of one
                      session with participant 2 of another session with the same value of every
                      level except `pseudo_pair_level`), with exactly the settings used for the
                      real pairs. Real and pseudo pairs are written together to graphs/pseudo_dyads/.
    pseudo_pair_level: the discovery level that identifies the dyad, e.g. "dyad".
    pseudo_max_pairs: pseudo-dyads per group; 0 (default) = all possible pairs.
    pseudo_seed:      random seed for drawing them when pseudo_max_pairs is smaller than that.

    extended_measures (v2.4): add path length, weighted efficiency, local efficiency and the
                      small-world index (bipartite versions for inter-brain graphs) to every
                      graph_metrics.csv and node_metrics.csv; see measures.py.
    small_world_n_random: random graphs per small-world index. `seed` fixes them.
    roi_file (v2.4):  CSV with the columns channel, roi. Every graph folder then also gets
                      roi_metrics.csv: node measures averaged over the usable channels of each ROI.
    """
    combined: bool = False
    community_method: str = "greedy"
    resolution: float = 1.0
    louvain_runs: int = 1
    seed: int = 0
    all_edges_strength: bool = False
    pseudo_dyads: bool = False
    pseudo_pair_level: Optional[str] = None
    pseudo_max_pairs: int = 0
    pseudo_seed: int = 0
    extended_measures: bool = False
    small_world_n_random: int = 100
    roi_file: Optional[str] = None

    def __post_init__(self):
        if self.community_method not in ("greedy", "louvain"):
            raise ValueError(f"graphs.community_method must be 'greedy' or 'louvain', got {self.community_method!r}")
        if self.resolution <= 0:
            raise ValueError("graphs.resolution must be > 0")
        if int(self.small_world_n_random) < 1:
            raise ValueError("graphs.small_world_n_random must be at least 1")


@dataclass
class ToolkitConfig:
    channels: ChannelConfig = field(default_factory=ChannelConfig)
    epoching: EpochingConfig = field(default_factory=EpochingConfig)
    discovery: DiscoveryConfig = field(default_factory=DiscoveryConfig)
    thresholds: ThresholdConfig = field(default_factory=ThresholdConfig)
    connectivity: ConnectivityConfig = field(default_factory=ConnectivityConfig)
    graphs: GraphConfig = field(default_factory=GraphConfig)
    output_dir: str = "outputs"
    config_path: Optional[str] = None
    """Path this config was loaded from, if any (set by from_yaml). None if built via from_dict."""

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ToolkitConfig":
        data = dict(data or {})
        return cls(
            channels=ChannelConfig(**data.get("channels", {})),
            epoching=EpochingConfig(**data.get("epoching", {})),
            discovery=DiscoveryConfig(**data.get("discovery", {})),
            thresholds=ThresholdConfig(**data.get("thresholds", {})),
            connectivity=ConnectivityConfig(**data.get("connectivity", {})),
            graphs=GraphConfig(**(data.get("graphs") or {})),
            output_dir=data.get("output_dir", "outputs"),
        )

    @classmethod
    def from_yaml(cls, path: Union[str, Path]) -> "ToolkitConfig":
        """Load a config from YAML. Relative `discovery.root` and `output_dir`
        paths in the file are resolved relative to the config file's own
        directory (not the current working directory), so a config works the
        same regardless of where the CLI is invoked from.
        """
        path = Path(path)
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        cfg = cls.from_dict(data)

        base_dir = path.resolve().parent
        cfg.discovery.root = str(_resolve_relative(cfg.discovery.root, base_dir))
        cfg.output_dir = str(_resolve_relative(cfg.output_dir, base_dir))
        if cfg.discovery.family_file:
            cfg.discovery.family_file = str(_resolve_relative(cfg.discovery.family_file, base_dir))
        if cfg.graphs.roi_file:
            cfg.graphs.roi_file = str(_resolve_relative(cfg.graphs.roi_file, base_dir))
        cfg.config_path = str(path.resolve())
        return cfg


def _resolve_relative(value: str, base_dir: Path) -> Path:
    p = Path(value)
    return p if p.is_absolute() else (base_dir / p).resolve()
