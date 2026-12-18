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

---

v2: the coupling measure is selectable (ConnectivityConfig; see methods.py).
With the default configuration (method "pearson", no correction) the output is identical to
toolkit v1.0. Column "raw_r" holds the coupling value of whichever measure was used.
"""

from __future__ import annotations

from itertools import combinations
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .config import ConnectivityConfig, ThresholdConfig
from .methods import make_method

EDGE_COLUMNS = ["source", "target", "weight", "raw_r", "p_value", "significant"]


def _finalize_edge_table(all_edges: list, thresholds: ThresholdConfig, uses_p: bool,
                         null_thresholds: Optional[Dict[Tuple[str, str], float]] = None
                         ) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if not all_edges:
        empty = pd.DataFrame(columns=EDGE_COLUMNS)
        return empty, empty.copy()

    edge_table = pd.DataFrame(all_edges)
    keep = edge_table["raw_r"] > thresholds.r_threshold
    if uses_p:
        keep &= edge_table["p_value"] < thresholds.p_threshold
    if null_thresholds is not None:
        # per-edge threshold from the null distribution; no null value -> edge not kept
        edge_table["null_threshold"] = [null_thresholds.get((a, b), np.nan)
                                        for a, b in zip(edge_table["_ch1"], edge_table["_ch2"])]
        keep &= edge_table["raw_r"] > edge_table["null_threshold"]
    edge_table = edge_table.drop(columns=[c for c in ("_ch1", "_ch2") if c in edge_table.columns])
    edge_table["significant"] = keep
    edge_table["weight"] = edge_table["raw_r"].where(edge_table["significant"], other=0.0)
    extra = [c for c in edge_table.columns if c not in EDGE_COLUMNS]
    edge_table = edge_table[EDGE_COLUMNS + extra]
    significant_edges = edge_table[edge_table["significant"]].copy()
    return edge_table, significant_edges


def _prepare(method, df: pd.DataFrame, channels: List[str], n: int) -> dict:
    onsets = method.onsets(df, n) if hasattr(method, "onsets") else None
    return {ch: method.prepare(df[ch].values[:n], onsets) for ch in channels}


def _edge(method, pa, pb, source: str, target: str) -> Optional[dict]:
    res = method.pair(pa, pb)
    if res is None:
        return None
    value, p_value, extra = res
    return {"source": source, "target": target, "raw_r": value, "p_value": p_value, **extra}


def interbrain_edges(method, df1: pd.DataFrame, df2: pd.DataFrame, channels1: List[str], channels2: List[str],
                     label1: str, label2: str) -> list:
    """Raw values of all channels1 x channels2 pairs (no thresholds). Tables are truncated to
    their common length (as v1.0 did pair by pair). Each edge also carries the bare channel
    names in `_ch1`/`_ch2`, used to look up null thresholds."""
    n = min(len(df1), len(df2))
    prep1 = _prepare(method, df1, channels1, n)
    prep2 = _prepare(method, df2, channels2, n)
    all_edges = []
    for ch1 in channels1:
        for ch2 in channels2:
            e = _edge(method, prep1[ch1], prep2[ch2], f"{label1}_{ch1}", f"{label2}_{ch2}")
            if e is not None:
                e["_ch1"], e["_ch2"] = ch1, ch2
                all_edges.append(e)
    return all_edges


def compute_interbrain_connectivity(
    df1: pd.DataFrame,
    df2: pd.DataFrame,
    channels1: List[str],
    channels2: List[str],
    label1: str,
    label2: str,
    thresholds: ThresholdConfig,
    connectivity: Optional[ConnectivityConfig] = None,
    null_thresholds: Optional[Dict[Tuple[str, str], float]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Fully connected inter-brain/inter-participant connectivity: all channels1 x channels2 pairs.

    The two tables are truncated to their common length (as v1.0 did pair by pair).
    `null_thresholds` maps (channel of participant 1, channel of participant 2) to a per-edge
    threshold from a null distribution (see null_models.py); the table then gets a
    `null_threshold` column and an edge is kept only above it."""
    method = make_method(connectivity)
    all_edges = interbrain_edges(method, df1, df2, channels1, channels2, label1, label2)
    return _finalize_edge_table(all_edges, thresholds, method.name == "pearson", null_thresholds)


def compute_intrabrain_connectivity(
    df: pd.DataFrame,
    channels: List[str],
    label: str,
    thresholds: ThresholdConfig,
    connectivity: Optional[ConnectivityConfig] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Within-participant connectivity: all unique channel_i x channel_j pairs, i < j."""
    method = make_method(connectivity)
    prep = _prepare(method, df, channels, len(df))
    all_edges = []
    for ch1, ch2 in combinations(channels, 2):
        e = _edge(method, prep[ch1], prep[ch2], f"{label}_{ch1}", f"{label}_{ch2}")
        if e is not None:
            all_edges.append(e)
    return _finalize_edge_table(all_edges, thresholds, method.name == "pearson")
