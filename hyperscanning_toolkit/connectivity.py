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

FISHER_Z_METHODS = ("pearson", "ccorr")
_MAX_ABS_R = 1.0 - 1e-12


def fisher_z(values) -> np.ndarray:
    """arctanh, with |value| capped just below 1 so that identical channels stay finite."""
    return np.arctanh(np.clip(np.asarray(values, dtype=float), -_MAX_ABS_R, _MAX_ABS_R))


def validate_edge_config(t: ThresholdConfig, method_name: str) -> None:
    if t.edge_rule not in ("significance", "density"):
        raise ValueError(f"thresholds.edge_rule must be 'significance' or 'density', not {t.edge_rule!r}")
    if t.edge_rule == "density":
        if t.density is None or not 0 < float(t.density) <= 1:
            raise ValueError("thresholds.edge_rule 'density' needs thresholds.density, above 0 and at most 1 "
                             "(e.g. 0.2 for the strongest 20% of edges)")
        if t.null_model != "none":
            raise ValueError("thresholds.edge_rule 'density' cannot be combined with thresholds.null_model")
    elif t.density is not None:
        raise ValueError("thresholds.density is set but thresholds.edge_rule is 'significance'; "
                         "set edge_rule: density to use it")
    if t.edge_weight not in ("value", "fisher_z"):
        raise ValueError(f"thresholds.edge_weight must be 'value' or 'fisher_z', not {t.edge_weight!r}")
    if t.edge_weight == "fisher_z" and method_name not in FISHER_Z_METHODS:
        raise ValueError(f"thresholds.edge_weight 'fisher_z' is for correlations, not for method {method_name!r}")
    if not t.inter_use_p_value and (t.null_model == "none" or t.edge_rule == "density"):
        raise ValueError("thresholds.inter_use_p_value: false needs edge_rule 'significance' and a null_model; "
                         "otherwise every positive inter-brain edge would be kept")
    if t.intra_fdr and (method_name != "pearson" or t.edge_rule == "density"):
        raise ValueError("thresholds.intra_fdr needs method 'pearson' and edge_rule 'significance'")


def bh_adjust(p) -> np.ndarray:
    """Benjamini-Hochberg corrected p-values; missing values stay missing and are not counted."""
    p = np.asarray(p, dtype=float)
    out, ok = np.full(len(p), np.nan), np.isfinite(p)
    m = int(ok.sum())
    if m:
        order = np.argsort(p[ok])[::-1]
        adj = np.minimum.accumulate(p[ok][order] * m / np.arange(m, 0, -1))
        back = np.empty(m)
        back[order] = np.minimum(adj, 1)
        out[ok] = back
    return out


def density_target(edge_table: pd.DataFrame, density: float) -> int:
    """Number of edges that `density` asks for, out of the pairs with a finite value."""
    return int(round(float(density) * int(np.isfinite(edge_table["raw_r"].astype(float)).sum())))


def _strongest_positive(edge_table: pd.DataFrame, density: float) -> pd.Series:
    r = edge_table["raw_r"].astype(float)
    order = r[np.isfinite(r) & (r > 0)].sort_values(ascending=False, kind="mergesort").index
    keep = pd.Series(False, index=edge_table.index)
    keep.loc[order[:density_target(edge_table, density)]] = True
    return keep


EDGE_COLUMNS = ["source", "target", "weight", "raw_r", "p_value", "significant"]


def _finalize_edge_table(all_edges: list, thresholds: ThresholdConfig, uses_p: bool,
                         null_thresholds: Optional[Dict[Tuple[str, str], float]] = None,
                         fdr: bool = False) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if not all_edges:
        empty = pd.DataFrame(columns=EDGE_COLUMNS)
        return empty, empty.copy()

    edge_table = pd.DataFrame(all_edges)
    if thresholds.edge_rule == "density":
        keep = _strongest_positive(edge_table, thresholds.density)
    else:
        keep = edge_table["raw_r"] > thresholds.r_threshold
    if uses_p and thresholds.edge_rule != "density":
        if fdr:
            edge_table["p_fdr"] = bh_adjust(edge_table["p_value"])
        keep &= edge_table["p_fdr" if fdr else "p_value"] < thresholds.p_threshold
    if null_thresholds is not None:
        # per-edge threshold from the null distribution; no null value -> edge not kept
        edge_table["null_threshold"] = [null_thresholds.get((a, b), np.nan)
                                        for a, b in zip(edge_table["_ch1"], edge_table["_ch2"])]
        keep &= edge_table["raw_r"] > edge_table["null_threshold"]
    edge_table = edge_table.drop(columns=[c for c in ("_ch1", "_ch2") if c in edge_table.columns])
    edge_table["significant"] = keep
    edge_table["weight"] = edge_table["raw_r"].where(edge_table["significant"], other=0.0)
    if thresholds.edge_weight == "fisher_z":
        edge_table["weight"] = fisher_z(edge_table["weight"])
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


def inter_uses_p(thresholds: ThresholdConfig, method) -> bool:
    return method.name == "pearson" and thresholds.inter_use_p_value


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
    return _finalize_edge_table(all_edges, thresholds, inter_uses_p(thresholds, method), null_thresholds)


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
    return _finalize_edge_table(all_edges, thresholds, method.name == "pearson", fdr=thresholds.intra_fdr)
