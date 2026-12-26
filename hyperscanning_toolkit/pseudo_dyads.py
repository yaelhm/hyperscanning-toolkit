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

v2.3: inter-brain graphs of pseudo-dyads (graphs.pseudo_dyads).

null_models.py uses pseudo-dyads to decide which single edges to keep. This module answers a
different question: do real pairs differ from unrelated pairs in a graph result, such as node
strength? Real and pseudo pairs go through the same function, with the same edge rule, and are
written to the same two tables in graphs/pseudo_dyads/:

pair_summary.csv   one row per pair: edges kept, density over valid pairs, mean node strength.
node_metrics.csv   one row per pair and node: node_strength, degree and, from all tested edges
                   with no edge selection, the Fisher z columns of graphs.all_edges_strength.

`pair_type` is "real" or "pseudo"; `<pair level>_a` and `<pair level>_b` name the sessions that
participant 1 and participant 2 came from. Pseudo pairs that share a person are not independent:
never count them as extra participants. Use them to build a null distribution by re-pairing.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .config import ToolkitConfig
from .connectivity import FISHER_Z_METHODS, _edge, _finalize_edge_table, _prepare, inter_uses_p
from .graphs import all_edges_strength, valid_pair_density
from .null_models import load_families, rng_for, unrelated_pairs


def validate_pseudo_config(cfg: ToolkitConfig) -> None:
    g = cfg.graphs
    if not g.pseudo_dyads:
        return
    if g.pseudo_pair_level not in cfg.discovery.level_names:
        raise ValueError(f"graphs.pseudo_dyads needs graphs.pseudo_pair_level set to one of the discovery "
                         f"level_names {cfg.discovery.level_names}, not {g.pseudo_pair_level!r}")
    if int(g.pseudo_max_pairs) < 0:
        raise ValueError("graphs.pseudo_max_pairs must be 0 (all pairs) or more")
    if cfg.thresholds.null_model == "circular_shift":
        raise ValueError("graphs.pseudo_dyads cannot be combined with thresholds.null_model 'circular_shift'")


class _PreparedChannels:
    """Per-channel preparation, done once per participant table and length."""

    def __init__(self, method):
        self.method, self.cache = method, {}

    def get(self, key, df, channels, n):
        k = (key, n)
        if k not in self.cache:
            self.cache[k] = _prepare(self.method, df, channels, n)
        return self.cache[k]


def _pair_rows(cfg, method, prepared, a: dict, b: dict, id_a: str, id_b: str, info: dict, null_thr):
    df1, df2 = a["dfs"][id_a], b["dfs"][id_b]
    ch1, ch2 = a["channels"][id_a], b["channels"][id_b]
    n = min(len(df1), len(df2))
    p1 = prepared.get((id(a), id_a), df1, ch1, n)
    p2 = prepared.get((id(b), id_b), df2, ch2, n)
    l1, l2 = f"S{id_a}", f"S{id_b}"
    edges = []
    for c1 in ch1:
        for c2 in ch2:
            e = _edge(method, p1[c1], p2[c2], f"{l1}_{c1}", f"{l2}_{c2}")
            if e is not None:
                e["_ch1"], e["_ch2"] = c1, c2
                edges.append(e)
    table, _ = _finalize_edge_table(edges, cfg.thresholds, inter_uses_p(cfg.thresholds, method), null_thr)
    # The two people may carry the same id in pseudo pairs, so nodes are told apart by side.
    sides = [("source", id_a, l1, ch1), ("target", id_b, l2, ch2)]
    rows, w = [], table["weight"].fillna(0.0) if len(table) else None
    for side, sid, label, channels in sides:
        nodes = [f"{label}_{c}" for c in channels]
        if len(table):
            strength = w.groupby(table[side]).sum().reindex(nodes, fill_value=0.0).to_numpy()
            degree = (w > 0).groupby(table[side]).sum().reindex(nodes, fill_value=0).to_numpy()
        else:
            strength, degree = np.zeros(len(nodes)), np.zeros(len(nodes), dtype=int)
        d = pd.DataFrame({**info, "participant": 1 if side == "source" else 2, "subject": sid, "node": nodes,
                          "channel": channels, "node_strength": strength, "degree": degree})
        if method.name in FISHER_Z_METHODS and len(table):
            other = "target" if side == "source" else "source"
            one_side = table.assign(**{other: "_"})
            extra = all_edges_strength(one_side, nodes).drop(columns="node")
            d = pd.concat([d, extra], axis=1)
        rows.append(d)
    nodes_df = pd.concat(rows, ignore_index=True)
    summary = {**info, "subject_a": id_a, "subject_b": id_b, "n_samples": n,
               "n_edges": int(table["significant"].sum()) if len(table) else 0,
               "density_valid_pairs": valid_pair_density(table),
               "average_node_strength": float(nodes_df["node_strength"].mean())}
    return summary, nodes_df


def run_pseudo_dyads(cfg: ToolkitConfig, method, sessions: List[dict],
                     null_by_group: Optional[Dict[tuple, dict]] = None) -> Dict[str, pd.DataFrame]:
    """Inter-brain edges and node strengths of all real pairs and of the pseudo-dyads.

    `sessions` as in null_models.pseudo_dyad_thresholds: only sessions with exactly two
    participants take part, and participant 1 is the first subject id in sorted order."""
    level, g = cfg.graphs.pseudo_pair_level, cfg.graphs
    groups: Dict[tuple, list] = {}
    for s in sessions:
        if len(s["dfs"]) == 2:
            groups.setdefault(tuple(v for k, v in s["levels"].items() if k != level), []).append(s)
    names = [k for k in cfg.discovery.level_names if k != level]
    families = load_families(cfg, level, sessions)
    summaries, nodes = [], []
    for key, ss in groups.items():
        pairs = unrelated_pairs(ss, level, families)
        if not pairs:
            print(f"  WARNING: group {'/'.join(key) or '(all)'} has no two unrelated sessions; no pseudo-dyads.")
        if 0 < int(g.pseudo_max_pairs) < len(pairs):
            idx = rng_for(g.pseudo_seed, key).choice(len(pairs), size=int(g.pseudo_max_pairs), replace=False)
            pairs = [pairs[i] for i in sorted(idx)]
        null_thr = null_by_group.get(key, {}) if null_by_group is not None else None
        prepared = _PreparedChannels(method)
        for i, j in [(i, i) for i in range(len(ss))] + pairs:
            a, b = ss[i], ss[j]
            info = {**dict(zip(names, key)), "pair_type": "real" if i == j else "pseudo",
                    f"{level}_a": a["levels"][level], f"{level}_b": b["levels"][level]}
            s, d = _pair_rows(cfg, method, prepared, a, b, sorted(a["dfs"])[0], sorted(b["dfs"])[1], info, null_thr)
            summaries.append(s)
            nodes.append(d)
        print(f"  Pseudo-dyads for {'/'.join(key) or '(all)'}: {len(ss)} real and {len(pairs)} pseudo pairs")
    out = Path(cfg.output_dir) / "graphs" / "pseudo_dyads"
    out.mkdir(parents=True, exist_ok=True)
    result = {"pairs": pd.DataFrame(summaries),
              "nodes": pd.concat(nodes, ignore_index=True) if nodes else pd.DataFrame()}
    result["pairs"].to_csv(out / "pair_summary.csv", index=False)
    result["nodes"].to_csv(out / "node_metrics.csv", index=False)
    print(f"Saved: {out / 'pair_summary.csv'} and node_metrics.csv")
    return result
