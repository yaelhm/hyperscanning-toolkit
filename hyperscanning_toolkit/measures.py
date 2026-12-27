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

v2.4: extended graph measures (graphs.extended_measures) and ROI averages (graphs.roi_file).

All measures here use only usable channels: channels with at least one finite coupling value.
"Weighted" measures use the distance 1 / weight, so a stronger edge is a shorter one. (The
columns betweenness_centrality and closeness_centrality of earlier versions pass the weight
itself as the distance, so there a stronger edge counts as longer. They are kept unchanged.)

If several components are equally large, the one with the largest sum of weights is used, and
`n_largest_components` says how many there were (v2.4.1).

Small-world index (Humphries & Gurney 2008): (C / C_random) / (L / L_random), unweighted, on the
largest connected component. The random graphs keep every node's degree (edge swaps) and are
connected. It is NaN when it cannot be computed: a component of fewer than 4 nodes, no
clustering in the random graphs, too few connected random graphs, or a graph whose degrees allow
no other arrangement (e.g. all possible edges kept).

Inter-brain graphs are bipartite: they have no triangles, so clustering and local efficiency are
0 and the ordinary small-world index is undefined, whatever the data. They get bipartite
versions instead: Robins & Alexander (2004) clustering (closed four-cycles), a small-world index
built from it with random graphs that stay bipartite, and Barber (2007) modularity.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import networkx as nx
import numpy as np
import pandas as pd
from scipy.sparse.csgraph import shortest_path

from .graphs import largest_component

MIN_RANDOM_SHARE = 0.5  # share of random graphs that must be usable for a small-world index


def usable_nodes(edge_table: pd.DataFrame) -> pd.Series:
    """Number of finite tested pairs of every node that has at least one."""
    if edge_table is None or len(edge_table) == 0:
        return pd.Series(dtype=int)
    t = edge_table[np.isfinite(pd.to_numeric(edge_table["raw_r"], errors="coerce"))]
    return pd.concat([t["source"], t["target"]]).value_counts()


def _distances(W: np.ndarray, weighted: bool) -> np.ndarray:
    """Shortest path lengths; inf where there is no path."""
    D = np.zeros_like(W, dtype=float)
    D[W > 0] = 1 / W[W > 0] if weighted else 1.0
    return shortest_path(D, directed=False, unweighted=False)


def _efficiency(D: np.ndarray) -> float:
    n = len(D)
    if n < 2:
        return 0.0
    off = ~np.eye(n, dtype=bool)
    return float(np.mean(1 / D[off]))


def _path_length(D: np.ndarray) -> float:
    n = len(D)
    return float(D[~np.eye(n, dtype=bool)].mean()) if n > 1 else np.nan


def clustering_coefficient(A: np.ndarray) -> float:
    """Mean unweighted clustering coefficient (0 for nodes with fewer than 2 neighbours)."""
    A = (A > 0).astype(float)
    k = A.sum(1)
    tri = np.einsum("ij,ji->i", A @ A, A)
    return float(np.mean(np.divide(tri, k * (k - 1), out=np.zeros(len(A)), where=k > 1)))


def bipartite_clustering_coefficient(M: np.ndarray) -> float:
    """Robins & Alexander (2004): 4 x four-cycles / paths of three edges. M: side a x side b."""
    M = (M > 0).astype(float)
    co = (M @ M.T)[np.triu_indices(len(M), 1)]
    four_cycles = np.sum(co * (co - 1) / 2)
    paths = np.sum(M * np.outer(M.sum(1) - 1, M.sum(0) - 1))
    return float(4 * four_cycles / paths) if paths > 0 else 0.0


def _rewire(edges: List[tuple], n: int, rng: np.random.Generator, bipartite: bool,
            swaps_per_edge: int = 10, tries: int = 20) -> Optional[np.ndarray]:
    """Connected random graph with the same degrees. In `edges`, bipartite edges are (side a,
    side b), and stay so. None if no connected graph was reached."""
    E = [tuple(e) for e in edges]
    m = len(E)
    present = {frozenset(e) for e in E}

    def swap(count):
        ij = rng.integers(0, m, size=(count, 2))
        flip = rng.random(count) < 0.5
        for (i, j), f in zip(ij.tolist(), flip.tolist()):
            if i == j:
                continue
            (a, b), (c, d) = E[i], E[j]
            if f and not bipartite:
                c, d = d, c
            if a == d or c == b:
                continue
            n1, n2 = frozenset((a, d)), frozenset((c, b))
            if n1 in present or n2 in present:
                continue
            present.difference_update((frozenset((a, b)), frozenset((c, d))))
            present.update((n1, n2))
            E[i], E[j] = (a, d), (c, b)

    swap(swaps_per_edge * m)
    for _ in range(tries):
        A = np.zeros((n, n))
        idx = np.array(E)
        A[idx[:, 0], idx[:, 1]] = A[idx[:, 1], idx[:, 0]] = 1
        if np.isfinite(_distances(A, False)[0]).all():
            return A
        swap(m)
    return None


def small_world(A: np.ndarray, rng: np.random.Generator, n_random: int = 100,
                side_a: Optional[np.ndarray] = None) -> dict:
    """Small-world index of one connected graph. With `side_a` (boolean, True for one side), the
    bipartite version."""
    out = {"small_world_index": np.nan, "normalized_clustering": np.nan, "normalized_path_length": np.nan,
           "small_world_n_random": 0}
    n = len(A)
    if n < 4:
        return out
    if side_a is None:
        clust = clustering_coefficient
        edges = [tuple(e) for e in np.argwhere(np.triu(A, 1) > 0).tolist()]
    else:
        def clust(X):
            return bipartite_clustering_coefficient(X[np.ix_(side_a, ~side_a)])
        edges = [(i, j) for i, j in np.argwhere(A > 0).tolist() if side_a[i]]
    cs, ls, changed = [], [], False
    for _ in range(n_random):
        R = _rewire(edges, n, rng, side_a is not None)
        if R is not None:
            changed |= not np.array_equal(R, A > 0)
            cs.append(clust(R))
            ls.append(_path_length(_distances(R, False)))
    out["small_world_n_random"] = len(cs)
    if len(cs) < MIN_RANDOM_SHARE * n_random or not changed or np.mean(cs) == 0:
        return out
    out["normalized_clustering"] = clust(A) / float(np.mean(cs))
    out["normalized_path_length"] = _path_length(_distances(A, False)) / float(np.mean(ls))
    out["small_world_index"] = out["normalized_clustering"] / out["normalized_path_length"]
    return out


def bipartite_modularity(M: np.ndarray, rng: np.random.Generator, n_starts: int = 100) -> float:
    """Highest Barber (2007) modularity found by the BRIM iteration over random starts. M: weights,
    side a x side b."""
    m = M.sum()
    if m <= 0:
        return np.nan
    B = (M - np.outer(M.sum(1), M.sum(0)) / m) / m
    n_b, best = M.shape[1], 0.0
    for s in range(n_starts):
        c = 2 + s % max(1, min(M.shape) - 1)
        T, last = np.eye(c)[rng.integers(0, c, n_b)], -np.inf
        while True:
            R = np.eye(c)[np.argmax(B @ T, axis=1)]
            T = np.eye(c)[np.argmax(B.T @ R, axis=1)]
            q = float(np.sum(R * (B @ T)))
            if q <= last + 1e-12:
                break
            last = q
        best = max(best, last)
    return best


def extended_measures(G: nx.Graph, edge_table: pd.DataFrame, rng: np.random.Generator,
                      side_a_nodes: Optional[List[str]] = None, n_random: int = 100):
    """(graph-level dict, node-level table) for one intra-brain graph or, with `side_a_nodes`, one
    inter-brain graph. Unusable channels are NaN in the node table and left out of the graph."""
    n_pairs = usable_nodes(edge_table)
    nodes = [x for x in G.nodes() if x in n_pairs.index]
    bip = side_a_nodes is not None
    table = pd.DataFrame({"node": list(G.nodes())}).set_index("node")
    table["n_valid_pairs"] = n_pairs.reindex(table.index).fillna(0).astype(int)
    g: Dict[str, float] = {"n_usable_nodes": len(nodes)}
    H = nx.Graph()
    H.add_nodes_from(nodes)
    H.add_weighted_edges_from((u, v, d["weight"]) for u, v, d in G.edges(data=True) if d["weight"] > 0)
    W = nx.to_numpy_array(H, nodelist=nodes) if nodes else np.zeros((0, 0))
    in_a = np.array([x in set(side_a_nodes) for x in nodes], dtype=bool) if bip else None

    strength = pd.Series(W.sum(1), index=nodes, dtype=float)
    table["node_strength_per_valid_pair"] = strength / table["n_valid_pairs"].where(table["n_valid_pairs"] > 0)
    for u, v, d in H.edges(data=True):
        d["distance"] = 1 / d["weight"]
    table["betweenness_centrality_weighted"] = pd.Series(nx.betweenness_centrality(H, weight="distance"), dtype=float)
    table["closeness_centrality_weighted"] = pd.Series(nx.closeness_centrality(H, distance="distance"), dtype=float)

    Db, Dw = _distances(W, False), _distances(W, True)
    g["global_efficiency_usable"] = _efficiency(Db) if nodes else np.nan
    g["global_efficiency_weighted"] = _efficiency(Dw) if nodes else np.nan

    comp = largest_component(H) or nodes[:1]
    sizes = [len(c) for c in nx.connected_components(H)]
    g["n_largest_components"] = sizes.count(max(sizes)) if sizes else 0
    # means over usable channels only; average_node_strength and average_degree count bad channels as 0
    g["average_node_strength_usable"] = float(W.sum(1).mean()) if nodes else np.nan
    g["average_degree_usable"] = float((W > 0).sum(1).mean()) if nodes else np.nan
    ix = [nodes.index(x) for x in comp]
    C = W[np.ix_(ix, ix)]
    g["largest_component_share"] = len(comp) / len(nodes) if nodes else np.nan
    g["characteristic_path_length"] = _path_length(Db[np.ix_(ix, ix)])
    g["characteristic_path_length_weighted"] = _path_length(Dw[np.ix_(ix, ix)])

    if bip:
        M = W[np.ix_(in_a, ~in_a)]
        g["bipartite_clustering_coefficient"] = bipartite_clustering_coefficient(M)
        g["bipartite_modularity"] = bipartite_modularity(M, rng)
        sw = small_world(C, rng, n_random, in_a[ix] if ix else np.zeros(0, dtype=bool))
        g.update({f"bipartite_{k}": v for k, v in sw.items()})
        table["bipartite_clustering"] = pd.Series(nx.bipartite.clustering(H), dtype=float)
    else:
        le, lw = {}, {}
        for i, x in enumerate(nodes):
            nb = np.flatnonzero(W[i] > 0)
            S = W[np.ix_(nb, nb)]
            le[x], lw[x] = _efficiency(_distances(S, False)), _efficiency(_distances(S, True))
        table["local_efficiency"] = pd.Series(le, dtype=float)
        table["local_efficiency_weighted"] = pd.Series(lw, dtype=float)
        g["average_local_efficiency"] = float(table["local_efficiency"].mean())
        g["average_local_efficiency_weighted"] = float(table["local_efficiency_weighted"].mean())
        g["average_clustering_usable"] = clustering_coefficient(W) if nodes else np.nan
        g["average_clustering_weighted_usable"] = nx.average_clustering(H, weight="weight") if nodes else np.nan
        g.update(small_world(C, rng, n_random))
    return g, table.reset_index()


def load_roi_map(path) -> Dict[str, str]:
    t = pd.read_csv(path, dtype=str)
    if not {"channel", "roi"} <= set(t.columns):
        raise ValueError(f"ROI file {path}: needs the columns channel, roi")
    if t["channel"].duplicated().any():
        raise ValueError(f"ROI file {path}: a channel appears more than once")
    return dict(zip(t["channel"], t["roi"]))


def roi_average(node_metrics: pd.DataFrame, edge_table: pd.DataFrame, roi_map: Dict[str, str]) -> pd.DataFrame:
    """Mean of every node measure over the usable channels of each ROI, per participant."""
    d = node_metrics[node_metrics["node"].isin(usable_nodes(edge_table).index)].copy()
    d["channel"] = [n[len(p) + 1:] for n, p in zip(d["node"], d["participant"])]
    d["roi"] = d["channel"].map(roi_map)
    d = d.dropna(subset=["roi"])
    num = [c for c in d.columns if c not in ("node", "participant", "channel", "roi")]
    g = d.groupby(["participant", "roi"])
    out = g[num].mean()
    out.insert(0, "n_channels", g.size())
    return out.reset_index()
