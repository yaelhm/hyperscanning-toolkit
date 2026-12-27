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

from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd


def build_graph(edge_table: pd.DataFrame, node_groups: Dict[str, List[str]]) -> nx.Graph:
    """Build a weighted undirected graph.

    `node_groups` maps a participant label -> list of node names to add upfront
    (even nodes with no surviving significant edges), so adjacency matrices have
    stable dimensions. Only edges with weight > 0 (significant) are added.
    """
    G = nx.Graph()
    for label, nodes in node_groups.items():
        G.add_nodes_from(nodes, participant=label)

    for _, row in edge_table.iterrows():
        if row["weight"] > 0:
            G.add_edge(
                row["source"], row["target"],
                weight=row["weight"], raw_r=row["raw_r"], p_value=row["p_value"],
            )
    return G


def largest_component(G: nx.Graph) -> List[str]:
    """Nodes of the largest connected component, sorted. If several have that size, the one with
    the largest sum of weights is taken (then the first by name), so that the choice does not
    depend on the order of the nodes. Empty list for a graph without edges."""
    if G.number_of_edges() == 0:
        return []
    comps = [sorted(c) for c in nx.connected_components(G)]
    size = max(map(len, comps))
    # rounded: the order of summation must not decide between equal components
    return min((c for c in comps if len(c) == size),
               key=lambda c: (-round(G.subgraph(c).size(weight="weight"), 10), c))


def eigenvector_centrality(G: nx.Graph) -> Dict[str, float]:
    """v2.4.1: weighted eigenvector centrality within the largest connected component (unit length).
    NaN for every other node - bad channels, unconnected channels, smaller components - and for
    all nodes of a graph without edges, where the measure is undefined."""
    out = {n: np.nan for n in G.nodes()}
    nodes = largest_component(G)
    if nodes:
        _, vec = np.linalg.eigh(nx.to_numpy_array(G, nodelist=nodes, weight="weight"))
        out.update(zip(nodes, np.abs(vec[:, -1]).tolist()))
    return out


def compute_node_metrics(G: nx.Graph, node_participant: Optional[Dict[str, str]] = None) -> pd.DataFrame:
    """Comprehensive node-level metrics. `node_participant` optionally maps node -> participant label."""
    if G.number_of_nodes() == 0:
        return pd.DataFrame()

    degree = dict(G.degree())
    strength = dict(G.degree(weight="weight"))
    degree_centrality = nx.degree_centrality(G)

    try:
        betweenness = nx.betweenness_centrality(G, weight="weight")
    except Exception:
        betweenness = {n: np.nan for n in G.nodes()}
    try:
        closeness = nx.closeness_centrality(G, distance="weight")
    except Exception:
        closeness = {n: np.nan for n in G.nodes()}
    try:
        eigenvector = eigenvector_centrality(G)
    except Exception:
        eigenvector = {n: np.nan for n in G.nodes()}
    try:
        clustering = nx.clustering(G, weight="weight")
    except Exception:
        clustering = {n: np.nan for n in G.nodes()}

    rows = []
    for node in G.nodes():
        row = {
            "node": node,
            "node_strength": strength.get(node, 0),
            "degree": degree.get(node, 0),
            "weighted_degree": strength.get(node, 0),
            "degree_centrality": degree_centrality.get(node, 0),
            "betweenness_centrality": betweenness.get(node, np.nan),
            "closeness_centrality": closeness.get(node, np.nan),
            "eigenvector_centrality": eigenvector.get(node, np.nan),
            "local_clustering_coefficient": clustering.get(node, np.nan),
        }
        if node_participant is not None:
            row["participant"] = node_participant.get(node)
        rows.append(row)

    return pd.DataFrame(rows)


def _common_graph_metrics(G: nx.Graph, edge_table: pd.DataFrame) -> dict:
    positive_weights = edge_table[edge_table["weight"] > 0]["weight"].values
    strength_values = list(dict(G.degree(weight="weight")).values())
    degree_values = list(dict(G.degree()).values())

    metrics = {
        "number_of_nodes": G.number_of_nodes(),
        "number_of_edges": G.number_of_edges(),
        "density": nx.density(G) if G.number_of_nodes() > 1 else 0.0,
        "mean_positive_edge_weight": float(np.mean(positive_weights)) if len(positive_weights) else 0.0,
        "max_edge_weight": float(np.max(positive_weights)) if len(positive_weights) else 0.0,
        "min_positive_edge_weight": float(np.min(positive_weights)) if len(positive_weights) else 0.0,
        "average_node_strength": float(np.mean(strength_values)) if strength_values else 0.0,
        "average_degree": float(np.mean(degree_values)) if degree_values else 0.0,
    }

    try:
        metrics["average_clustering_coefficient"] = nx.average_clustering(G, weight="weight")
    except Exception:
        metrics["average_clustering_coefficient"] = np.nan
    try:
        metrics["global_efficiency"] = nx.global_efficiency(G) if G.number_of_nodes() > 1 else 0.0
    except Exception:
        metrics["global_efficiency"] = np.nan
    try:
        num_components = nx.number_connected_components(G)
        metrics["number_connected_components"] = num_components
        metrics["largest_connected_component_size"] = (
            len(max(nx.connected_components(G), key=len)) if num_components > 0 else 0
        )
    except Exception:
        metrics["number_connected_components"] = np.nan
        metrics["largest_connected_component_size"] = np.nan
    try:
        metrics["transitivity"] = nx.transitivity(G)
    except Exception:
        metrics["transitivity"] = np.nan
    try:
        metrics["assortativity_coefficient"] = nx.degree_assortativity_coefficient(G)
    except Exception:
        metrics["assortativity_coefficient"] = np.nan

    return metrics


def compute_modularity(G: nx.Graph) -> float:
    if G.number_of_edges() == 0 or G.number_of_nodes() < 2:
        return np.nan
    try:
        communities = list(nx.algorithms.community.greedy_modularity_communities(G, weight="weight"))
        return float(nx.algorithms.community.modularity(G, communities, weight="weight"))
    except Exception:
        return np.nan


def compute_interbrain_graph_metrics(
    G: nx.Graph, edge_table: pd.DataFrame, group_a_nodes: List[str], group_b_nodes: List[str]
) -> dict:
    """Graph-level metrics for a bipartite inter-brain/inter-participant graph."""
    metrics = _common_graph_metrics(G, edge_table)

    n_a, n_b = len(group_a_nodes), len(group_b_nodes)
    metrics["n_group_a_nodes"] = n_a
    metrics["n_group_b_nodes"] = n_b

    max_bipartite_edges = n_a * n_b
    metrics["bipartite_density"] = (
        G.number_of_edges() / max_bipartite_edges if max_bipartite_edges > 0 else 0.0
    )
    metrics["group_a_nodes_connected"] = sum(1 for n in group_a_nodes if G.degree(n) > 0)
    metrics["group_b_nodes_connected"] = sum(1 for n in group_b_nodes if G.degree(n) > 0)
    metrics["density_valid_pairs"] = valid_pair_density(edge_table)

    return metrics


def compute_intrabrain_graph_metrics(G: nx.Graph, edge_table: pd.DataFrame) -> dict:
    """Graph-level metrics for a single-participant intra-brain graph."""
    metrics = _common_graph_metrics(G, edge_table)
    metrics["modularity"] = compute_modularity(G)
    metrics["density_valid_pairs"] = valid_pair_density(edge_table)
    return metrics


def visualize_bipartite_graph(
    G: nx.Graph,
    group_a_nodes: List[str],
    group_b_nodes: List[str],
    output_path: Path,
    title: str = "Inter-brain connectivity graph",
) -> None:
    if G.number_of_nodes() == 0:
        print("    WARNING: Graph has no nodes, skipping visualization.")
        return

    fig, ax = plt.subplots(figsize=(14, 10))

    n_a, n_b = len(group_a_nodes), len(group_b_nodes)
    pos = {}
    for i, node in enumerate(sorted(group_a_nodes)):
        pos[node] = (0, i - n_a / 2)
    for i, node in enumerate(sorted(group_b_nodes)):
        pos[node] = (2, i - n_b / 2)

    nx.draw_networkx_nodes(G, pos, nodelist=group_a_nodes, node_color="lightblue", node_size=300, label="Group A", ax=ax)
    nx.draw_networkx_nodes(G, pos, nodelist=group_b_nodes, node_color="lightcoral", node_size=300, label="Group B", ax=ax)

    sig_edges = [(u, v) for u, v in G.edges() if G[u][v]["weight"] > 0]
    if sig_edges:
        weights = [G[u][v]["weight"] for u, v in sig_edges]
        max_w = max(weights) if weights else 1
        nx.draw_networkx_edges(G, pos, edgelist=sig_edges, width=[3 * (w / max_w) for w in weights], alpha=0.5, ax=ax)

    active_nodes = {n for n in G.nodes() if G.degree(n) > 0}
    nx.draw_networkx_labels(G, pos, labels={n: n for n in active_nodes}, font_size=6, font_weight="bold", ax=ax)

    n_sig = len(sig_edges)
    max_possible = n_a * n_b
    subtitle = f"Significant edges: {n_sig} / {max_possible} possible  (bipartite density = {n_sig / max_possible:.3f})" if max_possible > 0 else ""
    ax.set_title(f"{title}\n{subtitle}", fontsize=12, fontweight="bold")
    ax.legend(loc="upper center", fontsize=12)
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"    Saved graph visualization: {output_path.name}")


def visualize_intrabrain_graph(
    G: nx.Graph,
    output_path: Path,
    title: str = "Intra-brain connectivity graph",
) -> None:
    if G.number_of_nodes() == 0:
        print("    WARNING: Graph has no nodes, skipping visualization.")
        return

    fig, ax = plt.subplots(figsize=(10, 10))
    pos = nx.spring_layout(G, weight="weight", seed=0)

    nx.draw_networkx_nodes(G, pos, node_color="lightgreen", node_size=300, ax=ax)

    sig_edges = [(u, v) for u, v in G.edges() if G[u][v]["weight"] > 0]
    if sig_edges:
        weights = [G[u][v]["weight"] for u, v in sig_edges]
        max_w = max(weights) if weights else 1
        nx.draw_networkx_edges(G, pos, edgelist=sig_edges, width=[3 * (w / max_w) for w in weights], alpha=0.5, ax=ax)

    active_nodes = {n for n in G.nodes() if G.degree(n) > 0}
    nx.draw_networkx_labels(G, pos, labels={n: n for n in active_nodes}, font_size=6, font_weight="bold", ax=ax)

    ax.set_title(f"{title}\nSignificant edges: {len(sig_edges)}", fontsize=12, fontweight="bold")
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"    Saved graph visualization: {output_path.name}")


def all_edges_strength(edge_table: pd.DataFrame, nodes: List[str]) -> pd.DataFrame:
    """v2.3: node strength without edge selection. For each node, the number, sum and mean of the
    Fisher z values of all its tested edges with a finite value, negative ones included."""
    from .connectivity import fisher_z
    r = edge_table["raw_r"].astype(float).to_numpy()
    ok = np.isfinite(r)
    z = fisher_z(r[ok])
    long = pd.DataFrame({"node": np.concatenate([edge_table["source"].to_numpy()[ok],
                                                 edge_table["target"].to_numpy()[ok]]),
                         "z": np.concatenate([z, z])})
    g = long.groupby("node")["z"].agg(["size", "sum", "mean"]).reindex(nodes)
    return pd.DataFrame({"node": nodes, "n_all_edges": g["size"].fillna(0).astype(int).to_numpy(),
                         "strength_all_edges_z": g["sum"].to_numpy(),
                         "mean_all_edges_z": g["mean"].to_numpy()})


# ---------------------------------------------------------------------------------------------
# v2.2: density over valid channel pairs, and the combined two-brain ("hyper-brain") graph
# ---------------------------------------------------------------------------------------------

def valid_pair_density(edge_table: pd.DataFrame) -> float:
    """Kept edges / channel pairs with a finite coupling value. Unlike `density` (which counts
    every possible pair of nodes), pairs that could not be computed - e.g. a bad, all-NaN
    channel - are not counted as absent edges."""
    if edge_table is None or len(edge_table) == 0:
        return np.nan
    valid = np.isfinite(pd.to_numeric(edge_table["raw_r"], errors="coerce"))
    n_valid = int(valid.sum())
    if n_valid == 0:
        return np.nan
    return float((edge_table["significant"].astype(bool) & valid).sum() / n_valid)


def detect_communities(G: nx.Graph, method: str = "greedy", resolution: float = 1.0,
                       seed: int = 0, n_runs: int = 1) -> List[set]:
    """Weighted community detection. "greedy": Clauset-Newman-Moore greedy modularity
    (deterministic). "louvain": Louvain, `n_runs` runs with seeds seed, seed+1, ...; the
    partition with the highest modularity is returned."""
    comm = nx.algorithms.community
    if G.number_of_edges() == 0:
        return [{n} for n in G.nodes()]
    if method == "greedy":
        return [set(c) for c in comm.greedy_modularity_communities(G, weight="weight", resolution=resolution)]
    if method == "louvain":
        runs = [comm.louvain_communities(G, weight="weight", resolution=resolution, seed=seed + i)
                for i in range(max(1, n_runs))]
        return [set(c) for c in max(runs, key=lambda c: comm.modularity(G, c, weight="weight", resolution=resolution))]
    raise ValueError(f"unknown community method {method!r} (use 'greedy' or 'louvain')")


def _valid_nodes(edge_table: pd.DataFrame) -> set:
    if edge_table is None or len(edge_table) == 0:
        return set()
    ok = np.isfinite(pd.to_numeric(edge_table["raw_r"], errors="coerce"))
    return set(edge_table.loc[ok, "source"]) | set(edge_table.loc[ok, "target"])


def build_combined_graph(intra_a: pd.DataFrame, intra_b: pd.DataFrame, inter: pd.DataFrame,
                         label_a: str, label_b: str) -> nx.Graph:
    """One graph of both participants' channels: the kept edges of both intra-brain graphs and
    of the inter-brain graph, weighted by their coupling value. Nodes are channels with at least
    one finite (computable) pair, so bad channels do not enter as isolated nodes. Node names must
    start with the participant label (as the toolkit writes them, e.g. "S1_ch3")."""
    G = nx.Graph()
    for label, tables in ((label_a, (intra_a, inter)), (label_b, (intra_b, inter))):
        nodes = set().union(*(_valid_nodes(t) for t in tables))
        G.add_nodes_from(sorted(n for n in nodes if n.startswith(f"{label}_")), participant=label)
    for t in (intra_a, intra_b, inter):
        if t is None or len(t) == 0:
            continue
        kept = t[t["significant"].astype(bool) & (t["weight"] > 0)]
        for s, tg, w in kept[["source", "target", "weight"]].itertuples(index=False):
            G.add_edge(s, tg, weight=float(w))
    return G


def compute_combined_graph_metrics(G: nx.Graph, communities: List[set],
                                   edge_tables: Optional[List[pd.DataFrame]] = None) -> dict:
    """Graph-level metrics of a combined two-brain graph and its modules.

    inter_within_ratio: inter-brain edges inside modules / within-brain edges inside modules
        (how far the two brains are integrated into shared modules; NaN if no within-brain edge
        lies inside a module).
    mixed_module_share: modules containing channels of both participants / all modules.
    """
    part = nx.get_node_attributes(G, "participant")
    member = {n: i for i, c in enumerate(communities) for n in c}
    inter_in = within_in = inter_all = 0
    for u, v in G.edges():
        cross = part.get(u) != part.get(v)
        inter_all += cross
        if member.get(u) == member.get(v):
            inter_in += cross
            within_in += not cross
    n_mixed = sum(len({part.get(n) for n in c}) == 2 for c in communities)
    n_mod = len(communities)
    m = {
        "number_of_nodes": G.number_of_nodes(),
        "number_of_edges": G.number_of_edges(),
        "number_of_inter_edges": inter_all,
        "number_of_within_edges": G.number_of_edges() - inter_all,
        "global_efficiency": nx.global_efficiency(G) if G.number_of_nodes() > 1 else 0.0,
        "modularity": (float(nx.algorithms.community.modularity(G, communities, weight="weight"))
                       if G.number_of_edges() else np.nan),
        "n_modules": n_mod,
        "n_mixed_modules": n_mixed,
        "mixed_module_share": n_mixed / n_mod if n_mod else np.nan,
        "inter_edges_in_modules": inter_in,
        "within_edges_in_modules": within_in,
        "inter_within_ratio": inter_in / within_in if within_in else np.nan,
    }
    if edge_tables is not None:
        m["density_valid_pairs"] = valid_pair_density(pd.concat([t for t in edge_tables if t is not None and len(t)]))
    return m
