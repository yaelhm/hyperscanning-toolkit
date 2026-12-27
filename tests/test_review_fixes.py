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

v2.4.1: bad channels, empty graphs, tied components, the n_eff bound, and AQ against unrelated pairs.
"""

import importlib.util
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from hyperscanning_toolkit.graphs import compute_intrabrain_graph_metrics, compute_node_metrics, largest_component
from hyperscanning_toolkit.measures import extended_measures
from hyperscanning_toolkit.methods import Pearson

N = [f"S_c{i:02d}" for i in range(12)]


def _table(G, bad=()):
    """Edge table of an intra-brain graph: every pair tested; pairs with a bad channel are NaN."""
    rows = []
    nodes = list(G)
    for i, u in enumerate(nodes):
        for v in nodes[i + 1:]:
            w = G.edges[u, v]["weight"] if G.has_edge(u, v) else 0.0
            rows.append({"source": u, "target": v, "raw_r": np.nan if {u, v} & set(bad) else (w or -.1),
                         "significant": w > 0, "weight": w})
    return pd.DataFrame(rows)


def _graph(edges, nodes=N):
    G = nx.Graph()
    G.add_nodes_from(nodes)
    G.add_weighted_edges_from(edges)
    return G


def _eig(G):
    return compute_node_metrics(G).set_index("node").eigenvector_centrality


def test_eigenvector_is_blank_without_edges():
    assert _eig(_graph([])).isna().all()


def test_eigenvector_uses_only_the_largest_component():
    rng = np.random.default_rng(0)
    big = [(a, b, rng.uniform(.2, .8)) for a, b in zip(N[:5], N[1:6])] + [(N[0], N[3], .5)]
    G = _graph(big + [(N[7], N[8], .99), (N[8], N[9], .99)])  # smaller, but stronger
    e = _eig(G)
    assert e[N[6:]].isna().all()
    H = G.subgraph(N[:6])
    ref = nx.eigenvector_centrality(H, weight="weight", max_iter=5000, tol=1e-10)
    np.testing.assert_allclose(e[N[:6]], [ref[n] for n in N[:6]], atol=1e-6)


def test_eigenvector_of_a_bipartite_graph_always_converges():
    G = _graph([(a, b, .5) for a, b in zip(N[:11], N[1:])])  # a path is bipartite
    e = _eig(G).to_numpy()
    A = nx.to_numpy_array(G)
    np.testing.assert_allclose(A @ e, np.linalg.eigvalsh(A)[-1] * e, atol=1e-10)
    assert (e > 0).all()


@pytest.mark.parametrize("edges", [
    [(N[0], N[1], .9), (N[1], N[2], .9), (N[5], N[6], .3), (N[6], N[7], .3)],   # strongest wins
    [(N[0], N[1], .4), (N[1], N[2], .5), (N[5], N[6], .5), (N[6], N[7], .4)],   # full tie: by name
])
def test_tied_components_do_not_depend_on_node_order(edges):
    res = []
    for nodes, es in ((N, edges), (N[::-1], edges[::-1])):
        G = _graph(es, nodes)
        assert largest_component(G) == N[:3]
        g, _ = extended_measures(G, _table(G), np.random.default_rng(0), n_random=5)
        assert g["n_largest_components"] == 2
        res.append((g["characteristic_path_length_weighted"], g["largest_component_share"], *_eig(G)[N]))
    np.testing.assert_allclose(res[0], res[1])


def test_bad_channels_are_not_zeros_in_the_usable_columns():
    rng = np.random.default_rng(1)
    es = [(N[i], N[j], rng.uniform(.2, .9)) for i in range(10) for j in range(i + 1, 10) if rng.random() < .5]
    G, bad = _graph(es), N[10:]
    g, nodes = extended_measures(G, _table(G, bad), np.random.default_rng(0), n_random=5)
    K = G.subgraph(N[:10])
    old = compute_intrabrain_graph_metrics(G, _table(G, bad))
    assert g["average_clustering_weighted_usable"] == pytest.approx(nx.average_clustering(K, weight="weight"))
    assert g["average_clustering_usable"] == pytest.approx(nx.average_clustering(K))
    assert g["average_node_strength_usable"] == pytest.approx(2 * K.size(weight="weight") / 10)
    assert g["average_degree_usable"] == pytest.approx(2 * K.number_of_edges() / 10)
    assert old["density_valid_pairs"] == pytest.approx(nx.density(K))
    # the older columns count the two bad channels as 0
    assert old["average_clustering_coefficient"] == pytest.approx(g["average_clustering_weighted_usable"] * 10 / 12)
    assert old["average_node_strength"] == pytest.approx(g["average_node_strength_usable"] * 10 / 12)
    assert _eig(G)[bad].isna().all() and nodes.set_index("node").loc[bad].drop(columns="n_valid_pairs").isna().all(axis=None)


def test_graph_without_edges():
    g, nodes = extended_measures(_graph([]), _table(_graph([])), np.random.default_rng(0), n_random=5)
    assert g["average_clustering_weighted_usable"] == g["global_efficiency_usable"] == g["average_node_strength_usable"] == 0
    assert np.isnan([g["small_world_index"], g["characteristic_path_length"]]).all()


@pytest.mark.parametrize("rho", [-1.0, -4.0])
def test_n_eff_when_the_inflation_factor_is_zero_or_negative(rho):
    x = np.random.default_rng(0).standard_normal((2, 100))
    ra, rb = np.zeros(20), np.zeros(20)
    ra[0], rb[0] = 1.0, rho * .5 / .99      # 1 + 2 * s = 0, then -3
    r, p, extra = Pearson("effective_df").pair((x[0], ra), (x[1], rb))
    assert extra["n_eff"] == pytest.approx(100) and 0 < p < 1


# ------------------------------------------------------------------ AQ against unrelated pairs

def _study():
    f = Path(__file__).parents[1] / "examples/3hyper_mother_infant/aq_threshold_analysis.py"
    spec = importlib.util.spec_from_file_location("aq_threshold_analysis", f)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_minus_unrelated():
    s, rng = _study(), np.random.default_rng(0)
    Y = rng.random((2, 5, 5))
    Y[0, 1, 2] = Y[0, 2, 1] = np.nan   # one family: never an unrelated pair
    Y[1, 3] = Y[1, :, 3] = np.nan      # a session missing in this condition
    D = s.minus_unrelated(Y)
    assert np.isnan(D[1, 3, 3]) and np.isnan(D[:, ~np.eye(5, dtype=bool)]).all()
    # what a mother or an infant shows with every partner disappears, also with missing pairs
    m, k = rng.random(5)[None, :, None], rng.random(5)[None, None, :]
    np.testing.assert_allclose(s.minus_unrelated(Y + m + k), D, atol=1e-10)
    # additive data plus a known extra in the real pairs: exactly that extra is returned
    extra = rng.random(5)
    Z = np.where(np.isfinite(Y), m + k + 2, np.nan) + np.diag(extra)
    np.testing.assert_allclose(s.minus_unrelated(Z)[0].diagonal(), extra, atol=1e-10)


def test_aq_test_keeps_its_error_rate_when_real_pairs_are_coupled():
    """Real pairs coupled to varying degrees, AQ irrelevant: about 5%, unlike the test it replaced."""
    s, rng, n, hits = _study(), np.random.default_rng(5), 33, []
    for _ in range(150):
        Y = rng.gamma(1, .3, (3, n, n))
        Y[:, range(n), range(n)] += 1.5 * rng.gamma(1, .3, (3, n))
        b, V, _, _ = s.aq_slopes(s.minus_unrelated(Y), np.arange(n), rng.normal(0, 6, n), rng.normal(0, 4, n),
                                 rng.integers(0, 2, n).astype(float))
        hits.append(2 * norm.sf(np.abs(b) / np.sqrt(np.diag(V))) < .05)
    assert .02 < np.mean(hits) < .10
