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

v2.4: separate edge rules for inter- and intra-brain graphs, families, extended measures, ROIs.
"""

import importlib.util
from itertools import permutations, product
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import pytest
from scipy import stats

from hyperscanning_toolkit.config import ConnectivityConfig, ThresholdConfig, ToolkitConfig
from hyperscanning_toolkit.connectivity import bh_adjust, compute_intrabrain_connectivity
from hyperscanning_toolkit.measures import (
    _rewire, bipartite_clustering_coefficient, bipartite_modularity, clustering_coefficient,
    extended_measures, small_world)
from hyperscanning_toolkit.pipeline import run_extract, run_graphs

CH = [f"c{i}" for i in range(1, 7)]
RULE = {"inter_use_p_value": False, "null_model": "pseudo_dyads", "null_pair_level": "dyad", "null_n_surrogates": 0}
FAMILY = {1: "a", 2: "b", 3: "a", 4: "c", 5: "d"}


def _dataset(root, n=160, seed=0, bad=True):
    rng = np.random.default_rng(seed)

    def slow(k):  # autocorrelated noise
        x = rng.standard_normal((n + 9, k))
        return np.stack([np.convolve(c, np.ones(10) / 3, "valid") for c in x.T], axis=1)
    for c, d in product("EF", FAMILY):
        p = root / "data" / f"dyad_{d}" / f"condition_{c}"
        p.mkdir(parents=True)
        shared = slow(1)
        for who in ("baby", "mom"):
            t = pd.DataFrame(slow(6) + 0.8 * slow(1) + 0.6 * shared, columns=CH)
            if bad and d == 2 and who == "baby":
                t["c1"] = np.nan
            t.to_csv(p / f"subject_{who}.csv", index=False)
    pd.DataFrame({"dyad": list(FAMILY), "family": list(FAMILY.values())}).to_csv(root / "families.csv", index=False)
    pd.DataFrame({"channel": CH, "roi": ["L", "L", "L", "R", "R", "R"]}).to_csv(root / "rois.csv", index=False)


def _dict(tmp_path, out="out", **sections):
    return {"discovery": {"root": str(tmp_path / "data"), "session_glob": "dyad_*/condition_*",
                          "level_names": ["dyad", "condition"], "file_glob": "subject_*.csv",
                          "filename_subject_regex": r"subject_(\w+)", **sections.pop("discovery", {})},
            "output_dir": str(tmp_path / out), **sections}


def _run(cfg):
    run_extract(cfg)
    return run_graphs(cfg)


def _load(tmp_path, d, c, who):
    return pd.read_csv(tmp_path / f"data/dyad_{d}/condition_{c}/subject_{who}.csv")


def test_each_network_gets_its_own_rule(tmp_path):
    _dataset(tmp_path)
    cfg = ToolkitConfig.from_dict(_dict(
        tmp_path, thresholds=RULE, connectivity={"autocorrelation_correction": "effective_df"},
        discovery={"family_file": str(tmp_path / "families.csv")},
        graphs={"pseudo_dyads": True, "pseudo_pair_level": "dyad"}))
    res = _run(cfg)
    # inter: the 95th percentile over all unrelated pairs, worked out here from the raw files
    allowed = [(i, j) for i, j in permutations(FAMILY, 2) if FAMILY[i] != FAMILY[j]]
    assert len(allowed) == 18
    corr = lambda x, y: np.corrcoef(x, y)[0, 1]  # noqa: E731
    kept_with_large_p = 0
    for d in (1, 2):
        t = pd.read_csv(tmp_path / f"out/graphs/inter/dyad_{d}/condition_E/subject_baby_vs_subject_mom/all_tested_edges.csv")
        for r in t.itertuples():
            a, b = r.source.split("_")[1], r.target.split("_")[1]
            null = np.array([corr(_load(tmp_path, i, "E", "baby")[a], _load(tmp_path, j, "E", "mom")[b]) for i, j in allowed])
            thr = np.percentile(null[np.isfinite(null)], 95)
            assert r.null_threshold == pytest.approx(thr)
            assert r.significant == (np.isfinite(r.raw_r) and r.raw_r > max(thr, 0))
            kept_with_large_p += r.significant and r.p_value >= 0.05
    assert kept_with_large_p > 0  # the p-value plays no part
    # intra: positive, corrected p < .05, no null threshold, no FDR
    t = pd.read_csv(tmp_path / "out/graphs/intra/dyad_1/condition_E/subject_mom/all_tested_edges.csv")
    assert (t.significant == ((t.raw_r > 0) & (t.p_value < 0.05))).all()
    assert "null_threshold" not in t and "p_fdr" not in t and (t.n_eff < 160).all()
    # pseudo-dyads: no pair of one family; real pairs as in the ordinary graphs
    pairs = res["pseudo_dyads"]["pairs"]
    ps = pairs[pairs.pair_type == "pseudo"]
    assert len(ps) == 36 and not (ps.dyad_a.isin(["dyad_1", "dyad_3"]) & ps.dyad_b.isin(["dyad_1", "dyad_3"])).any()
    real = pairs[pairs.pair_type == "real"].set_index(["dyad_a", "condition"]).density_valid_pairs
    x = res["inter"].set_index(["dyad", "condition"]).density_valid_pairs
    np.testing.assert_allclose(real.loc[x.index], x)


def test_intra_fdr(tmp_path):
    _dataset(tmp_path)
    df, con = _load(tmp_path, 1, "E", "mom"), ConnectivityConfig(autocorrelation_correction="effective_df")
    t0, k0 = compute_intrabrain_connectivity(df, CH, "S", ThresholdConfig(), con)
    t1, k1 = compute_intrabrain_connectivity(df, CH, "S", ThresholdConfig(intra_fdr=True), con)
    q = stats.false_discovery_control(t0.p_value)
    np.testing.assert_allclose(t1.p_fdr, q)
    assert list(t1.significant) == list((q < 0.05) & (t0.raw_r > 0)) and len(k1) <= len(k0)
    np.testing.assert_allclose(bh_adjust([.01, np.nan, .04, .03]), [.03, np.nan, .04, .04])


@pytest.mark.parametrize("sections", [
    {"thresholds": {"inter_use_p_value": False}},
    {"thresholds": {"intra_fdr": True}, "connectivity": {"method": "ccorr"}},
    {"thresholds": {"intra_fdr": True, "edge_rule": "density", "density": .2}},
    {"thresholds": {"null_model": "circular_shift", "null_n_surrogates": 0}},
    {"graphs": {"small_world_n_random": 0}},
])
def test_wrong_settings_are_refused(tmp_path, sections):
    with pytest.raises(ValueError):
        run_graphs(ToolkitConfig.from_dict(_dict(tmp_path, **sections)))


def test_family_file_must_cover_every_dyad(tmp_path):
    _dataset(tmp_path)
    f = tmp_path / "families.csv"
    pd.read_csv(f).iloc[1:].to_csv(f, index=False)
    with pytest.raises(ValueError, match="dyad_1"):
        _run(ToolkitConfig.from_dict(_dict(tmp_path, thresholds=RULE, discovery={"family_file": str(f)})))


def test_new_options_are_off_by_default(tmp_path):
    _dataset(tmp_path)
    _run(ToolkitConfig.from_dict(_dict(tmp_path)))
    d = tmp_path / "out/graphs/intra/dyad_1/condition_E/subject_mom"
    assert "small_world_index" not in pd.read_csv(d / "graph_metrics.csv") and not (d / "roi_metrics.csv").exists()
    assert "p_fdr" not in pd.read_csv(d / "all_tested_edges.csv")


# ------------------------------------------------------------------ measures

def _edges(G, extra=()):
    rows = [{"source": u, "target": v, "raw_r": w} for u, v, w in G.edges(data="weight")]
    return pd.DataFrame(rows + [{"source": a, "target": b, "raw_r": r} for a, b, r in extra])


def _weighted(G, seed=0):
    rng = np.random.default_rng(seed)
    G = nx.relabel_nodes(G, {i: f"n{i}" for i in G})
    for _, _, d in G.edges(data=True):
        d["weight"] = rng.uniform(.2, .9)
    return G


def test_measures_match_networkx():
    G = _weighted(nx.gnm_random_graph(14, 26, seed=4))
    G.add_node("isolated")   # tested, no edge kept
    G.add_node("bad")        # never computable
    t = _edges(G, [("isolated", "n0", -0.1), ("bad", "n0", np.nan)])
    g, nodes = extended_measures(G, t, np.random.default_rng(0), n_random=5)
    H = G.subgraph([n for n in G if n != "bad"]).copy()
    nodes = nodes.set_index("node")
    assert g["n_usable_nodes"] == 15 and nodes.loc["bad"].drop("n_valid_pairs").isna().all()
    L = H.subgraph(max(nx.connected_components(H), key=len)).copy()
    for X in (H, L):
        for _, _, d in X.edges(data=True):
            d["dist"] = 1 / d["weight"]
    assert g["global_efficiency_usable"] == pytest.approx(nx.global_efficiency(H))
    assert g["average_local_efficiency"] == pytest.approx(nx.local_efficiency(H))
    assert g["average_clustering_usable"] == pytest.approx(nx.average_clustering(H))
    assert g["characteristic_path_length"] == pytest.approx(nx.average_shortest_path_length(L))
    assert g["characteristic_path_length_weighted"] == pytest.approx(nx.average_shortest_path_length(L, weight="dist"))
    inv = [1 / v for a, ds in nx.all_pairs_dijkstra_path_length(H, weight="dist") for b, v in ds.items() if a != b]
    assert g["global_efficiency_weighted"] == pytest.approx(sum(inv) / (15 * 14))
    bc = nx.betweenness_centrality(H, weight="dist")
    np.testing.assert_allclose(nodes.betweenness_centrality_weighted[list(bc)], list(bc.values()))


def test_random_graphs_keep_degrees_and_sides():
    rng = np.random.default_rng(0)
    G = nx.connected_watts_strogatz_graph(18, 4, .1, seed=1)
    A = nx.to_numpy_array(G)
    R = _rewire(list(G.edges()), 18, rng, False)
    assert (R.sum(0) == A.sum(0)).all() and not (R == A).all() and np.trace(R) == 0 and (R == R.T).all()
    M = (rng.random((9, 9)) < .4).astype(float)
    e = [(i, 9 + j) for i, j in np.argwhere(M > 0)]
    R = _rewire(e, 18, rng, True)
    assert (R[:9, 9:].sum(1) == M.sum(1)).all() and (R[:9, 9:].sum(0) == M.sum(0)).all()
    assert R[:9, :9].sum() == R[9:, 9:].sum() == 0


def test_small_world_index():
    rng = np.random.default_rng(0)
    ring = nx.to_numpy_array(nx.connected_watts_strogatz_graph(40, 6, .1, seed=2))
    assert small_world(ring, rng, 30)["small_world_index"] > 1.8
    graphs = [g for g in (nx.gnm_random_graph(18, 60, seed=s) for s in range(30)) if nx.is_connected(g)][:15]
    values = [small_world(nx.to_numpy_array(g), rng, 20)["small_world_index"] for g in graphs]
    assert np.mean(values) == pytest.approx(1, abs=.08)
    star = nx.to_numpy_array(nx.star_graph(5))
    assert np.isnan(small_world(star, rng, 5)["small_world_index"])
    complete = nx.to_numpy_array(nx.complete_graph(6))  # nothing to rearrange: not "1"
    assert np.isnan(small_world(complete, rng, 5)["small_world_index"])


def _two_blocks():
    M = np.zeros((8, 8))
    M[:4, :4] = M[4:, 4:] = 1
    M[0, 5] = 1
    return M


def test_bipartite_measures():
    rng = np.random.default_rng(3)
    for s in range(5):
        M = (np.random.default_rng(s).random((7, 6)) < .4).astype(float)
        B = nx.bipartite.from_biadjacency_matrix(__import__("scipy.sparse").sparse.csr_matrix(M))
        assert bipartite_clustering_coefficient(M) == pytest.approx(nx.bipartite.robins_alexander_clustering(B))
        assert clustering_coefficient(nx.to_numpy_array(B)) == 0
        # Barber modularity: against every partition into up to 3 modules
        m = np.random.default_rng(s).random((4, 4)) * (np.random.default_rng(s + 9).random((4, 4)) < .6)
        b = (m - np.outer(m.sum(1), m.sum(0)) / m.sum()) / m.sum()
        best = 0
        for lab in product(range(3), repeat=4):
            R = np.eye(3)[list(lab)]
            best = max(best, (R.T @ b).max(0).sum())
        assert bipartite_modularity(m, rng) >= best - 1e-9
    M = _two_blocks()
    A = np.block([[np.zeros((8, 8)), M], [M.T, np.zeros((8, 8))]])
    side = np.arange(16) < 8
    assert small_world(A, rng, 30, side)["small_world_index"] > 1.1
    assert bipartite_modularity(M, rng) > .4


def test_measures_and_rois_in_the_pipeline(tmp_path):
    _dataset(tmp_path)
    cfg = lambda o: ToolkitConfig.from_dict(_dict(  # noqa: E731
        tmp_path, o, thresholds={"null_model": "none"}, graphs={
            "extended_measures": True, "small_world_n_random": 10, "roi_file": str(tmp_path / "rois.csv")}))
    r1, r2 = _run(cfg("o1")), _run(cfg("o2"))
    pd.testing.assert_frame_equal(r1["intra"], r2["intra"])  # fixed seed
    assert "small_world_index" in r1["intra"] and (r1["intra"].small_world_n_random > 0).any()
    assert {"bipartite_small_world_index", "bipartite_modularity"} <= set(r1["inter"])
    assert not {"small_world_index", "average_local_efficiency"} & set(r1["inter"])
    # c1 of baby 2 is unusable: not a zero in its ROI
    d = tmp_path / "o1/graphs/inter/dyad_2/condition_E/subject_baby_vs_subject_mom"
    n, roi = pd.read_csv(d / "node_metrics.csv").set_index("node"), pd.read_csv(d / "roi_metrics.csv")
    x = roi[(roi.participant == "Sbaby") & (roi.roi == "L")].iloc[0]
    assert x.n_channels == 2 and x.node_strength == pytest.approx(n.loc[["Sbaby_c2", "Sbaby_c3"], "node_strength"].mean())


# ------------------------------------------------------------------ study scripts

def _script(name):
    f = Path(__file__).parents[1] / f"examples/3hyper_mother_infant/{name}.py"
    spec = importlib.util.spec_from_file_location(name, f)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_example_config_is_the_agreed_rule():
    cfg = ToolkitConfig.from_yaml(Path(__file__).parents[1] / "examples/3hyper_mother_infant/config_network_thresholds.yaml")
    t = cfg.thresholds
    assert (t.null_model, t.null_percentile, t.null_n_surrogates, t.inter_use_p_value) == ("pseudo_dyads", 95, 0, False)
    assert (t.p_threshold, t.r_threshold, t.intra_fdr) == (.05, 0, False)
    assert cfg.connectivity.autocorrelation_correction == "effective_df" and not cfg.graphs.combined
    aq = _script("aq_threshold_analysis")
    c2 = aq.make_config(cfg.config_path, "x", "recommended")
    assert c2.thresholds == t and c2.connectivity == cfg.connectivity


def test_random_pairings_respect_families():
    fam = np.array(["a", "b", "a", "c", "d", "e"])
    for p in _script("aq_threshold_analysis").random_pairings(6, 50, 0, fam):
        assert sorted(p) == list(range(6)) and not np.any(fam[p] == fam)
    with pytest.raises(ValueError):
        _script("aq_threshold_analysis").random_pairings(3, 1, 0, ["a", "a", "b"])


def test_network_measures_tables(tmp_path):
    import yaml
    _dataset(tmp_path)
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(_dict(
        tmp_path, thresholds=RULE, connectivity={"autocorrelation_correction": "effective_df"},
        graphs={"small_world_n_random": 5})), encoding="utf-8")
    mod = _script("network_measures")
    spec = {s: mod.run((tmp_path / "c.yaml", tmp_path / "t", s, tmp_path / "rois.csv", tmp_path / "families.csv", "mom"))
            for s in ("main", "edge_fdr")}
    m = spec["main"]
    assert set(m) == {f"{n}_{k}" for n in ("intra_mother", "intra_infant", "inter") for k in ("graph", "nodes", "roi")}
    assert not any(k.startswith("inter") for k in spec["edge_fdr"])
    assert [len(m[k]) for k in ("intra_mother_graph", "inter_graph", "intra_infant_nodes", "inter_nodes", "inter_roi")] == [10, 10, 60, 120, 40]
    assert set(m["inter_roi"].side) == {"mother", "infant"}
    x = m["intra_infant_nodes"].set_index(["dyad", "condition", "node"]).node_strength
    f = pd.read_csv(tmp_path / "t/toolkit/main/graphs/intra/dyad_4/condition_F/subject_baby/node_metrics.csv").set_index("node")
    assert x["dyad_4", "condition_F", "Sbaby_c3"] == pytest.approx(f.loc["Sbaby_c3", "node_strength"])
