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

v2.2: the combined two-brain graph and density over valid channel pairs.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hyperscanning_toolkit.config import GraphConfig, ToolkitConfig
from hyperscanning_toolkit.graphs import (
    build_combined_graph,
    compute_combined_graph_metrics,
    detect_communities,
    valid_pair_density,
)
from hyperscanning_toolkit.pipeline import run_all


def _table(rows):
    """rows: (source, target, r, kept)"""
    t = pd.DataFrame(rows, columns=["source", "target", "raw_r", "significant"])
    t["p_value"] = np.where(t.significant, 0.01, 0.5)
    t["weight"] = t.raw_r.where(t.significant, 0.0)
    return t


def _two_brain_example():
    # A: a1-a2 strongly coupled, a3-a4 strongly coupled; same in B. One shared module is
    # created by inter-brain edges a1-b1, a2-b2 (and a1-b2); the rest stays within each brain.
    intra_a = _table([("A_a1", "A_a2", .8, True), ("A_a3", "A_a4", .8, True), ("A_a1", "A_a3", .1, False),
                      ("A_a2", "A_a4", .1, False), ("A_a1", "A_a4", .1, False), ("A_a2", "A_a3", .1, False)])
    intra_b = _table([("B_b1", "B_b2", .8, True), ("B_b3", "B_b4", .8, True), ("B_b1", "B_b3", .1, False),
                      ("B_b2", "B_b4", .1, False), ("B_b1", "B_b4", .1, False), ("B_b2", "B_b3", .1, False)])
    inter = _table([(f"A_a{i}", f"B_b{j}", .1, False) for i in range(1, 5) for j in range(1, 5)])
    for s, t in [("A_a1", "B_b1"), ("A_a2", "B_b2"), ("A_a1", "B_b2")]:
        k = (inter.source == s) & (inter.target == t)
        inter.loc[k, ["raw_r", "significant", "weight"]] = [.7, True, .7]
    return intra_a, intra_b, inter


def test_combined_graph_finds_shared_module():
    intra_a, intra_b, inter = _two_brain_example()
    G = build_combined_graph(intra_a, intra_b, inter, "A", "B")
    assert G.number_of_nodes() == 8 and G.number_of_edges() == 7
    comms = detect_communities(G, "greedy")
    m = compute_combined_graph_metrics(G, comms, [intra_a, intra_b, inter])
    shared = next(c for c in comms if "A_a1" in c)
    assert shared == {"A_a1", "A_a2", "B_b1", "B_b2"}
    assert m["n_modules"] == 3 and m["n_mixed_modules"] == 1
    assert m["inter_edges_in_modules"] == 3 and m["within_edges_in_modules"] == 4
    assert m["inter_within_ratio"] == pytest.approx(0.75)
    assert m["mixed_module_share"] == pytest.approx(1 / 3)
    assert m["density_valid_pairs"] == pytest.approx(7 / 28)


def test_no_inter_edges_gives_zero_ratio_and_no_mixed_modules():
    intra_a, intra_b, inter = _two_brain_example()
    inter[["significant", "weight"]] = [False, 0.0]
    G = build_combined_graph(intra_a, intra_b, inter, "A", "B")
    m = compute_combined_graph_metrics(G, detect_communities(G), [intra_a, intra_b, inter])
    assert m["inter_within_ratio"] == 0 and m["n_mixed_modules"] == 0


def test_bad_channel_is_not_a_node_and_not_counted_in_density():
    intra_a, intra_b, inter = _two_brain_example()
    for t in (intra_a, inter):  # channel a4 is all-NaN: every pair with it has no value
        bad = (t.source == "A_a4") | (t.target == "A_a4")
        t.loc[bad, ["raw_r", "significant", "weight"]] = [np.nan, False, 0.0]
    G = build_combined_graph(intra_a, intra_b, inter, "A", "B")
    assert "A_a4" not in G and G.number_of_nodes() == 7
    assert valid_pair_density(intra_a) == pytest.approx(1 / 3)   # 1 kept of 3 valid pairs (not 6)


def test_louvain_is_reproducible_with_a_seed():
    intra_a, intra_b, inter = _two_brain_example()
    G = build_combined_graph(intra_a, intra_b, inter, "A", "B")
    c1 = detect_communities(G, "louvain", seed=3, n_runs=5)
    c2 = detect_communities(G, "louvain", seed=3, n_runs=5)
    assert sorted(map(sorted, c1)) == sorted(map(sorted, c2))


def test_graph_config_validation():
    with pytest.raises(ValueError):
        GraphConfig(community_method="spectral")
    with pytest.raises(ValueError):
        GraphConfig(resolution=0)


def _dataset(root: Path, rng):
    n = 300
    for d in ("d1", "d2"):
        shared = rng.normal(size=n).cumsum()
        for s in ("1", "2"):
            folder = root / "cond" / f"dyad_{d}" / "session_1"
            folder.mkdir(parents=True, exist_ok=True)
            cols = {f"ch{k}": shared * (k < 2) + rng.normal(size=n).cumsum() for k in range(4)}
            pd.DataFrame(cols).to_csv(folder / f"subject_{s}.csv", index=False)


def test_pipeline_writes_combined_graphs(tmp_path):
    _dataset(tmp_path / "data", np.random.default_rng(0))
    cfg = ToolkitConfig.from_dict({
        "discovery": {"root": str(tmp_path / "data"), "file_glob": "subject_*.csv"},
        "connectivity": {"autocorrelation_correction": "effective_df"},
        "graphs": {"combined": True},
        "output_dir": str(tmp_path / "out"),
    })
    res = run_all(cfg)
    comb = res["combined"]
    assert len(comb) == 2 and set(comb.graph_type) == {"combined"}
    assert {"inter_within_ratio", "mixed_module_share", "modularity", "density_valid_pairs"} <= set(comb.columns)
    d = tmp_path / "out" / "graphs" / "combined" / "cond" / "dyad_d1" / "session_1" / "subject_1_vs_subject_2"
    for f in ("adjacency_matrix.csv", "edge_table.csv", "modules.csv", "graph_metrics.csv",
              "node_metrics.csv", "run_metadata.json"):
        assert (d / f).exists(), f
    # the combined graph holds exactly the kept edges of the three separate graphs
    base = tmp_path / "out" / "graphs"
    kept = sum(len(pd.read_csv(p)) for p in [
        base / "intra/cond/dyad_d1/session_1/subject_1/edge_table.csv",
        base / "intra/cond/dyad_d1/session_1/subject_2/edge_table.csv",
        base / "inter/cond/dyad_d1/session_1/subject_1_vs_subject_2/edge_table.csv"])
    assert len(pd.read_csv(d / "edge_table.csv")) == kept


def test_combined_graph_is_off_by_default(tmp_path):
    _dataset(tmp_path / "data", np.random.default_rng(0))
    cfg = ToolkitConfig.from_dict({"discovery": {"root": str(tmp_path / "data"), "file_glob": "subject_*.csv"},
                                   "output_dir": str(tmp_path / "out")})
    res = run_all(cfg)
    assert "combined" not in res
    assert not (tmp_path / "out" / "graphs" / "combined").exists()
