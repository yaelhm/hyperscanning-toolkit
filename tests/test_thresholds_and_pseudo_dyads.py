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

v2.3: density threshold, Fisher z weights, strength over all edges, pseudo-dyad graphs, and the
mixed model of the mother-infant study script.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hyperscanning_toolkit.config import ConnectivityConfig, ThresholdConfig, ToolkitConfig
from hyperscanning_toolkit.connectivity import compute_interbrain_connectivity, compute_intrabrain_connectivity
from hyperscanning_toolkit.graphs import all_edges_strength
from hyperscanning_toolkit.pipeline import run_extract, run_graphs

CH = ["c1", "c2", "c3", "c4"]


def _tables(seed=0, n=200):
    rng = np.random.default_rng(seed)
    s = rng.standard_normal(n)
    return [pd.DataFrame({c: rng.standard_normal(n) + 0.4 * s for c in CH}) for _ in range(2)]


def _dataset(root, n_dyads=4, n=150, seed=0):
    rng = np.random.default_rng(seed)
    for c in ("E", "F"):
        for d in range(1, n_dyads + 1):
            p = root / f"dyad_{d}" / f"condition_{c}"
            p.mkdir(parents=True)
            shared = rng.standard_normal(n)
            for who in ("baby", "mom"):
                pd.DataFrame({k: rng.standard_normal(n) + shared for k in CH}).to_csv(p / f"subject_{who}.csv", index=False)


def _cfg(tmp_path, out="out", **sections):
    return ToolkitConfig.from_dict({
        "discovery": {"root": str(tmp_path / "data"), "session_glob": "dyad_*/condition_*",
                      "level_names": ["dyad", "condition"], "file_glob": "subject_*.csv",
                      "filename_subject_regex": r"subject_(\w+)"},
        "output_dir": str(tmp_path / out), **sections})


def _run(cfg):
    run_extract(cfg)
    return run_graphs(cfg)


@pytest.mark.parametrize("density", [0.1, 0.25, 0.5])
def test_density_keeps_the_strongest_positive_edges(density):
    a, b = _tables()
    t, kept = compute_interbrain_connectivity(a, b, CH, CH, "A", "B", ThresholdConfig(edge_rule="density", density=density))
    k = round(density * 16)
    assert len(kept) == k
    assert set(kept.raw_r) == set(np.sort(t.raw_r)[::-1][:k]) and (kept.raw_r > 0).all()


def test_density_ignores_missing_pairs_and_never_keeps_negative_edges():
    a, b = _tables()
    b["c1"] = np.nan
    b["c2"], b["c3"] = -a["c1"], -a["c2"]
    t, kept = compute_interbrain_connectivity(a, b, CH, CH, "A", "B", ThresholdConfig(edge_rule="density", density=1.0))
    assert len(kept) == (t.raw_r > 0).sum() < 12


def test_fisher_z_changes_weights_not_edges():
    a, _ = _tables()
    t0, k0 = compute_intrabrain_connectivity(a, CH, "A", ThresholdConfig())
    t1, k1 = compute_intrabrain_connectivity(a, CH, "A", ThresholdConfig(edge_weight="fisher_z"))
    assert list(t0.significant) == list(t1.significant) and len(k0) > 0
    np.testing.assert_allclose(k1.weight, np.arctanh(k0.weight))
    np.testing.assert_array_equal(t0.raw_r, t1.raw_r)


def test_all_edges_strength_uses_every_finite_edge():
    t = pd.DataFrame({"source": ["a", "a", "b"], "target": ["b", "c", "c"], "raw_r": [0.5, -0.2, np.nan]})
    s = all_edges_strength(t, ["a", "b", "c"]).set_index("node")
    assert list(s.n_all_edges) == [2, 1, 1]
    assert s.loc["a", "strength_all_edges_z"] == pytest.approx(np.arctanh(.5) + np.arctanh(-.2))
    assert s.loc["c", "mean_all_edges_z"] == pytest.approx(np.arctanh(-.2))


@pytest.mark.parametrize("thresholds, connectivity, graphs", [
    ({"edge_rule": "strongest"}, {}, {}),
    ({"edge_rule": "density"}, {}, {}),
    ({"edge_rule": "density", "density": 20}, {}, {}),
    ({"density": 0.2}, {}, {}),
    ({"edge_rule": "density", "density": 0.2, "null_model": "pseudo_dyads", "null_pair_level": "dyad"}, {}, {}),
    ({"edge_weight": "z"}, {}, {}),
    ({"edge_weight": "fisher_z"}, {"method": "wtc", "sampling_rate": 5, "frequency_band": [0.1, 0.5]}, {}),
    ({}, {"method": "wtc", "sampling_rate": 5, "frequency_band": [0.1, 0.5]}, {"all_edges_strength": True}),
    ({}, {}, {"pseudo_dyads": True}),
    ({}, {}, {"pseudo_dyads": True, "pseudo_pair_level": "pair"}),
    ({"null_model": "circular_shift"}, {}, {"pseudo_dyads": True, "pseudo_pair_level": "dyad"}),
])
def test_wrong_settings_are_refused(tmp_path, thresholds, connectivity, graphs):
    with pytest.raises(ValueError):
        run_graphs(_cfg(tmp_path, thresholds=thresholds, connectivity=connectivity, graphs=graphs))


def test_new_options_are_off_by_default(tmp_path):
    _dataset(tmp_path / "data", n_dyads=2)
    res = _run(_cfg(tmp_path))
    assert "pseudo_dyads" not in res and not (tmp_path / "out/graphs/pseudo_dyads").exists()
    d = tmp_path / "out/graphs/inter/dyad_1/condition_E/subject_baby_vs_subject_mom"
    assert "mean_all_edges_z" not in pd.read_csv(d / "node_metrics.csv")


@pytest.mark.parametrize("thresholds, correction", [
    ({"r_threshold": 0.01}, "none"), ({}, "effective_df"),
    ({"edge_rule": "density", "density": 0.3, "edge_weight": "fisher_z"}, "none")])
def test_pseudo_dyad_tables(tmp_path, thresholds, correction):
    _dataset(tmp_path / "data")
    res = _run(_cfg(tmp_path, thresholds=thresholds, connectivity={"autocorrelation_correction": correction},
                    graphs={"pseudo_dyads": True, "pseudo_pair_level": "dyad", "all_edges_strength": True}))
    pairs, nodes = res["pseudo_dyads"]["pairs"], res["pseudo_dyads"]["nodes"]
    assert (pairs.pair_type == "real").sum() == 8 and (pairs.pair_type == "pseudo").sum() == 2 * 4 * 3
    assert ((pairs.dyad_a == pairs.dyad_b) == (pairs.pair_type == "real")).all()
    # real pairs: the same numbers as in the ordinary graphs
    cols = ["node_strength", "degree", "n_all_edges", "strength_all_edges_z", "mean_all_edges_z"]
    for d in range(1, 5):
        f = tmp_path / f"out/graphs/inter/dyad_{d}/condition_F/subject_baby_vs_subject_mom/node_metrics.csv"
        x = pd.read_csv(f).set_index("node")[cols]
        y = nodes[(nodes.dyad_a == f"dyad_{d}") & (nodes.dyad_b == f"dyad_{d}") & (nodes.condition == "condition_F")]
        np.testing.assert_allclose(y.set_index("node").loc[x.index, cols].to_numpy(float), x.to_numpy(float), atol=1e-12)
    # a pseudo pair: baby of dyad 1 with mother of dyad 3, computed directly
    a, b = [pd.read_csv(tmp_path / f"data/dyad_{d}/condition_E/subject_{w}.csv") for d, w in ((1, "baby"), (3, "mom"))]
    _, kept = compute_interbrain_connectivity(a, b, CH, CH, "Sbaby", "Smom", ThresholdConfig(**thresholds),
                                              ConnectivityConfig(autocorrelation_correction=correction))
    y = nodes[(nodes.dyad_a == "dyad_1") & (nodes.dyad_b == "dyad_3") & (nodes.condition == "condition_E") & (nodes.subject == "mom")]
    np.testing.assert_allclose(y.set_index("node").node_strength,
                               kept.groupby("target").weight.sum().reindex(y.node, fill_value=0), atol=1e-12)
    # partners share a signal, strangers do not
    m = nodes.groupby("pair_type").mean_all_edges_z.mean()
    assert m["real"] > 0.3 and abs(m["pseudo"]) < 0.1


def test_pseudo_max_pairs_is_reproducible(tmp_path):
    _dataset(tmp_path / "data")
    g = {"pseudo_dyads": True, "pseudo_pair_level": "dyad", "pseudo_max_pairs": 5, "pseudo_seed": 3}
    a, b = [_run(_cfg(tmp_path, out=o, graphs=g))["pseudo_dyads"]["pairs"] for o in ("o1", "o2")]
    assert (a.pair_type == "pseudo").sum() == 10
    pd.testing.assert_frame_equal(a, b)


def test_density_shortfall_is_reported(tmp_path, capsys):
    _dataset(tmp_path / "data", n_dyads=1)
    p = tmp_path / "data/dyad_1/condition_E/subject_mom.csv"
    (-pd.read_csv(p)).to_csv(p, index=False)
    _run(_cfg(tmp_path, thresholds={"edge_rule": "density", "density": 0.5}))
    assert "fewer than the 8 that density 0.5 asks for" in capsys.readouterr().out


def _study():
    f = Path(__file__).parents[1] / "examples/3hyper_mother_infant/aq_threshold_analysis.py"
    spec = importlib.util.spec_from_file_location("aq_threshold_analysis", f)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("sd_u", [0.0, 1.0])
def test_study_mixed_model_matches_statsmodels(sd_u):
    sm = pytest.importorskip("statsmodels.api")
    rng = np.random.default_rng(1)
    g = np.delete(np.repeat(np.arange(30), 3), [4, 20])
    X = np.column_stack([np.ones(len(g)), rng.standard_normal((len(g), 2))])
    y = X @ [1, .5, -.3] + sd_u * rng.standard_normal(30)[g] + rng.standard_normal(len(g))
    b, V, lam = _study().fit_random_intercept(y, X, g)
    r = sm.MixedLM(y, X, g).fit(reml=True)
    np.testing.assert_allclose(b, r.fe_params, atol=2e-3)
    if lam == 0:  # variance at its bound: the exact answer is OLS (statsmodels' numerical SEs fail here)
        np.testing.assert_allclose(np.sqrt(np.diag(V)), sm.OLS(y, X).fit().bse, rtol=1e-6)
    else:
        np.testing.assert_allclose(np.sqrt(np.diag(V)), r.bse_fe, rtol=2e-2)


def test_study_pairings_and_fdr():
    s = _study()
    for p in s.random_pairings(6, 50, 0):
        assert sorted(p) == list(range(6)) and not np.any(p == np.arange(6))
    np.testing.assert_allclose(s.bh([.01, .04, .03, np.nan]), [.03, .04, .04, np.nan])
