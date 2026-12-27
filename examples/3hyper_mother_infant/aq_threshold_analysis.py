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

Study script (nothing here is imported by the toolkit): is the association between maternal AQ
and inter-brain node strength specific to real mother-infant pairs, and does it depend on how edges are selected?

1. Runs the toolkit once per edge specification: "recommended" (inter-brain edges above the 95th
   percentile of the same channel pair in all unrelated pairs of the same task), the original threshold (r > .01, p < .05), the
   same edges with Fisher z weights, the autocorrelation-corrected threshold, and the strongest
   10-50% of edges. Every run also computes all pseudo-dyads (graphs.pseudo_dyads). "all_edges_z"
   uses the mean Fisher z of all tested edges, with no selection. Unusable channels are left out.
2. Fits  strength ~ AQ x Condition + InfantAge + InfantSex + (1 | mother)  by REML, for each
   node (or ROI) of the mother and of the infant, and for the density of the network, and reads off the AQ slope in each condition.
3. Fits the same model to the strength of each real pair minus what is expected from its two
   members with unrelated partners (an additive model, mean + mother + infant, fitted to all
   unrelated pairs of the condition). This removes AQ effects that a mother's signal would show
   with any partner: columns slope_vs_unrelated, p_vs_unrelated. Rely on all_edges_z here: with
   a threshold, strength is not additive and some of such an effect can remain.
4. Compares the mean level of real pairs with one-to-one random re-pairings, --n-perm times.

Changed in 2.4.1: the AQ slope is no longer compared with the slopes of re-paired dyads (old column
p_real_vs_random of aq_slopes.csv and aq_condition_interaction.csv). That test was invalid: when
real pairs are coupled, their strengths also vary more than those of random pairs, so real slopes
vary more too, and it was significant in 14-37% of simulated studies without any AQ effect.

participants.csv needs the columns dyad, AQ, infant_age, infant_sex (sex coded 0/1). Add a column
family if some families came more than once: their members are then never paired as strangers. --roi-map
is optional: a CSV with the columns channel, roi; nodes are then averaged within ROI.

    python aq_threshold_analysis.py --config config.yaml --participants participants.csv --output <new folder>

Outputs: aq_slopes.csv (slopes, 95% CI, p and BH-corrected p, for both models),
aq_condition_interaction.csv, real_vs_random_level.csv, edges_kept.csv,
intra_node_strength.csv (for the intra-brain models), and one toolkit output folder per run.

The slopes' CIs are Wald intervals. For the tables of the paper, use the R model (lmerTest).
Random pairing keeps each person's own signal and the condition, so it does not rule out
movement or body signals that two partners share in real time.
"""

import argparse
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import chi2, norm

from hyperscanning_toolkit.config import ToolkitConfig
from hyperscanning_toolkit.pipeline import run_extract, run_graphs

SPECS = {
    "recommended": {"p_threshold": 0.05, "r_threshold": 0.0, "null_model": "pseudo_dyads", "null_pair_level": "dyad",
                    "null_percentile": 95.0, "null_n_surrogates": 0, "inter_use_p_value": False},
    "original": {"p_threshold": 0.05, "r_threshold": 0.01},
    "original_fisher_z": {"p_threshold": 0.05, "r_threshold": 0.01, "edge_weight": "fisher_z"},
    "corrected": {"p_threshold": 0.05, "r_threshold": 0.0},
    **{f"density_{d}": {"edge_rule": "density", "density": d / 100} for d in (10, 20, 30, 40, 50)},
}


# ----------------------------------------------------------------------------- mixed model

def fit_random_intercept(y, X, groups):
    """REML fit of y = X b + u_group + e. Returns (b, covariance of b, var_u / var_e)."""
    _, g = np.unique(groups, return_inverse=True)
    m = np.bincount(g).astype(float)
    n, p = X.shape
    yX = np.column_stack([y, X])
    means = np.stack([np.bincount(g, weights=c) for c in yX.T], axis=1) / m[:, None]

    def solve(lam):
        t = 1 - 1 / np.sqrt(1 + m * lam)
        w = yX - (t[:, None] * means)[g]
        yy, XX = w[:, 0], w[:, 1:]
        A = XX.T @ XX
        b = np.linalg.solve(A, XX.T @ yy)
        rss = float(np.sum((yy - XX @ b) ** 2))
        dev = (n - p) * np.log(rss) + np.sum(np.log1p(m * lam)) + np.linalg.slogdet(A)[1]
        return dev, b, A, rss

    opt = minimize_scalar(lambda q: solve(np.exp(q))[0], bounds=(-10, 8), method="bounded",
                          options={"xatol": 1e-3})
    lam = float(np.exp(opt.x))
    if solve(0.0)[0] <= opt.fun:
        lam = 0.0
    _, b, A, rss = solve(lam)
    return b, np.linalg.inv(A) * rss / (n - p), lam


def aq_slopes(Y, partner, aq, age, sex):
    """Y[condition, mother, infant]; mother m is paired with infant partner[m]. Returns the AQ slope
    per condition, their covariance, and the mean of Y over the pairs used."""
    n_c, n_m, _ = Y.shape
    c, m = [a.ravel() for a in np.meshgrid(np.arange(n_c), np.arange(n_m), indexing="ij")]
    k = partner[m]
    y = Y[c, m, k]
    ok = np.isfinite(y) & np.isfinite(aq[m]) & np.isfinite(age[k]) & np.isfinite(sex[k])
    y, c, m, k = y[ok], c[ok], m[ok], k[ok]
    D = (c[:, None] == np.arange(n_c)).astype(float)
    cov = [v - v.mean() for v in (age[k], sex[k]) if np.ptp(v) > 0]
    X = np.column_stack([D, D * aq[m][:, None], *cov])
    if np.ptp(y) == 0 or np.linalg.matrix_rank(X) < X.shape[1]:
        return np.full(n_c, np.nan), np.full((n_c, n_c), np.nan), float(y.mean()), float(y.std())
    b, V, _ = fit_random_intercept(y, X, m)
    s = slice(n_c, 2 * n_c)
    return b[s], V[s, s], float(y.mean()), float(y.std(ddof=1))


def minus_unrelated(Y):
    """Y[condition, mother, infant] -> the real pairs (diagonal) minus the value expected from the
    unrelated pairs: per condition, the additive model  mean + mother + infant  is fitted by least
    squares to the unrelated pairs and predicted for the real ones. NaN where a member has none."""
    out, n = np.full_like(Y, np.nan), Y.shape[1]
    for c, y in enumerate(Y):
        m, k = np.nonzero(np.isfinite(y) & ~np.eye(n, dtype=bool))
        X = np.zeros((len(m), 2 * n))
        X[np.arange(len(m)), m] = X[np.arange(len(m)), n + k] = 1
        b = np.linalg.pinv(X.T @ X) @ (X.T @ y[m, k])
        for i in set(m) & set(k):
            out[c, i, i] = y[i, i] - b[i] - b[n + i]
    return out


def interaction_wald(b, V):
    L = np.column_stack([-np.ones(len(b) - 1), np.eye(len(b) - 1)])
    d = L @ b
    return float(d @ np.linalg.solve(L @ V @ L.T, d)) if np.all(np.isfinite(V)) else np.nan


def random_pairings(n, n_perm, seed, family=None):
    """One-to-one pairings in which nobody gets the real partner or a partner of the same family."""
    rng, out, tries = np.random.default_rng(seed), [], 0
    fam = np.arange(n) if family is None else np.asarray(family)
    while len(out) < n_perm:
        p = rng.permutation(n)
        if not np.any(fam[p] == fam):
            out.append(p)
        tries += 1
        if tries > 10000 * (len(out) + 1):
            raise ValueError("no one-to-one pairing of unrelated partners was found")
    return out


def two_sided_p(value, null):
    null = null[np.isfinite(null)]
    if not np.isfinite(value) or len(null) == 0:
        return np.nan
    lo, hi = 1 + np.sum(null <= value), 1 + np.sum(null >= value)
    return float(min(1.0, 2 * min(lo, hi) / (len(null) + 1)))


def bh(p):
    p = np.asarray(p, dtype=float)
    out, ok = np.full(len(p), np.nan), np.isfinite(p)
    q = p[ok]
    o = np.argsort(q)[::-1]
    adj = np.minimum.accumulate(q[o] * len(q) / np.arange(len(q), 0, -1))
    r = np.empty(len(q))
    r[o] = np.minimum(adj, 1)
    out[ok] = r
    return out


# ----------------------------------------------------------------------------- toolkit runs

def number(x):
    m = re.search(r"\d+", str(x))
    return int(m.group()) if m else str(x)


def make_config(config, out, name, participants=None):
    cfg = ToolkitConfig.from_yaml(config)
    for k, v in {"null_model": "none", "edge_rule": "significance", "density": None,
                 "edge_weight": "value", "inter_use_p_value": True, "intra_fdr": False, **SPECS[name]}.items():
        setattr(cfg.thresholds, k, v)
    cfg.connectivity.method = "pearson"
    cfg.connectivity.autocorrelation_correction = "effective_df" if name in ("corrected", "recommended") else "none"
    if participants and "family" in pd.read_csv(participants, nrows=0).columns:
        cfg.discovery.family_file = str(Path(participants).resolve())
    cfg.graphs.pseudo_dyads, cfg.graphs.pseudo_pair_level = True, "dyad"
    cfg.graphs.pseudo_max_pairs = 0
    cfg.graphs.all_edges_strength = True
    cfg.output_dir = str(Path(out) / "toolkit" / name)
    return cfg


def run_spec(args):
    config, out, name, participants, roi_map, n_perm, seed, mother, all_edges = args
    cfg = make_config(config, out, name, participants)
    run_extract(cfg)
    res = run_graphs(cfg)
    nodes, network = res["pseudo_dyads"]["nodes"], res["pseudo_dyads"]["pairs"]
    nodes = nodes[nodes.n_all_edges > 0]  # channels that could not be used are not zeros
    cond = [c for c in cfg.discovery.level_names if c != "dyad"][0]

    # How many edges were kept, real pairs only
    intra = res["intra"].assign(graph=lambda d: "intra_" + d.subject.astype(str))
    kept = pd.concat([res["inter"].assign(graph="inter"), intra])[["graph", cond, "density_valid_pairs"]]
    kept = kept.groupby(["graph", cond]).density_valid_pairs.mean().mul(100).rename("pct_edges_kept").reset_index()
    kept.insert(0, "specification", name)
    if name == "corrected":
        rows = []
        for f in Path(cfg.output_dir, "graphs").glob("int*/**/all_tested_edges.csv"):
            t = pd.read_csv(f)
            t = t[np.isfinite(t.raw_r)]
            rel = f.relative_to(Path(cfg.output_dir, "graphs")).parts
            lev = dict(zip(cfg.discovery.level_names, rel[1:-2]))
            g = "inter" if rel[0] == "inter" else "intra_" + rel[-2].replace("subject_", "")
            rows.append((g, lev[cond], 100 * np.mean((bh(t.p_value) < 0.05) & (t.raw_r > 0)), t.n_eff.median()))
        r = pd.DataFrame(rows, columns=["graph", cond, "pct_kept_after_edge_fdr", "median_n_eff"])
        kept = kept.merge(r.groupby(["graph", cond]).mean().reset_index(), on=["graph", cond])

    intra_nodes = []
    for f in Path(cfg.output_dir, "graphs", "intra").glob("**/node_metrics.csv"):
        rel = f.relative_to(Path(cfg.output_dir, "graphs", "intra")).parts
        t = pd.read_csv(f)[["node", "node_strength", "mean_all_edges_z"]]
        for k, v in list(zip(cfg.discovery.level_names, rel[:-2]))[::-1]:
            t.insert(0, k, v)
        t.insert(0, "subject", rel[-2].replace("subject_", ""))
        t.insert(0, "specification", name)
        intra_nodes.append(t)

    # Arrays indexed by condition, mother, infant
    who = pd.read_csv(participants)
    who["dyad"] = who.dyad.map(number)
    if who.dyad.duplicated().any():
        raise ValueError("participants file: a dyad appears more than once")
    who = who.set_index("dyad")
    mum_is_2 = sorted(nodes.subject.unique()).index(mother) == 1
    nodes, network = [t.assign(mum=t["dyad_b" if mum_is_2 else "dyad_a"].map(number),
                               child=t["dyad_a" if mum_is_2 else "dyad_b"].map(number)) for t in (nodes, network)]
    dyads = sorted(set(nodes.mum) & set(nodes.child) & set(who.index))
    missing = sorted((set(nodes.mum) | set(nodes.child)) - set(who.index))
    if missing:
        print(f"  WARNING: not in the participants file, left out: {missing}")
    who = who.loc[dyads]
    aq, age, sex = [who[c].to_numpy(float) for c in ("AQ", "infant_age", "infant_sex")]
    aq = aq - np.nanmean(aq)
    conds, ix = sorted(nodes[cond].unique()), {d: i for i, d in enumerate(dyads)}
    nodes = nodes[nodes.mum.isin(ix) & nodes.child.isin(ix)]
    unit = "channel"
    if roi_map:
        rm = pd.read_csv(roi_map).set_index("channel").roi
        nodes = nodes.assign(roi=nodes.channel.map(rm)).dropna(subset=["roi"])
        unit = "roi"
        if nodes.empty:
            raise ValueError("no channel name in the ROI map matches the data")
    measures = {name: "node_strength"}
    if all_edges:
        measures["all_edges_z"] = "mean_all_edges_z"
    family = who["family"].astype(str).to_numpy() if "family" in who else None
    pairings, real = random_pairings(len(dyads), n_perm, seed, family), np.arange(len(dyads))
    network = network[network.mum.isin(ix) & network.child.isin(ix)]
    todo = [("mother" if subject == mother else "infant", u, spec, col, d)
            for (subject, u), d in nodes.groupby(["subject", unit]) for spec, col in measures.items()]
    todo.append(("whole network", "density", name, "density_valid_pairs", network))
    slopes, inter, level = [], [], []
    for side, u, spec, col, d in todo:
        v = d.groupby([cond, "mum", "child"])[col].mean().reset_index()
        Y = np.full((len(conds), len(dyads), len(dyads)), np.nan)
        Y[v[cond].map(conds.index), v.mum.map(ix), v.child.map(ix)] = v[col]
        b, V, mean, sd = aq_slopes(Y, real, aq, age, sex)
        b2, V2, _, _ = aq_slopes(minus_unrelated(Y), real, aq, age, sex)
        nm = np.array([aq_slopes(Y, p, aq, age, sex)[2] for p in pairings])
        key = {"specification": spec, "side": side, unit: u}
        for i, c in enumerate(conds):
            se, se2 = np.sqrt(V[i, i]), np.sqrt(V2[i, i])
            yc = Y[i][real, real]
            slopes.append({**key, cond: c, "n_dyads": int(np.isfinite(yc).sum()), "mean": np.nanmean(yc),
                           "sd": np.nanstd(yc, ddof=1), "pct_zero": 100 * np.mean(yc[np.isfinite(yc)] == 0),
                           "slope": b[i], "ci_low": b[i] - 1.96 * se, "ci_high": b[i] + 1.96 * se,
                           "p_wald": 2 * norm.sf(abs(b[i] / se)),
                           "slope_standardized": b[i] * np.nanstd(aq, ddof=1) / sd if sd > 0 else np.nan,
                           "slope_vs_unrelated": b2[i], "ci_low_vs_unrelated": b2[i] - 1.96 * se2,
                           "ci_high_vs_unrelated": b2[i] + 1.96 * se2,
                           "p_vs_unrelated": 2 * norm.sf(abs(b2[i] / se2))})
        w, w2 = interaction_wald(b, V), interaction_wald(b2, V2)
        inter.append({**key, "wald_chi2": w, "df": len(conds) - 1, "p_wald": chi2.sf(w, len(conds) - 1),
                      "wald_chi2_vs_unrelated": w2, "p_vs_unrelated": chi2.sf(w2, len(conds) - 1)})
        level.append({**key, "mean_real": mean, "mean_random": nm.mean(),
                      "random_2.5%": np.percentile(nm, 2.5), "random_97.5%": np.percentile(nm, 97.5),
                      "p_real_vs_random": two_sided_p(mean, nm)})
    return [pd.DataFrame(slopes), pd.DataFrame(inter), pd.DataFrame(level), kept,
            pd.concat(intra_nodes, ignore_index=True)]


def main(argv=None):
    ap = argparse.ArgumentParser(description="AQ and inter-brain node strength: real vs random dyads, by threshold")
    ap.add_argument("--config", required=True)
    ap.add_argument("--participants", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--roi-map")
    ap.add_argument("--mother", default="mom", help="subject id of the mother in the file names")
    ap.add_argument("--n-perm", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=20261223)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--specs", nargs="+", default=list(SPECS), choices=list(SPECS))
    a = ap.parse_args(argv)
    out = Path(a.output)
    if out.exists() and any(out.iterdir()):
        ap.error(f"{out} is not empty; give a new folder so that earlier results are kept")
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(a.config, out, s, a.participants, a.roi_map, a.n_perm, a.seed, a.mother, s == a.specs[0]) for s in a.specs]
    with ProcessPoolExecutor(min(a.jobs, len(jobs))) as ex:
        parts = list(ex.map(run_spec, jobs))
    names = ["aq_slopes", "aq_condition_interaction", "real_vs_random_level", "edges_kept", "intra_node_strength"]
    tables = {n: pd.concat([p[i] for p in parts], ignore_index=True) for i, n in enumerate(names)}
    # BH within each specification and side: all nodes (x conditions for the slopes)
    for n in names[:3]:
        t = tables[n]
        for p in [c for c in ("p_wald", "p_vs_unrelated", "p_real_vs_random") if c in t]:
            t[p + "_fdr"] = t.groupby(["specification", "side"])[p].transform(lambda q: bh(q.to_numpy()))
    for n, t in tables.items():
        t.to_csv(out / f"{n}.csv", index=False)
    print(f"Random pairings: {a.n_perm}, seed {a.seed}. Tables saved in {out}")
    return tables


if __name__ == "__main__":
    main()
