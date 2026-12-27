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

Study script (nothing here is imported by the toolkit): all graph measures, separately for the
mother's intra-brain, the infant's intra-brain and the inter-brain network, in tables ready for
statistics. Edge rules are those of the config; the intra-brain networks are also computed with
FDR over channel pairs, as a sensitivity analysis (specification "edge_fdr").

    python network_measures.py --config config_network_thresholds.yaml --output <new folder> --roi-map rois.csv --families families.csv

rois.csv:      columns channel (as in the data, e.g. HbO_CH1), roi. Optional; without it, no ROI tables.
families.csv:  columns dyad, family (one row per dyad). Leave out only if every family came once.

Outputs, for each network (intra_mother, intra_infant, inter):
    <network>_graph.csv   one row per dyad and condition: density, efficiency, small-world index, ...
    <network>_nodes.csv   one row per channel: node strength, centralities, ...
    <network>_roi.csv     the node measures averaged over the usable channels of each ROI
and edges_kept.csv. In the inter-brain node and ROI tables, `side` says whose channel it is.
See README.md for the meaning of each measure and for those that are 0 by construction.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import pandas as pd

from hyperscanning_toolkit.config import ToolkitConfig
from hyperscanning_toolkit.pipeline import run_extract, run_graphs


def run(args):
    config, out, spec, roi_map, families, mother = args
    cfg = ToolkitConfig.from_yaml(config)
    cfg.graphs.extended_measures = cfg.graphs.all_edges_strength = True
    cfg.graphs.combined = cfg.graphs.pseudo_dyads = False
    if roi_map:
        cfg.graphs.roi_file = str(Path(roi_map).resolve())
    if families:
        cfg.discovery.family_file = str(Path(families).resolve())
    if spec == "edge_fdr":
        cfg.thresholds.intra_fdr = True
        # only the intra-brain networks of this run are used
        cfg.thresholds.null_model, cfg.thresholds.inter_use_p_value = "none", True
    else:
        cfg.thresholds.intra_fdr = False
    cfg.output_dir = str(Path(out) / "toolkit" / spec)
    run_extract(cfg)
    res = run_graphs(cfg)
    levels = cfg.discovery.level_names
    side = {True: "mother", False: "infant"}
    tables = {}
    intra = res["intra"]
    if mother not in set(intra["subject"]):
        raise ValueError(f"no participant named {mother!r}; set --mother to one of {sorted(set(intra['subject']))}")
    for is_mother, name in side.items():
        tables[f"intra_{name}_graph"] = intra[(intra["subject"] == mother) == is_mother].drop(columns=["subject", "graph_type"])
    if spec == "main":
        tables["inter_graph"] = res["inter"].drop(columns=["subject_a", "subject_b", "graph_type"])
    base = Path(cfg.output_dir) / "graphs"
    for kind in ("nodes", "roi"):
        for net in ("intra", "inter") if spec == "main" else ("intra",):
            parts = {}
            for f in sorted((base / net).glob(f"**/{'node' if kind == 'nodes' else 'roi'}_metrics.csv")):
                rel = f.relative_to(base / net).parts
                t = pd.read_csv(f)
                who = t.pop("participant").eq(f"S{mother}").map(side)
                if kind == "nodes":  # a channel that could not be used has no value, not the value 0
                    t.loc[t["n_valid_pairs"] == 0, t.columns.difference(["node", "n_valid_pairs", "n_all_edges"])] = float("nan")
                for k, v in list(zip(levels, rel))[::-1]:
                    t.insert(0, k, v)
                if net == "inter":
                    t.insert(len(levels), "side", who)
                    key = "inter"
                else:
                    key = f"intra_{side[rel[-2] == f'subject_{mother}']}"
                parts.setdefault(key, []).append(t)
            tables.update({f"{k}_{kind}": pd.concat(v, ignore_index=True) for k, v in parts.items()})
    for t in tables.values():
        t.insert(0, "specification", spec)
    return tables


def main(argv=None):
    ap = argparse.ArgumentParser(description="Graph measures per network: intra mother, intra infant, inter")
    ap.add_argument("--config", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--roi-map")
    ap.add_argument("--families")
    ap.add_argument("--mother", default="mom", help="subject id of the mother in the file names")
    a = ap.parse_args(argv)
    out = Path(a.output)
    if out.exists() and any(out.iterdir()):
        ap.error(f"{out} is not empty; give a new folder so that earlier results are kept")
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(a.config, out, s, a.roi_map, a.families, a.mother) for s in ("main", "edge_fdr")]
    with ProcessPoolExecutor(2) as ex:
        parts = list(ex.map(run, jobs))
    tables = {k: pd.concat([p[k] for p in parts if k in p], ignore_index=True) for k in parts[0]}
    for k, t in tables.items():
        t.to_csv(out / f"{k}.csv", index=False)
    kept = pd.concat([t.assign(network=k[:-6]) for k, t in tables.items() if k.endswith("_graph")])
    by = [c for c in ToolkitConfig.from_yaml(a.config).discovery.level_names if c != "dyad"]
    kept = (100 * kept.groupby(["specification", "network", *by])["density_valid_pairs"].mean()).rename("pct_edges_kept")
    kept.reset_index().to_csv(out / "edges_kept.csv", index=False)
    print(f"Tables saved in {out}")
    return tables


if __name__ == "__main__":
    main()
