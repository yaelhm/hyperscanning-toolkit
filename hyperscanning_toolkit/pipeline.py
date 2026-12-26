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

from itertools import combinations
from pathlib import Path
from typing import Dict, Optional

import networkx as nx
import pandas as pd

from .channels import select_channels
from .config import ToolkitConfig
from .connectivity import (
    FISHER_Z_METHODS,
    compute_interbrain_connectivity,
    compute_intrabrain_connectivity,
    density_target,
    validate_edge_config,
)
from .diagnostics import count_failed_pairs, scan_channel_quality
from .discovery import CLEANED_SUFFIX, cleaned_filename, discover_sessions, parse_cleaned_filename
from .epoching import extract_epochs
from .graphs import (
    all_edges_strength,
    build_combined_graph,
    build_graph,
    compute_combined_graph_metrics,
    compute_interbrain_graph_metrics,
    compute_intrabrain_graph_metrics,
    compute_node_metrics,
    detect_communities,
    visualize_bipartite_graph,
    visualize_intrabrain_graph,
)
from .io_utils import load_table
from .methods import make_method
from .measures import extended_measures, load_roi_map, roi_average
from .null_models import circular_shift_thresholds, load_families, pseudo_dyad_thresholds, rng_for, validate_null_config
from .pseudo_dyads import run_pseudo_dyads, validate_pseudo_config
from .metadata import build_graph_run_metadata, get_environment_info, get_run_context, write_run_metadata
from .run_summary import RunSummary


def run_inspect(cfg: ToolkitConfig, summary: Optional[RunSummary] = None) -> pd.DataFrame:
    """Scan the data root and report, per participant file, how many channels/rows it has."""
    sessions = discover_sessions(cfg.discovery)
    if summary is not None:
        summary.set_discovery(sessions)
    if not sessions:
        print(f"No session folders found under {cfg.discovery.root!r} matching {cfg.discovery.session_glob!r}")

    rows = []
    for session in sessions:
        for pf in session.files:
            df = load_table(pf.path)
            if df is None:
                continue
            channels = select_channels(df, cfg.channels)
            print(f"{session.label}/subject_{pf.subject_id}: {df.shape[0]} rows x {df.shape[1]} cols, "
                  f"{len(channels)} channel(s)")
            rows.append({
                **session.levels,
                "subject": pf.subject_id,
                "file": pf.path.name,
                "n_rows": df.shape[0],
                "n_columns": df.shape[1],
                "n_channels": len(channels),
                "channels": "|".join(channels),
            })

    result = pd.DataFrame(rows)
    out_dir = Path(cfg.output_dir) / "channel_inspection"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "valid_channels_all_sessions.csv"
    result.to_csv(out_file, index=False)
    print(f"\nSaved: {out_file}")
    return result


def run_extract(cfg: ToolkitConfig, summary: Optional[RunSummary] = None) -> pd.DataFrame:
    """Apply the configured epoching strategy to every participant file and save cleaned CSVs."""
    sessions = discover_sessions(cfg.discovery)
    if summary is not None:
        summary.set_discovery(sessions)
    out_dir = Path(cfg.output_dir) / "cleaned_epochs"
    out_dir.mkdir(parents=True, exist_ok=True)

    summaries = []
    for session in sessions:
        for pf in session.files:
            df = load_table(pf.path)
            if df is None:
                continue

            filtered_df, epoch_names = extract_epochs(df, cfg.epoching)
            if filtered_df is None or len(filtered_df) == 0:
                print(f"  WARNING: no valid rows for {session.label}/subject_{pf.subject_id}, skipping.")
                continue

            out_name = cleaned_filename(session.levels, pf.subject_id)
            filtered_df.to_csv(out_dir / out_name, index=False)
            print(f"  Saved: {out_name} ({len(filtered_df)} rows)")

            summaries.append({
                **session.levels,
                "subject": pf.subject_id,
                "n_total_rows": len(df),
                "n_kept_rows": len(filtered_df),
                "n_epochs": len(epoch_names),
                "epoch_names": "|".join(epoch_names),
            })

    result = pd.DataFrame(summaries)
    summary_file = out_dir / "epoch_summary.csv"
    result.to_csv(summary_file, index=False)
    print(f"\nSaved: {summary_file}")
    return result


def _group_cleaned_files(cfg: ToolkitConfig) -> Dict[tuple, dict]:
    cleaned_dir = Path(cfg.output_dir) / "cleaned_epochs"
    groups: Dict[tuple, dict] = {}
    for f in sorted(cleaned_dir.glob(f"*{CLEANED_SUFFIX}")):
        parsed = parse_cleaned_filename(f.name, cfg.discovery.level_names)
        if parsed is None:
            print(f"  WARNING: unrecognized cleaned file name, skipping: {f.name}")
            continue
        levels, subject_id = parsed
        key = tuple(levels.values())
        group = groups.setdefault(key, {"levels": levels, "files": {}})
        group["files"][subject_id] = f
    return groups


def _check_density(cfg: ToolkitConfig, edge_table: pd.DataFrame, where: str, run_context: Optional[dict],
                   summary: Optional[RunSummary]) -> None:
    """Warn when a graph has fewer positive edges than thresholds.density asks for."""
    if cfg.thresholds.edge_rule != "density" or len(edge_table) == 0:
        return
    kept, target = int(edge_table["significant"].sum()), density_target(edge_table, cfg.thresholds.density)
    if kept < target:
        msg = f"{where}: only {kept} positive edges, fewer than the {target} that density {cfg.thresholds.density:g} asks for"
        print(f"  WARNING: {msg}")
        if run_context is not None:
            run_context.setdefault("warnings", []).append(msg)
        if summary is not None:
            summary.warnings.append(msg)


def _write_roi_metrics(cfg: ToolkitConfig, node_metrics: pd.DataFrame, edge_table: pd.DataFrame, out_dir: Path) -> None:
    if cfg.graphs.roi_file:
        roi_average(node_metrics, edge_table, load_roi_map(cfg.graphs.roi_file)).to_csv(out_dir / "roi_metrics.csv", index=False)


def _build_intrabrain_graph(cfg: ToolkitConfig, levels: Dict[str, str], subject_id: str, df: pd.DataFrame, channels,
                             summary: Optional[RunSummary] = None, run_context: Optional[dict] = None,
                             environment_info: Optional[dict] = None,
                             edge_store: Optional[dict] = None) -> Optional[dict]:
    label = f"S{subject_id}"
    edge_table, significant_edges = compute_intrabrain_connectivity(df, channels, label, cfg.thresholds, cfg.connectivity)
    if edge_store is not None:
        edge_store[("intra", subject_id)] = edge_table
    _check_density(cfg, edge_table, f"intra-brain graph {'/'.join(levels.values())}/subject_{subject_id}", run_context, summary)

    if summary is not None:
        n_expected = len(channels) * (len(channels) - 1) // 2
        summary.n_failed_correlations += count_failed_pairs(edge_table, n_expected)

    nodes = sorted(f"{label}_{ch}" for ch in channels)
    G = build_graph(significant_edges, {label: nodes})

    metrics = compute_intrabrain_graph_metrics(G, edge_table)
    node_metrics = compute_node_metrics(G, {n: label for n in nodes})
    if cfg.graphs.all_edges_strength:
        node_metrics = node_metrics.merge(all_edges_strength(edge_table, nodes), on="node", how="left")
    if cfg.graphs.extended_measures:
        extra, extra_nodes = extended_measures(
            G, edge_table, rng_for(cfg.graphs.seed, (*levels.values(), subject_id)), n_random=int(cfg.graphs.small_world_n_random))
        metrics.update(extra)
        node_metrics = node_metrics.merge(extra_nodes, on="node", how="left")

    out_dir = Path(cfg.output_dir) / "graphs" / "intra" / Path(*levels.values()) / f"subject_{subject_id}"
    out_dir.mkdir(parents=True, exist_ok=True)

    adj_matrix = pd.DataFrame(0.0, index=nodes, columns=nodes)
    for _, row in significant_edges.iterrows():
        adj_matrix.loc[row["source"], row["target"]] = row["weight"]
        adj_matrix.loc[row["target"], row["source"]] = row["weight"]
    adj_matrix.to_csv(out_dir / "adjacency_matrix.csv")
    edge_table.to_csv(out_dir / "all_tested_edges.csv", index=False)
    significant_edges[["source", "target", "weight", "raw_r", "p_value"]].to_csv(out_dir / "edge_table.csv", index=False)
    pd.DataFrame([metrics]).to_csv(out_dir / "graph_metrics.csv", index=False)
    node_metrics.to_csv(out_dir / "node_metrics.csv", index=False)
    _write_roi_metrics(cfg, node_metrics, edge_table, out_dir)

    viz_path = out_dir / "graph.png"
    visualize_intrabrain_graph(G, viz_path, title=f"Intra-brain connectivity — {'/'.join(levels.values())}/subject_{subject_id}")

    if run_context is not None and environment_info is not None:
        graph_metadata = build_graph_run_metadata(
            cfg, run_context, environment_info,
            graph_type="intra",
            session_identifier="/".join(levels.values()),
            channels_by_participant={f"subject_{subject_id}": channels},
            output_directory=out_dir,
        )
        write_run_metadata(graph_metadata, out_dir)

    return {**levels, "subject": subject_id, "graph_type": "intra", **metrics}


def _build_interbrain_graph(cfg: ToolkitConfig, levels: Dict[str, str], s1: str, s2: str, df1: pd.DataFrame, df2: pd.DataFrame, channels1, channels2,
                             summary: Optional[RunSummary] = None, run_context: Optional[dict] = None,
                             environment_info: Optional[dict] = None,
                             null_thresholds: Optional[dict] = None,
                             edge_store: Optional[dict] = None) -> Optional[dict]:
    label1, label2 = f"S{s1}", f"S{s2}"
    null_table = None
    if cfg.thresholds.null_model == "circular_shift":
        null_thresholds, null_table = circular_shift_thresholds(
            make_method(cfg.connectivity), df1, df2, channels1, channels2, cfg.thresholds,
            tuple(levels.values()) + (s1, s2))
    edge_table, significant_edges = compute_interbrain_connectivity(df1, df2, channels1, channels2, label1, label2, cfg.thresholds, cfg.connectivity,
                                                                    null_thresholds=null_thresholds)
    if edge_store is not None:
        edge_store[("inter", s1, s2)] = edge_table
    _check_density(cfg, edge_table, f"inter-brain graph {'/'.join(levels.values())}: subject_{s1} vs subject_{s2}",
                   run_context, summary)

    if summary is not None:
        n_expected = len(channels1) * len(channels2)
        summary.n_failed_correlations += count_failed_pairs(edge_table, n_expected)

    group_a_nodes = sorted(f"{label1}_{ch}" for ch in channels1)
    group_b_nodes = sorted(f"{label2}_{ch}" for ch in channels2)
    G = build_graph(significant_edges, {label1: group_a_nodes, label2: group_b_nodes})

    metrics = compute_interbrain_graph_metrics(G, edge_table, group_a_nodes, group_b_nodes)
    node_participant = {n: label1 for n in group_a_nodes}
    node_participant.update({n: label2 for n in group_b_nodes})
    node_metrics = compute_node_metrics(G, node_participant)
    if cfg.graphs.all_edges_strength:
        node_metrics = node_metrics.merge(all_edges_strength(edge_table, group_a_nodes + group_b_nodes), on="node", how="left")
    if cfg.graphs.extended_measures:
        extra, extra_nodes = extended_measures(
            G, edge_table, rng_for(cfg.graphs.seed, (*levels.values(), s1, s2)), group_a_nodes, n_random=int(cfg.graphs.small_world_n_random))
        metrics.update(extra)
        node_metrics = node_metrics.merge(extra_nodes, on="node", how="left")

    out_dir = Path(cfg.output_dir) / "graphs" / "inter" / Path(*levels.values()) / f"subject_{s1}_vs_subject_{s2}"
    out_dir.mkdir(parents=True, exist_ok=True)

    node_order = group_a_nodes + group_b_nodes
    adj_matrix = nx.to_pandas_adjacency(G, nodelist=node_order, weight="weight")
    adj_matrix.to_csv(out_dir / "adjacency_matrix.csv")
    edge_table.to_csv(out_dir / "all_tested_edges.csv", index=False)
    significant_edges[["source", "target", "weight", "raw_r", "p_value"]].to_csv(out_dir / "edge_table.csv", index=False)
    pd.DataFrame([metrics]).to_csv(out_dir / "graph_metrics.csv", index=False)
    node_metrics.to_csv(out_dir / "node_metrics.csv", index=False)
    _write_roi_metrics(cfg, node_metrics, edge_table, out_dir)
    if null_table is not None:
        null_table.to_csv(out_dir / "null_thresholds.csv", index=False)

    viz_path = out_dir / "graph.png"
    visualize_bipartite_graph(
        G, group_a_nodes, group_b_nodes, viz_path,
        title=f"Inter-brain connectivity — {'/'.join(levels.values())}: subject_{s1} vs subject_{s2}",
    )

    if run_context is not None and environment_info is not None:
        graph_metadata = build_graph_run_metadata(
            cfg, run_context, environment_info,
            graph_type="inter",
            session_identifier="/".join(levels.values()),
            channels_by_participant={f"subject_{s1}": channels1, f"subject_{s2}": channels2},
            output_directory=out_dir,
        )
        write_run_metadata(graph_metadata, out_dir)

    return {**levels, "subject_a": s1, "subject_b": s2, "graph_type": "inter", **metrics}


def _build_combined_graph(cfg: ToolkitConfig, levels: Dict[str, str], s1: str, s2: str, edge_store: dict,
                          run_context: Optional[dict] = None, environment_info: Optional[dict] = None,
                          channels_by_participant: Optional[dict] = None) -> Optional[dict]:
    """Combined two-brain graph of one pair of participants, from edges already computed for
    their intra- and inter-brain graphs (no coupling value is computed twice)."""
    label1, label2 = f"S{s1}", f"S{s2}"
    tables = [edge_store.get(("intra", s1)), edge_store.get(("intra", s2)), edge_store.get(("inter", s1, s2))]
    G = build_combined_graph(*tables, label1, label2)
    gc = cfg.graphs
    comms = detect_communities(G, gc.community_method, gc.resolution, gc.seed, gc.louvain_runs)
    metrics = compute_combined_graph_metrics(G, comms, tables)

    out_dir = Path(cfg.output_dir) / "graphs" / "combined" / Path(*levels.values()) / f"subject_{s1}_vs_subject_{s2}"
    out_dir.mkdir(parents=True, exist_ok=True)
    nodes = sorted(G.nodes())
    nx.to_pandas_adjacency(G, nodelist=nodes, weight="weight").to_csv(out_dir / "adjacency_matrix.csv")
    pd.DataFrame([{"source": u, "target": v, "weight": w,
                   "type": "inter" if G.nodes[u]["participant"] != G.nodes[v]["participant"] else "within"}
                  for u, v, w in G.edges(data="weight")],
                 columns=["source", "target", "weight", "type"]).to_csv(out_dir / "edge_table.csv", index=False)
    pd.DataFrame([{"node": n, "participant": G.nodes[n]["participant"], "module": i}
                  for i, c in enumerate(comms) for n in sorted(c)]).to_csv(out_dir / "modules.csv", index=False)
    pd.DataFrame([metrics]).to_csv(out_dir / "graph_metrics.csv", index=False)
    compute_node_metrics(G, nx.get_node_attributes(G, "participant")).to_csv(out_dir / "node_metrics.csv", index=False)

    if run_context is not None and environment_info is not None:
        write_run_metadata(build_graph_run_metadata(
            cfg, run_context, environment_info, graph_type="combined",
            session_identifier="/".join(levels.values()),
            channels_by_participant=channels_by_participant or {}, output_directory=out_dir), out_dir)

    return {**levels, "subject_a": s1, "subject_b": s2, "graph_type": "combined",
            "community_method": gc.community_method, "resolution": gc.resolution, **metrics}


def run_graphs(cfg: ToolkitConfig, summary: Optional[RunSummary] = None) -> Dict[str, pd.DataFrame]:
    """Build inter-brain (pairwise) and intra-brain graphs from the cleaned epoch files."""
    method = make_method(cfg.connectivity)  # validate the connectivity settings before any work
    validate_null_config(cfg.thresholds, cfg.discovery.level_names)
    validate_edge_config(cfg.thresholds, method.name)
    validate_pseudo_config(cfg)
    if cfg.graphs.all_edges_strength and method.name not in FISHER_Z_METHODS:
        raise ValueError(f"graphs.all_edges_strength is for correlations, not for method {method.name!r}")
    roi_map = load_roi_map(cfg.graphs.roi_file) if cfg.graphs.roi_file else None
    groups = _group_cleaned_files(cfg)
    if not groups:
        print(f"No cleaned files found under {Path(cfg.output_dir) / 'cleaned_epochs'}. Run 'extract' first.")
        return {"inter": pd.DataFrame(), "intra": pd.DataFrame()}

    # Computed once per run (not per-graph) and stamped into every graph's run_metadata.json.
    run_context = get_run_context()
    run_context["warnings"] = []
    environment_info = get_environment_info()

    inter_summaries = []
    intra_summaries = []
    combined_summaries = []

    loaded = []
    for key, group in groups.items():
        levels = group["levels"]
        label = "/".join(levels.values())

        dfs, channels_map = {}, {}
        for subject_id, path in group["files"].items():
            df = load_table(path)
            if df is None:
                continue
            channels = select_channels(df, cfg.channels)
            if not channels:
                print(f"  WARNING: no channels found for {label}/subject_{subject_id}, skipping.")
                continue

            if summary is not None:
                quality = scan_channel_quality(df, channels)
                summary.record_channel_quality(levels, subject_id, quality)
                if quality["constant_channels"]:
                    print(f"  NOTE: constant (zero-variance) channel(s) in {label}/subject_{subject_id}: "
                          f"{quality['constant_channels']}")
                if quality["all_channels_nan"]:
                    print(f"  NOTE: {label}/subject_{subject_id} has no usable data (all channels are all-NaN).")

            dfs[subject_id] = df
            channels_map[subject_id] = channels

        if not dfs:
            if summary is not None:
                summary.record_skipped_session(levels, "no participant file yielded usable channels")
            continue
        if summary is not None:
            summary.n_processed_sessions += 1
        loaded.append({"levels": levels, "dfs": dfs, "channels": channels_map})

    if roi_map is not None:
        no_roi = sorted({c for s in loaded for chs in s["channels"].values() for c in chs} - set(roi_map))
        if no_roi:
            msg = f"channels without an ROI, left out of roi_metrics.csv: {no_roi}"
            print(f"  WARNING: {msg}")
            run_context["warnings"].append(msg)
            if summary is not None:
                summary.warnings.append(msg)

    # Safeguard: circular correlation in windows shorter than one cycle of the signal (checked
    # once, on the first participant table).
    if loaded and hasattr(method, "window_check"):
        first = loaded[0]
        sid = sorted(first["dfs"])[0]
        msg = method.window_check(first["dfs"][sid][first["channels"][sid]].to_numpy())
        if msg:
            print(f"  WARNING: {msg}")
            run_context["warnings"].append(msg)
            if summary is not None:
                summary.warnings.append(msg)
        if getattr(method, "event_locked", False):
            n_on = len(method.onsets(first["dfs"][sid], len(first["dfs"][sid])))
            print(f"  Event-locked ccorr: {n_on} onset(s) of {method.event_pattern!r} in "
                  f"{'/'.join(first['levels'].values())}/subject_{sid}")
            if n_on == 0:
                msg = (f"no onsets of {method.event_pattern!r} found in column {method.event_column!r} of "
                       f"{'/'.join(first['levels'].values())}/subject_{sid}; ccorr values will be NaN")
                print(f"  WARNING: {msg}")
                run_context["warnings"].append(msg)
                if summary is not None:
                    summary.warnings.append(msg)

    pseudo = {}
    if cfg.thresholds.null_model == "pseudo_dyads":
        pseudo = pseudo_dyad_thresholds(method, loaded, cfg.thresholds,
                                        load_families(cfg, cfg.thresholds.null_pair_level, loaded))
        for gkey, (_, table, n_pairs) in pseudo.items():
            d = Path(cfg.output_dir) / "null_thresholds" / Path(*gkey) if gkey else Path(cfg.output_dir) / "null_thresholds"
            d.mkdir(parents=True, exist_ok=True)
            table.to_csv(d / "null_thresholds.csv", index=False)
            print(f"  Null thresholds for {'/'.join(gkey) or '(all)'}: {n_pairs} pseudo-dyads")

    for s in loaded:
        levels, dfs, channels_map = s["levels"], s["dfs"], s["channels"]
        null_thr = None
        if cfg.thresholds.null_model == "pseudo_dyads":
            gkey = tuple(v for k, v in levels.items() if k != cfg.thresholds.null_pair_level)
            null_thr = pseudo.get(gkey, ({}, None, 0))[0]
        edge_store = {} if cfg.graphs.combined else None

        for subject_id, df in dfs.items():
            channels = channels_map[subject_id]
            if len(channels) < 2:
                continue
            graph_summary = _build_intrabrain_graph(cfg, levels, subject_id, df, channels, summary=summary,
                                                      run_context=run_context, environment_info=environment_info,
                                                      edge_store=edge_store)
            if graph_summary:
                intra_summaries.append(graph_summary)

        subject_ids = sorted(dfs.keys())
        for s1, s2 in combinations(subject_ids, 2):
            graph_summary = _build_interbrain_graph(cfg, levels, s1, s2, dfs[s1], dfs[s2], channels_map[s1], channels_map[s2],
                                                      summary=summary, run_context=run_context, environment_info=environment_info,
                                                      null_thresholds=null_thr, edge_store=edge_store)
            if graph_summary:
                inter_summaries.append(graph_summary)
            if edge_store is not None:
                combined = _build_combined_graph(cfg, levels, s1, s2, edge_store, run_context, environment_info,
                                                 {f"subject_{s1}": channels_map[s1], f"subject_{s2}": channels_map[s2]})
                if combined:
                    combined_summaries.append(combined)

    summary_dir = Path(cfg.output_dir) / "graphs"
    summary_dir.mkdir(parents=True, exist_ok=True)

    inter_df = pd.DataFrame(inter_summaries)
    intra_df = pd.DataFrame(intra_summaries)
    inter_df.to_csv(summary_dir / "inter_graph_summary.csv", index=False)
    intra_df.to_csv(summary_dir / "intra_graph_summary.csv", index=False)

    result = {"inter": inter_df, "intra": intra_df}
    if cfg.graphs.combined:
        combined_df = pd.DataFrame(combined_summaries)
        combined_df.to_csv(summary_dir / "combined_graph_summary.csv", index=False)
        result["combined"] = combined_df
        print(f"Built {len(combined_summaries)} combined two-brain graph(s). "
              f"Saved: {summary_dir / 'combined_graph_summary.csv'}")

    if cfg.graphs.pseudo_dyads:
        null_by_group = {k: v[0] for k, v in pseudo.items()} if cfg.thresholds.null_model == "pseudo_dyads" else None
        result["pseudo_dyads"] = run_pseudo_dyads(cfg, method, loaded, null_by_group)

    if summary is not None:
        summary.n_intra_graphs = len(intra_summaries)
        summary.n_inter_graphs = len(inter_summaries)

    print(f"\nBuilt {len(inter_summaries)} inter-brain graph(s), {len(intra_summaries)} intra-brain graph(s).")
    print(f"Saved: {summary_dir / 'inter_graph_summary.csv'}")
    print(f"Saved: {summary_dir / 'intra_graph_summary.csv'}")

    return result


def run_all(cfg: ToolkitConfig) -> Dict[str, pd.DataFrame]:
    summary = RunSummary()
    run_inspect(cfg, summary=summary)
    run_extract(cfg, summary=summary)
    result = run_graphs(cfg, summary=summary)
    summary.finish()
    print(summary.render())
    result["summary"] = summary
    return result
