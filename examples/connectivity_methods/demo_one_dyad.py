"""Run the toolkit with each connectivity measure on one dyad of the Chen et al. (2025) data.

Copies the two participants' segment files for the chosen dyad and segments into a small
input tree, runs the full pipeline once per measure, and prints the inter-brain summary.
If the original toolkit's outputs are available (--reference), it also checks that the
default Pearson run reproduces them exactly.

    python examples/connectivity_methods/demo_one_dyad.py \
        --data-root <data>/derived/chen2025/real_trunc --dyad 1003 \
        --segments notouch_neg touch_neg --out <somewhere outside the repo> \
        [--reference <data>/derived/chen2025/toolkit/real_trunc]
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from hyperscanning_toolkit.config import ToolkitConfig  # noqa: E402
from hyperscanning_toolkit.pipeline import run_all  # noqa: E402

FS = 7.8125
CHANNELS = ["S1_D1", "S1_D2", "S2_D1", "S2_D3", "S3_D2", "S3_D3", "S3_D4", "S4_D2", "S4_D4", "S4_D5",
            "S5_D3", "S5_D4", "S5_D6", "S6_D4", "S6_D5", "S6_D6", "S7_D5", "S7_D7", "S8_D6", "S8_D7"]
METHODS = {
    "pearson": {},
    "pearson_effdf": {"autocorrelation_correction": "effective_df"},
    "wtc": {"method": "wtc", "sampling_rate": FS, "frequency_band": [0.02, 0.1]},
    "ccorr_4s": {"method": "ccorr", "sampling_rate": FS, "window_seconds": 4},
}
THRESHOLDS = {"pearson": 0.0, "pearson_effdf": 0.0, "wtc": 0.5, "ccorr_4s": 0.7}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True, type=Path)
    ap.add_argument("--dyad", default="1003")
    ap.add_argument("--segments", nargs="+", default=["notouch_neg", "touch_neg"])
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--reference", type=Path, default=None)
    a = ap.parse_args()

    inp = a.out / "input"
    for seg in a.segments:
        src = a.data_root / seg / f"dyad_{a.dyad}"
        dst = inp / seg / f"dyad_{a.dyad}"
        dst.mkdir(parents=True, exist_ok=True)
        for f in ("subject_A.csv", "subject_B.csv"):
            shutil.copy2(src / f, dst / f)

    rows = []
    for name, conn in METHODS.items():
        cfg = ToolkitConfig.from_dict({
            "discovery": {"root": str(inp), "session_glob": "*/dyad_*", "level_names": ["segment", "dyad"],
                          "file_glob": "subject_?.csv", "filename_subject_regex": "subject_([AB])"},
            "channels": {"mode": "explicit", "columns": CHANNELS},
            "epoching": {"mode": "none"},
            "thresholds": {"p_threshold": 0.05, "r_threshold": THRESHOLDS[name]},
            "connectivity": conn,
            "output_dir": str(a.out / name),
        })
        res = run_all(cfg)["inter"]
        for seg in a.segments:
            d = a.out / name / "graphs" / "inter" / seg / f"dyad_{a.dyad}" / "subject_A_vs_subject_B"
            e = pd.read_csv(d / "all_tested_edges.csv")
            g = res[res.segment == seg].iloc[0]
            rows.append({"method": name, "segment": seg, "valid_pairs": int(e.raw_r.notna().sum()),
                         "mean_value": e.raw_r.mean(), "kept_edges": int(e.significant.sum()),
                         "bipartite_density": g.bipartite_density})
            if name == "pearson" and a.reference is not None:
                tail = Path("graphs") / "inter" / seg / f"dyad_{a.dyad}" / "subject_A_vs_subject_B" / "all_tested_edges.csv"
                # one run for all segments, or (run_toolkit.py) one run per segment
                ref_file = next(p for p in (a.reference / tail, a.reference / seg / tail) if p.exists())
                ref = pd.read_csv(ref_file)
                m = e.merge(ref, on=["source", "target"], suffixes=("", "_ref"))
                assert len(m) == len(ref) == len(e), "edge sets differ"
                same = (np.allclose(m.raw_r, m.raw_r_ref, equal_nan=True, atol=0)
                        and np.allclose(m.p_value, m.p_value_ref, equal_nan=True, rtol=1e-12, atol=0)
                        and (m.significant == m.significant_ref).all())
                print(f"Pearson vs original toolkit v1.0, {seg}: {'IDENTICAL' if same else 'DIFFERENT'} "
                      f"({len(m)} edges)")
    out = pd.DataFrame(rows)
    out.to_csv(a.out / "summary.csv", index=False)
    pd.set_option("display.width", 200)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
