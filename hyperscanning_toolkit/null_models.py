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

v2.1: per-edge thresholds for inter-brain edges from a null distribution (thresholds.null_model).

Measures without a p-value (WTC, circular correlation) need a threshold that says how high a
value is expected without real coupling. Two null models are offered:

pseudo_dyads    Participant 1 of one session paired with participant 2 of another session in
                the same group (all levels equal except `null_pair_level`, e.g. same condition,
                different dyad). Keeps each person's own signal, task timeline and responses to
                shared events; removes the partner. One threshold table per group.
circular_shift  Participant 2's channels shifted circularly in time by a random offset, within
                the same session. Keeps each signal's spectrum and autocorrelation; removes the
                alignment in time, including alignment to shared events. Event markers are not
                shifted, so event-locked windows of participant 2 cover other stretches of data.
                One threshold table per session.

The threshold of an edge is the `null_percentile` percentile of that channel pair's values over
the null pairs. Pseudo-dyads are the stricter control when partners share a task timeline.
"""

from __future__ import annotations

import re
import zlib
from itertools import permutations
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .config import ThresholdConfig, ToolkitConfig
from .connectivity import _edge, _prepare

NULL_MODELS = ("none", "pseudo_dyads", "circular_shift")


def validate_null_config(t: ThresholdConfig, level_names: List[str]) -> None:
    if t.null_model not in NULL_MODELS:
        raise ValueError(f"thresholds.null_model must be one of {NULL_MODELS}, not {t.null_model!r}")
    if t.null_model == "none":
        return
    if not 0 < float(t.null_percentile) < 100:
        raise ValueError("thresholds.null_percentile must be between 0 and 100")
    if int(t.null_n_surrogates) < (0 if t.null_model == "pseudo_dyads" else 1):
        raise ValueError("thresholds.null_n_surrogates must be at least 1 (or 0 with 'pseudo_dyads': all pairs)")
    if t.null_model == "pseudo_dyads" and t.null_pair_level not in level_names:
        raise ValueError(f"thresholds.null_model 'pseudo_dyads' needs null_pair_level set to one of the "
                         f"discovery level names {level_names} (the level that identifies the dyad)")
    if t.null_model == "circular_shift" and not 0 <= float(t.null_min_shift) < 0.5:
        raise ValueError("thresholds.null_min_shift must be in [0, 0.5)")


def rng_for(seed: int, key) -> np.random.Generator:
    """Generator that depends only on the seed and the group/session key, not on run order."""
    return np.random.default_rng([int(seed), zlib.crc32("/".join(map(str, key)).encode("utf-8"))])


def load_families(cfg: ToolkitConfig, level: str, sessions: List[dict]) -> Optional[Dict[str, str]]:
    """discovery.family_file as {value of `level`: family}. The file may give the level's values as
    in the folder names ("dyad_41") or by number (41). Every session must be listed."""
    if not cfg.discovery.family_file:
        return None
    t = pd.read_csv(cfg.discovery.family_file, dtype=str)
    if not {level, "family"} <= set(t.columns):
        raise ValueError(f"family file {cfg.discovery.family_file}: needs the columns {level}, family")
    if t[level].duplicated().any():
        raise ValueError(f"family file {cfg.discovery.family_file}: a {level} appears more than once")
    if t["family"].isna().any():
        raise ValueError(f"family file {cfg.discovery.family_file}: empty value in the column family")

    def number(x):
        m = re.fullmatch(r"\D*0*(\d+)", str(x).strip())
        return m.group(1) if m else None
    exact = dict(zip(t[level], t["family"]))
    by_number = {number(k): v for k, v in exact.items() if number(k) is not None}
    values = sorted({s["levels"][level] for s in sessions})
    out = {v: exact.get(v, by_number.get(number(v)) if number(v) else None) for v in values}
    missing = [v for v, f in out.items() if f is None]
    if missing:
        raise ValueError(f"family file {cfg.discovery.family_file}: no family for {missing}")
    return out


def unrelated_pairs(sessions: List[dict], level: str, families: Optional[Dict[str, str]]) -> List[Tuple[int, int]]:
    """All ordered pairs of different sessions, without pairs from one family."""
    fam = [families[s["levels"][level]] if families else i for i, s in enumerate(sessions)]
    return [(i, j) for i, j in permutations(range(len(sessions)), 2) if fam[i] != fam[j]]


def _pair_values(method, prep1: dict, prep2: dict, channels1, channels2, out: Dict[Tuple[str, str], list]) -> None:
    for ch1 in channels1:
        for ch2 in channels2:
            e = _edge(method, prep1[ch1], prep2[ch2], ch1, ch2)
            if e is not None:
                out.setdefault((ch1, ch2), []).append(e["raw_r"])


def _summarise(values: Dict[Tuple[str, str], list], percentile: float) -> Tuple[Dict[Tuple[str, str], float], pd.DataFrame]:
    rows, thr = [], {}
    for (a, b), v in values.items():
        v = np.asarray(v, dtype=float)
        ok = v[np.isfinite(v)]
        t = float(np.percentile(ok, percentile)) if len(ok) else np.nan
        thr[(a, b)] = t
        rows.append({"channel_1": a, "channel_2": b, "null_threshold": t, "n_null": int(len(ok)),
                     "null_mean": float(ok.mean()) if len(ok) else np.nan})
    return thr, pd.DataFrame(rows)


def circular_shift_thresholds(method, df1: pd.DataFrame, df2: pd.DataFrame, channels1, channels2,
                              t: ThresholdConfig, key) -> Tuple[Dict[Tuple[str, str], float], pd.DataFrame]:
    """Null thresholds for one session from circularly shifted copies of participant 2."""
    n = min(len(df1), len(df2))
    lo = max(1, int(np.ceil(float(t.null_min_shift) * n)))
    hi = n - lo
    if hi < lo:
        raise ValueError(f"session {'/'.join(map(str, key))}: too short ({n} rows) for circular-shift surrogates")
    rng = rng_for(t.null_seed, key)
    prep1 = _prepare(method, df1, channels1, n)
    d2 = df2.iloc[:n].copy()
    data2 = d2[channels2].to_numpy()
    values: Dict[Tuple[str, str], list] = {}
    for shift in rng.integers(lo, hi + 1, size=int(t.null_n_surrogates)):
        d2[channels2] = np.roll(data2, int(shift), axis=0)
        prep2 = _prepare(method, d2, channels2, n)
        _pair_values(method, prep1, prep2, channels1, channels2, values)
    return _summarise(values, float(t.null_percentile))


def pseudo_dyad_thresholds(method, sessions: List[dict], t: ThresholdConfig,
                           families: Optional[Dict[str, str]] = None) -> Dict[tuple, Tuple[Dict[Tuple[str, str], float], pd.DataFrame, int]]:
    """Null thresholds per group from pseudo-dyads.

    `sessions`: dicts with "levels" (ordered level name -> value), "dfs" and "channels" (subject
    id -> table / channel list). Only sessions with exactly two participants take part;
    participant 1 is the first subject id in sorted order. Returns group key ->
    (thresholds, table, number of pseudo-dyads used)."""
    strata: Dict[tuple, list] = {}
    for s in sessions:
        if len(s["dfs"]) != 2:
            continue
        key = tuple(v for k, v in s["levels"].items() if k != t.null_pair_level)
        strata.setdefault(key, []).append(s)
    out = {}
    for key, ss in strata.items():
        pairs = unrelated_pairs(ss, t.null_pair_level, families)
        if not pairs:
            print(f"  WARNING: group {'/'.join(key) or '(all)'} has no two unrelated sessions; no pseudo-dyads, "
                  f"its inter-brain edges cannot pass the null threshold.")
            continue
        rng = rng_for(t.null_seed, key)
        if 0 < int(t.null_n_surrogates) < len(pairs):
            idx = rng.choice(len(pairs), size=int(t.null_n_surrogates), replace=False)
            pairs = [pairs[i] for i in sorted(idx)]
        values: Dict[Tuple[str, str], list] = {}
        for i, j in pairs:
            a_id = sorted(ss[i]["dfs"])[0]
            b_id = sorted(ss[j]["dfs"])[1]
            df1, df2 = ss[i]["dfs"][a_id], ss[j]["dfs"][b_id]
            ch1, ch2 = ss[i]["channels"][a_id], ss[j]["channels"][b_id]
            n = min(len(df1), len(df2))
            _pair_values(method, _prepare(method, df1, ch1, n), _prepare(method, df2, ch2, n), ch1, ch2, values)
        thr, table = _summarise(values, float(t.null_percentile))
        out[key] = (thr, table, len(pairs))
    return out
