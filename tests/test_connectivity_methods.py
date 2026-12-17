"""
Tests for the selectable connectivity measures (v2): pearson (with and without the
effective-df correction), wavelet transform coherence (wtc) and circular correlation (ccorr).
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import signal, stats

from hyperscanning_toolkit.config import ConnectivityConfig, ThresholdConfig, ToolkitConfig
from hyperscanning_toolkit.connectivity import compute_interbrain_connectivity, compute_intrabrain_connectivity
from hyperscanning_toolkit.methods import CircularCorrelation, Pearson, WaveletCoherence, make_method
from hyperscanning_toolkit.pipeline import run_all

FS = 7.8125  # fNIRS-like sampling rate
RNG_SEED = 20251208


def _slow_noise(rng, n, fs=FS, band=(0.01, 0.2)):
    sos = signal.butter(2, band, btype="band", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, rng.normal(size=n))


def _ar1(rng, n, phi=0.95):
    x = np.empty(n)
    x[0] = rng.normal()
    e = rng.normal(size=n)
    for i in range(1, n):
        x[i] = phi * x[i - 1] + e[i]
    return x


# ----------------------------------------------------------------------------- pearson

def test_pearson_default_matches_scipy_and_v1_columns():
    rng = np.random.default_rng(RNG_SEED)
    df1 = pd.DataFrame({"a": rng.normal(size=200), "b": rng.normal(size=200)})
    df2 = pd.DataFrame({"c": rng.normal(size=180), "d": rng.normal(size=180)})
    table, _ = compute_interbrain_connectivity(df1, df2, ["a", "b"], ["c", "d"], "S1", "S2", ThresholdConfig())
    assert list(table.columns) == ["source", "target", "weight", "raw_r", "p_value", "significant"]
    for _, row in table.iterrows():
        x = df1[row.source.split("_")[1]].values[:180]
        y = df2[row.target.split("_")[1]].values[:180]
        r, p = stats.pearsonr(x, y)
        assert row.raw_r == pytest.approx(r, abs=1e-12)
        assert row.p_value == pytest.approx(p, rel=1e-9)


def test_effective_df_matches_direct_formula_and_controls_false_positives():
    rng = np.random.default_rng(RNG_SEED)
    n = 600
    meth = Pearson("effective_df")
    # direct, loop-based formula
    x, y = _ar1(rng, n), _ar1(rng, n)
    r, p, extra = meth.pair(meth.prepare(x), meth.prepare(y))

    def acf(z, j):
        z = z - z.mean()
        return np.sum(z[:-j] * z[j:]) / np.sum(z * z)

    s = sum((n - j) / n * acf(x, j) * acf(y, j) for j in range(1, n // 5 + 1))
    n_eff = np.clip(n / (1 + 2 * s), 3, n)
    assert extra["n_eff"] == pytest.approx(n_eff, rel=1e-9)
    t = r * np.sqrt((n_eff - 2) / (1 - r * r))
    assert p == pytest.approx(2 * stats.t.sf(abs(t), n_eff - 2), rel=1e-9)

    # independent autocorrelated pairs: naive test over-rejects, corrected test stays near 5%
    naive = Pearson("none")
    hits_naive = hits_eff = 0
    for _ in range(200):
        a, b = _ar1(rng, n), _ar1(rng, n)
        hits_naive += naive.pair(naive.prepare(a), naive.prepare(b))[1] < 0.05
        hits_eff += meth.pair(meth.prepare(a), meth.prepare(b))[1] < 0.05
    assert hits_naive / 200 > 0.3
    assert hits_eff / 200 < 0.12


# ----------------------------------------------------------------------------- ccorr

def test_ccorr_matches_hypyp_per_window():
    hypyp = pytest.importorskip("hypyp.analyses")
    rng = np.random.default_rng(RNG_SEED)
    L = int(round(4 * FS))
    n = 20 * L
    x = _slow_noise(rng, n)
    y = 0.6 * x + 0.4 * _slow_noise(rng, n)
    meth = CircularCorrelation(sampling_rate=FS, window_seconds=4)
    value, p, extra = meth.pair(meth.prepare(x), meth.prepare(y))
    assert np.isnan(p) and extra["n_windows"] == 20

    seg = lambda z: (z.reshape(20, L) - z.reshape(20, L).mean(1, keepdims=True))  # noqa: E731
    cs = np.stack([signal.hilbert(seg(x), axis=1)[:, None, None, :],
                   signal.hilbert(seg(y), axis=1)[:, None, None, :]])  # (2, epochs, ch, freq, t)
    con = np.asarray(hypyp.compute_sync(cs, "ccorr", epochs_average=True)).reshape(-1, 2, 2)[0]
    assert value == pytest.approx(con[0, 1], abs=1e-9)


def test_ccorr_basic_properties():
    rng = np.random.default_rng(RNG_SEED)
    x = _slow_noise(rng, 2000)
    meth = CircularCorrelation()
    px = meth.prepare(x)
    assert meth.pair(px, px)[0] == pytest.approx(1.0)
    v = meth.pair(px, meth.prepare(_slow_noise(rng, 2000)))[0]
    assert 0 <= v <= 1
    flat = meth.prepare(np.ones(2000))
    assert np.isnan(meth.pair(px, flat)[0])
    # a constant phase offset is removed by the circular centring: x and -x (offset pi) give 1
    signed = CircularCorrelation(absolute=False)
    assert signed.pair(signed.prepare(x), signed.prepare(-x))[0] == pytest.approx(1.0)
    assert -1 <= signed.pair(signed.prepare(x), signed.prepare(_slow_noise(rng, 2000)))[0] <= 1


def test_ccorr_short_windows_make_unrelated_slow_signals_look_coupled():
    """Documents a property of the measure, not a bug: in a window shorter than one cycle the
    phase of any slow signal simply advances, so two independent signals correlate strongly.
    Over long stretches the same signals give values near zero (signed)."""
    rng = np.random.default_rng(RNG_SEED)
    n = int(round(4 * FS)) * 40
    short = CircularCorrelation(sampling_rate=FS, window_seconds=4, absolute=False)
    whole = CircularCorrelation(absolute=False)
    v_short, v_whole = [], []
    for _ in range(30):
        x, y = _slow_noise(rng, n), _slow_noise(rng, n)
        v_short.append(short.pair(short.prepare(x), short.prepare(y))[0])
        v_whole.append(whole.pair(whole.prepare(x), whole.prepare(y))[0])
    assert np.mean(v_short) > 0.4
    assert np.mean(v_short) > np.mean(v_whole) + 0.3


# ----------------------------------------------------------------------------- wtc

def test_wtc_detects_shared_band_limited_signal():
    rng = np.random.default_rng(RNG_SEED)
    n = 3000
    t = np.arange(n) / FS
    shared = np.sin(2 * np.pi * 0.05 * t + rng.uniform(0, 2 * np.pi))
    x = shared + 0.5 * rng.normal(size=n)
    y = np.roll(shared, 5) + 0.5 * rng.normal(size=n)  # small lag: coherence ignores phase lag
    z = _slow_noise(rng, n)

    meth = WaveletCoherence(FS, (0.03, 0.08))
    px, py, pz = meth.prepare(x), meth.prepare(y), meth.prepare(z)
    same = meth.pair(px, px)[0]
    coupled = meth.pair(px, py)[0]
    independent = meth.pair(px, pz)[0]
    assert same == pytest.approx(1.0, abs=1e-6)
    assert 0 <= independent < coupled <= 1
    assert coupled > 0.8
    # periods covered by the band and the cone of influence are respected
    assert meth.pair(px, py)[2]["n_points"] > 0


def test_wtc_needs_sampling_rate_and_band():
    with pytest.raises(ValueError):
        make_method(ConnectivityConfig(method="wtc"))
    with pytest.raises(ValueError):
        make_method(ConnectivityConfig(method="wtc", sampling_rate=FS, frequency_band=[0.2, 0.1]))
    with pytest.raises(ValueError):
        make_method(ConnectivityConfig(method="ccorr", autocorrelation_correction="effective_df"))
    with pytest.raises(ValueError):
        make_method(ConnectivityConfig(method="coherence"))


def test_threshold_rules_per_method():
    rng = np.random.default_rng(RNG_SEED)
    df = pd.DataFrame({f"c{i}": _slow_noise(rng, 1500) for i in range(4)})
    cfg = ConnectivityConfig(method="wtc", sampling_rate=FS, frequency_band=[0.02, 0.1])
    table, kept = compute_intrabrain_connectivity(df, list(df.columns), "S1", ThresholdConfig(r_threshold=0.4), cfg)
    assert len(table) == 6 and table["p_value"].isna().all()
    assert (kept["raw_r"] > 0.4).all() and set(kept.index) == set(table.index[table.raw_r > 0.4])


# ----------------------------------------------------------------------------- end to end

def _dataset(tmp_path: Path) -> Path:
    rng = np.random.default_rng(RNG_SEED)
    n = 1200
    session = tmp_path / "data" / "G" / "pair_1" / "rec_1"
    session.mkdir(parents=True)
    shared = _slow_noise(rng, n)
    for who in ("a", "b"):
        pd.DataFrame({
            "ch1": shared + 0.3 * _slow_noise(rng, n),
            "ch2": _slow_noise(rng, n),
            "ch3": -shared + 0.3 * _slow_noise(rng, n),
        }).to_csv(session / f"participant_{who}.csv", index=False)
    return tmp_path


@pytest.mark.parametrize("conn, label", [
    ({}, "pearson_correlation"),
    ({"autocorrelation_correction": "effective_df"}, "pearson_correlation_effective_df"),
    ({"method": "wtc", "sampling_rate": FS, "frequency_band": [0.02, 0.1]}, "wavelet_transform_coherence"),
    ({"method": "ccorr", "sampling_rate": FS, "window_seconds": 4}, "circular_correlation"),
])
def test_pipeline_runs_with_each_method(tmp_path, conn, label):
    root = _dataset(tmp_path)
    cfg = ToolkitConfig.from_dict({
        "discovery": {"root": str(root / "data"), "session_glob": "*/pair_*/rec_*",
                      "level_names": ["group", "pair", "recording"], "file_glob": "participant_*.csv",
                      "filename_subject_regex": r"participant_(\w+)"},
        "thresholds": {"p_threshold": 0.05, "r_threshold": 0.3},
        "connectivity": conn,
        "output_dir": str(root / "outputs"),
    })
    result = run_all(cfg)
    assert len(result["inter"]) == 1 and len(result["intra"]) == 2
    pair_dir = next((root / "outputs" / "graphs" / "inter" / "G" / "pair_1" / "rec_1").iterdir())
    meta = json.loads((pair_dir / "run_metadata.json").read_text())
    assert meta["connectivity_method"] == label
    assert meta["connectivity_parameters"]["method"] == conn.get("method", "pearson")
    edges = pd.read_csv(pair_dir / "all_tested_edges.csv")
    assert len(edges) == 9
    # the shared component couples ch1 of one participant with ch1 of the other
    v11 = edges.loc[(edges.source == "Sa_ch1") & (edges.target == "Sb_ch1"), "raw_r"].item()
    v22 = edges.loc[(edges.source == "Sa_ch2") & (edges.target == "Sb_ch2"), "raw_r"].item()
    assert v11 > v22
