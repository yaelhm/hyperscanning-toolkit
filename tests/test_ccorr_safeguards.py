"""
Tests for the v2.1 safeguards on circular correlation (ccorr): the short-window warning,
event-locked windows, and null thresholds from pseudo-dyads or circular-shift surrogates.
"""

import json

import numpy as np
import pandas as pd
import pytest
from scipy import signal

from hyperscanning_toolkit.config import ConnectivityConfig, ThresholdConfig, ToolkitConfig
from hyperscanning_toolkit.connectivity import compute_interbrain_connectivity
from hyperscanning_toolkit.methods import CircularCorrelation, find_event_onsets, make_method
from hyperscanning_toolkit.null_models import validate_null_config
from hyperscanning_toolkit.pipeline import run_all

FS = 7.8125
SEED = 20251208


def _slow(rng, n, band=(0.01, 0.2)):
    sos = signal.butter(2, band, btype="band", fs=FS, output="sos")
    return signal.sosfiltfilt(sos, rng.normal(size=n))


# ----------------------------------------------------------------------------- warning

def test_window_check_with_band():
    short = CircularCorrelation(FS, (0.02, 0.1), window_seconds=4)
    assert "shorter than one cycle" in short.window_check(np.zeros((10, 1)))
    assert CircularCorrelation(FS, (0.02, 0.1), window_seconds=60).window_check(np.zeros((10, 1))) is None


def test_window_check_from_data():
    rng = np.random.default_rng(SEED)
    slow = np.column_stack([_slow(rng, 4000) for _ in range(3)])           # fNIRS-like, ~0.05 Hz
    t = np.arange(4000) / FS
    fast = np.column_stack([np.sin(2 * np.pi * 1.5 * t + k) + 0.1 * rng.normal(size=4000) for k in range(3)])
    m = CircularCorrelation(FS, None, window_seconds=4)
    assert m.window_check(slow) is not None
    assert m.window_check(fast) is None
    assert CircularCorrelation().window_check(slow) is None                 # whole series: no windows


# ----------------------------------------------------------------------------- event-locked

def test_find_event_onsets():
    markers = [0, 0, 22, 22, 0, 23.0, np.nan, 22.0, "", "22"]
    assert list(find_event_onsets(markers, "22")) == [2, 7, 9]
    assert list(find_event_onsets(markers, "2[23]")) == [2, 5, 7, 9]


def test_event_locked_matches_per_window_computation():
    rng = np.random.default_rng(SEED)
    n = 2000
    a, b = _slow(rng, n), _slow(rng, n)
    marks = np.zeros(n)
    onsets = [40, 300, 610, 900, 1500, 1990]   # the last window would end past sample 2000: dropped
    marks[onsets] = 22
    df1 = pd.DataFrame({"x": a, "ev": marks})
    df2 = pd.DataFrame({"y": b, "ev": marks})
    cfg = ConnectivityConfig(method="ccorr", sampling_rate=FS, ccorr_event_column="ev",
                             ccorr_event_pattern="22", ccorr_event_window=[-2, 2])
    table, _ = compute_interbrain_connectivity(df1, df2, ["x"], ["y"], "S1", "S2", ThresholdConfig(), cfg)
    start, length = int(round(-2 * FS)), int(round(4 * FS))
    whole = CircularCorrelation()
    vals = []
    for o in onsets[:-1]:
        s = slice(o + start, o + start + length)
        r, _, _ = whole.pair(whole.prepare(a[s]), whole.prepare(b[s]))
        vals.append(abs(r))
    assert table.raw_r.item() == pytest.approx(np.mean(vals), abs=1e-12)
    assert table.n_windows.item() == 5


@pytest.mark.parametrize("conn", [
    {"ccorr_event_column": "ev"},                                                    # incomplete
    {"ccorr_event_column": "ev", "ccorr_event_pattern": "22", "ccorr_event_window": [-2, 2],
     "window_seconds": 4},                                                           # both kinds
    {"ccorr_event_column": "ev", "ccorr_event_pattern": "22", "ccorr_event_window": [2, -2]},
])
def test_event_locked_config_errors(conn):
    with pytest.raises(ValueError):
        make_method(ConnectivityConfig(method="ccorr", sampling_rate=FS, **conn))


def test_event_settings_rejected_for_other_methods():
    with pytest.raises(ValueError):
        make_method(ConnectivityConfig(method="pearson", ccorr_event_column="ev"))


# ----------------------------------------------------------------------------- null thresholds

def test_null_config_validation():
    validate_null_config(ThresholdConfig(), ["group", "pair"])
    with pytest.raises(ValueError):
        validate_null_config(ThresholdConfig(null_model="pseudo"), ["group", "pair"])
    with pytest.raises(ValueError):
        validate_null_config(ThresholdConfig(null_model="pseudo_dyads"), ["group", "pair"])
    validate_null_config(ThresholdConfig(null_model="pseudo_dyads", null_pair_level="pair"), ["group", "pair"])


def _dataset(tmp_path, n_dyads=6, n=3000):
    """Every participant sees the same task (ch2 follows a common 'task' signal); only real
    partners share a second component (ch1). ch3 is independent noise."""
    rng = np.random.default_rng(SEED)
    task = _slow(rng, n)
    for d in range(1, n_dyads + 1):
        session = tmp_path / "data" / "G" / f"pair_{d}" / "rec_1"
        session.mkdir(parents=True)
        partner = _slow(rng, n)
        for who in ("a", "b"):
            pd.DataFrame({
                "ch1": partner + 0.5 * _slow(rng, n),
                "ch2": task + 0.5 * _slow(rng, n),
                "ch3": _slow(rng, n),
            }).to_csv(session / f"participant_{who}.csv", index=False)
    return tmp_path


def _cfg(root, thresholds):
    return ToolkitConfig.from_dict({
        "discovery": {"root": str(root / "data"), "session_glob": "*/pair_*/rec_*",
                      "level_names": ["group", "pair", "recording"], "file_glob": "participant_*.csv",
                      "filename_subject_regex": r"participant_(\w+)"},
        "thresholds": thresholds,
        "connectivity": {"method": "ccorr", "sampling_rate": FS, "frequency_band": [0.02, 0.2],
                         "window_seconds": 60},
        "output_dir": str(root / "outputs"),
    })


def _kept(root, a, b):
    out = []
    for d in sorted((root / "outputs" / "graphs" / "inter" / "G").iterdir()):
        e = pd.read_csv(next((d / "rec_1").iterdir()) / "all_tested_edges.csv")
        out.append(bool(e.loc[(e.source == f"Sa_{a}") & (e.target == f"Sb_{b}"), "significant"].item()))
    return out


def test_pseudo_dyad_null_keeps_partner_coupling_not_shared_task(tmp_path):
    root = _dataset(tmp_path)
    run_all(_cfg(root, {"r_threshold": 0.0, "null_model": "pseudo_dyads", "null_pair_level": "pair",
                        "null_seed": SEED}))
    table = pd.read_csv(root / "outputs" / "null_thresholds" / "G" / "rec_1" / "null_thresholds.csv")
    assert len(table) == 9 and (table.n_null == 30).all()          # 6 x 5 pseudo-dyads
    assert sum(_kept(root, "ch1", "ch1")) >= 5                      # partner-specific
    assert sum(_kept(root, "ch2", "ch2")) <= 2                      # shared task only
    pair_dir = next((root / "outputs" / "graphs" / "inter" / "G" / "pair_1" / "rec_1").iterdir())
    edges = pd.read_csv(pair_dir / "all_tested_edges.csv")
    assert "null_threshold" in edges.columns
    meta = json.loads((pair_dir / "run_metadata.json").read_text())
    assert meta["threshold_parameters"]["null_model"] == "pseudo_dyads"


def test_circular_shift_null(tmp_path):
    root = _dataset(tmp_path, n_dyads=2)
    run_all(_cfg(root, {"r_threshold": 0.0, "null_model": "circular_shift", "null_n_surrogates": 50,
                        "null_seed": SEED}))
    pair_dir = next((root / "outputs" / "graphs" / "inter" / "G" / "pair_1" / "rec_1").iterdir())
    table = pd.read_csv(pair_dir / "null_thresholds.csv")
    assert (table.n_null == 50).all()
    assert all(_kept(root, "ch1", "ch1"))
    assert not any(_kept(root, "ch3", "ch3"))


def test_null_thresholds_are_reproducible(tmp_path):
    root = _dataset(tmp_path, n_dyads=4)
    th = {"r_threshold": 0.0, "null_model": "pseudo_dyads", "null_pair_level": "pair", "null_seed": 7,
          "null_n_surrogates": 5}
    run_all(_cfg(root, th))
    first = pd.read_csv(root / "outputs" / "null_thresholds" / "G" / "rec_1" / "null_thresholds.csv")
    run_all(_cfg(root, th))
    second = pd.read_csv(root / "outputs" / "null_thresholds" / "G" / "rec_1" / "null_thresholds.csv")
    pd.testing.assert_frame_equal(first, second)


def test_short_window_warning_reaches_summary_and_metadata(tmp_path):
    root = _dataset(tmp_path, n_dyads=1)
    cfg = _cfg(root, {"r_threshold": 0.0})
    cfg.connectivity.window_seconds = 4
    result = run_all(cfg)
    assert any("shorter than one cycle" in w for w in result["summary"].warnings)
    pair_dir = next((root / "outputs" / "graphs" / "inter" / "G" / "pair_1" / "rec_1").iterdir())
    meta = json.loads((pair_dir / "run_metadata.json").read_text())
    assert any("shorter than one cycle" in w for w in meta["warnings"])


def test_default_output_columns_unchanged(tmp_path):
    root = _dataset(tmp_path, n_dyads=1)
    cfg = _cfg(root, {"r_threshold": 0.0})
    cfg.connectivity = ConnectivityConfig()
    run_all(cfg)
    pair_dir = next((root / "outputs" / "graphs" / "inter" / "G" / "pair_1" / "rec_1").iterdir())
    assert list(pd.read_csv(pair_dir / "all_tested_edges.csv").columns) == \
        ["source", "target", "weight", "raw_r", "p_value", "significant"]
    assert not (pair_dir / "null_thresholds.csv").exists()
