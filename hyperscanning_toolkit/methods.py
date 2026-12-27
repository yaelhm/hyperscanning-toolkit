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

Connectivity measures for one channel pair (v2: selectable measure).

Every measure works in two steps so that per-channel work is done once, not once per pair:
    prepared = method.prepare(ts)          # one channel's time series
    value, p, extra = method.pair(pa, pb)  # two prepared channels of equal length

Measures
--------
pearson   Pearson's r and its two-sided p-value (toolkit v1.0 behaviour).
          With autocorrelation_correction = "effective_df", the p-value uses an effective sample
          size (Bartlett 1935; Pyper & Peterman 1998):
              1/n_eff = 1/n + (2/n) * sum_{j=1}^{n/5} ((n-j)/n) * rho_xx(j) * rho_yy(j),
          n_eff bounded to [3, n], t = r * sqrt((n_eff-2)/(1-r^2)) with n_eff-2 df.
wtc       Wavelet transform coherence (Torrence & Compo 1998; Grinsted et al. 2004): Morlet
          wavelet (w0 = 6), smoothing in time (Gaussian) and scale (boxcar, 0.6 octaves),
          averaged over the frequency band and over all time points inside the cone of influence.
          Range 0..1. No p-value.
ccorr     Circular correlation of instantaneous phase, as in HyPyP (Ayrolles et al. 2021):
          phase = angle of the analytic signal (Hilbert transform);
          r = sum(sin(a - mean_a) sin(b - mean_b)) / sqrt(sum sin^2(a - mean_a) * sum sin^2(b - mean_b)),
          with circular means. With window_seconds set, computed per non-overlapping window and
          averaged over windows (HyPyP epochs_average). By default the absolute value is taken
          per window before averaging, as HyPyP does (range 0..1); with ccorr_absolute = False
          the signed value is averaged (range -1..1). No p-value.
          Note: because of the absolute value, unrelated signals give clearly positive values,
          especially in short windows; compare against pseudo-dyads or surrogates.
          v2.1: windows can instead be locked to events (ccorr_event_column/_pattern/_window):
          one window per marker onset, e.g. [-2, 2] s around picture onset; the k-th window of
          one participant is paired with the k-th window of the other. window_check() reports
          when windows are shorter than one cycle of the signal (see check_ccorr_windows).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import re

import numpy as np
from scipy import signal, stats

MAX_LAG_FRACTION = 0.2  # effective-df sum runs to lag n/5


# --------------------------------------------------------------------------- Pearson


def _autocorr(x: np.ndarray, max_lag: int) -> np.ndarray:
    """Biased sample autocorrelation at lags 1..max_lag."""
    n = len(x)
    x = x - x.mean()
    nfft = 1 << (2 * n - 1).bit_length()
    f = np.fft.rfft(x, nfft)
    ac = np.fft.irfft(f * np.conj(f), nfft)[: max_lag + 1]
    with np.errstate(invalid="ignore", divide="ignore"):
        ac = ac / ac[0]
    return ac[1:]


def _p_from_r(r: float, n: float) -> float:
    df = n - 2
    if not np.isfinite(r) or df <= 0:
        return np.nan
    if abs(r) >= 1:
        return 0.0
    t = r * np.sqrt(df / (1 - r * r))
    return float(2 * stats.t.sf(abs(t), df))


@dataclass
class Pearson:
    correction: str = "none"  # "none" | "effective_df"

    name = "pearson"

    def prepare(self, ts: np.ndarray, onsets=None):
        ts = np.asarray(ts, dtype=float)
        if self.correction == "effective_df":
            n = len(ts)
            m = int(n * MAX_LAG_FRACTION)
            ok = np.all(np.isfinite(ts)) and np.std(ts) > 0 and m >= 1
            return ts, (_autocorr(ts, m) if ok else None)
        return ts, None

    def pair(self, pa, pb) -> Optional[Tuple[float, float, dict]]:
        a, ra = pa
        b, rb = pb
        if len(a) < 3:
            return None
        if self.correction == "none":
            # identical to toolkit v1.0 (_correlate)
            try:
                r, p = stats.pearsonr(a, b)
            except Exception as e:  # noqa: BLE001
                print(f"    WARNING: Could not compute correlation: {e}")
                return None
            return float(r), float(p), {}
        n = len(a)
        if ra is None or rb is None:
            return np.nan, np.nan, {"n_eff": np.nan}
        r = float(np.corrcoef(a, b)[0, 1])
        m = len(ra)
        w = (n - np.arange(1, m + 1)) / n
        s = float(np.sum(w * ra * rb))
        # An inflation factor of 0 or less has no finite n_eff: use the upper bound, as for any
        # factor below 1.
        n_eff = float(np.clip(n / (1 + 2 * s), 3, n)) if 1 + 2 * s > 0 else float(n)
        return r, _p_from_r(r, n_eff), {"n_eff": n_eff}


# --------------------------------------------------------------------------- WTC

W0 = 6.0
FOURIER_FACTOR = 4 * np.pi / (W0 + np.sqrt(2 + W0 ** 2))  # period = FOURIER_FACTOR * scale
DJ = 1 / 12  # scale resolution (12 voices per octave)
SCALE_SMOOTH_OCTAVES = 0.6  # Grinsted et al. (2004) boxcar width in scale


def _scale_kernel(dj: float) -> np.ndarray:
    steps = SCALE_SMOOTH_OCTAVES / (dj * 2)
    k = np.concatenate([[steps % 1], np.ones(2 * int(round(steps)) - 1), [steps % 1]])
    return k / k.sum()


@dataclass
class WaveletCoherence:
    sampling_rate: float
    band: Tuple[float, float]

    name = "wtc"

    def __post_init__(self):
        lo, hi = float(self.band[0]), float(self.band[1])
        if not 0 < lo < hi:
            raise ValueError("connectivity.frequency_band must be [low, high] with 0 < low < high")
        if hi >= self.sampling_rate / 2:
            raise ValueError("connectivity.frequency_band high edge must be below the Nyquist frequency")
        self.dt = 1.0 / self.sampling_rate
        self.kernel = _scale_kernel(DJ)
        margin = len(self.kernel)  # extra scales on both sides so scale smoothing is not cut
        s_lo = 1.0 / (hi * FOURIER_FACTOR)  # smallest scale in band
        s_hi = 1.0 / (lo * FOURIER_FACTOR)
        n_band = int(np.ceil(np.log2(s_hi / s_lo) / DJ))
        j = np.arange(-margin, n_band + margin + 1)
        scales = s_lo * 2.0 ** (j * DJ)
        self.scales = scales[scales >= 2 * self.dt]
        periods = FOURIER_FACTOR * self.scales
        self.in_band = (periods >= 1 / hi - 1e-12) & (periods <= 1 / lo + 1e-12)

    # -- transforms
    def _cwt(self, x: np.ndarray) -> np.ndarray:
        n = len(x)
        npad = 1 << int(np.ceil(np.log2(n)) + 1)
        k = 2 * np.pi * np.fft.fftfreq(npad, self.dt)
        X = np.fft.fft(x - x.mean(), npad)
        s = self.scales[:, None]
        psi = np.pi ** -0.25 * np.sqrt(2 * np.pi * s / self.dt) * np.exp(-0.5 * (s * k - W0) ** 2) * (k > 0)
        return np.fft.ifft(X[None, :] * psi, axis=1)[:, :n]

    def _smooth(self, w: np.ndarray) -> np.ndarray:
        n = w.shape[1]
        npad = 1 << int(np.ceil(np.log2(n)) + 1)
        k = 2 * np.pi * np.fft.fftfreq(npad, self.dt)
        g = np.exp(-0.5 * (self.scales[:, None] * k) ** 2)
        t = np.fft.ifft(np.fft.fft(w, npad, axis=1) * g, axis=1)[:, :n]
        if not np.iscomplexobj(w):
            t = t.real
        # scale smoothing, edges padded with the nearest scale
        h = len(self.kernel) // 2
        padded = np.concatenate([np.repeat(t[:1], h, 0), t, np.repeat(t[-1:], h, 0)], axis=0)
        out = np.empty_like(t)
        for i in range(t.shape[0]):
            out[i] = np.tensordot(self.kernel, padded[i:i + len(self.kernel)], axes=(0, 0))
        return out

    def _coi_mask(self, n: int) -> np.ndarray:
        idx = np.arange(n)
        coi = FOURIER_FACTOR / np.sqrt(2) * self.dt * np.minimum(idx + 1, n - idx)  # period units
        periods = FOURIER_FACTOR * self.scales
        return periods[:, None] <= coi[None, :]

    def prepare(self, ts: np.ndarray, onsets=None):
        x = np.asarray(ts, dtype=float)
        if len(x) < 3 or not np.all(np.isfinite(x)) or np.std(x) == 0:
            return x, None, None
        w = self._cwt(x)
        power = self._smooth(np.abs(w) ** 2 / self.scales[:, None])
        return x, w, power

    def pair(self, pa, pb):
        a, wa, sa = pa
        b, wb, sb = pb
        if len(a) < 3:
            return None
        if wa is None or wb is None:
            return np.nan, np.nan, {}
        cross = self._smooth(wa * np.conj(wb) / self.scales[:, None])
        with np.errstate(invalid="ignore", divide="ignore"):
            coh = np.abs(cross) ** 2 / (sa * sb)
        mask = self._coi_mask(len(a)) & self.in_band[:, None]
        if not mask.any():
            return np.nan, np.nan, {"n_points": 0}
        return float(np.nanmean(coh[mask])), np.nan, {"n_points": int(mask.sum())}


# --------------------------------------------------------------------------- CCorr


def _marker_text(v) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return ""
    if isinstance(v, (float, np.floating)) and float(v).is_integer():
        return str(int(v))
    return str(v).strip()


def find_event_onsets(markers, pattern: str) -> np.ndarray:
    """Row indices where a marker matching `pattern` (regex, full match) starts.

    A marker held over several consecutive rows counts once, at its first row. Numeric codes are
    compared as integers ("22", not "22.0")."""
    rx = re.compile(pattern)
    hit = np.array([bool(rx.fullmatch(_marker_text(v))) for v in markers], dtype=bool)
    return np.flatnonzero(hit & ~np.r_[False, hit[:-1]])


def spectral_median_frequency(x: np.ndarray, sampling_rate: float) -> float:
    """Frequency (Hz) below which half of the signal's power lies, DC excluded (Welch)."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 16 or np.std(x) == 0:
        return np.nan
    f, p = signal.welch(x - x.mean(), fs=sampling_rate, nperseg=min(len(x), 4096))
    f, p = f[1:], p[1:]
    c = np.cumsum(p)
    if c[-1] <= 0:
        return np.nan
    return float(f[np.searchsorted(c, c[-1] / 2)])


@dataclass
class CircularCorrelation:
    sampling_rate: Optional[float] = None
    band: Optional[Tuple[float, float]] = None
    window_seconds: Optional[float] = None
    absolute: bool = True  # HyPyP convention: |r| per window, then averaged (range 0..1)
    event_column: Optional[str] = None
    event_pattern: Optional[str] = None
    event_window: Optional[Tuple[float, float]] = None  # seconds relative to onset, e.g. (-2, 2)

    name = "ccorr"

    def __post_init__(self):
        if (self.band is not None or self.window_seconds is not None or self.event_column is not None) \
                and not self.sampling_rate:
            raise ValueError("connectivity.sampling_rate is required for ccorr with a frequency_band, "
                             "window_seconds or event-locked windows")
        self.sos = None
        if self.band is not None:
            lo, hi = float(self.band[0]), float(self.band[1])
            if not 0 < lo < hi < self.sampling_rate / 2:
                raise ValueError("connectivity.frequency_band must be [low, high] with 0 < low < high < Nyquist")
            self.sos = signal.butter(4, [lo, hi], btype="band", fs=self.sampling_rate, output="sos")
        given = [self.event_column is not None, self.event_pattern is not None, self.event_window is not None]
        if any(given) and not all(given):
            raise ValueError("event-locked ccorr needs ccorr_event_column, ccorr_event_pattern and ccorr_event_window")
        self.event_locked = all(given)
        if self.event_locked:
            if self.window_seconds is not None:
                raise ValueError("use either connectivity.window_seconds or event-locked windows, not both")
            re.compile(self.event_pattern)
            a, b = (float(v) for v in self.event_window)
            if not a < b:
                raise ValueError("connectivity.ccorr_event_window must be [start, end] seconds with start < end")
            self.ev_start = int(round(a * self.sampling_rate))
            self.ev_len = int(round((b - a) * self.sampling_rate))
            if self.ev_len < 3:
                raise ValueError("connectivity.ccorr_event_window is shorter than 3 samples")

    # -- windows
    @property
    def window_length_seconds(self) -> Optional[float]:
        if self.event_locked:
            return self.ev_len / self.sampling_rate
        return self.window_seconds

    def onsets(self, df, n: int) -> Optional[np.ndarray]:
        """Event onsets (row indices < n) in a participant's table, or None if not event-locked."""
        if not self.event_locked:
            return None
        if self.event_column not in df.columns:
            raise ValueError(f"ccorr_event_column {self.event_column!r} not found in the table "
                             f"(columns: {list(df.columns)[:10]}...)")
        on = find_event_onsets(df[self.event_column].values[:n], self.event_pattern)
        return on

    def _windows(self, x: np.ndarray, onsets=None) -> np.ndarray:
        if self.event_locked:
            starts = [] if onsets is None else [o + self.ev_start for o in onsets]
            segs = [x[s:s + self.ev_len] for s in starts if s >= 0 and s + self.ev_len <= len(x)]
            return np.array(segs) if segs else np.empty((0, self.ev_len))
        if self.window_seconds is None:
            return x[None, :]
        L = int(round(self.window_seconds * self.sampling_rate))
        nw = len(x) // L
        if L < 3 or nw == 0:
            return np.empty((0, max(L, 0)))
        return x[: nw * L].reshape(nw, L)

    def window_check(self, data) -> Optional[str]:
        """Warning text when windows are shorter than one cycle of the signal, else None.

        `data`: 2-D array (samples x channels) of one participant. With a frequency band the
        slowest period is 1 / low edge; otherwise the period at the median frequency of the
        channels' power spectra (after any band-pass) is used."""
        L = self.window_length_seconds
        if L is None:
            return None
        if self.band is not None:
            period, basis = 1.0 / float(self.band[0]), f"the band's low edge ({self.band[0]} Hz)"
        else:
            arr = np.asarray(data, dtype=float)
            if arr.ndim == 1:
                arr = arr[:, None]
            fm = [spectral_median_frequency(arr[:, j], self.sampling_rate) for j in range(arr.shape[1])]
            fm = np.nanmedian(fm) if np.any(np.isfinite(fm)) else np.nan
            if not np.isfinite(fm) or fm <= 0:
                return None
            period, basis = 1.0 / fm, f"the median frequency of the signal's power ({fm:.3f} Hz)"
        if L >= period:
            return None
        return (f"ccorr windows of {L:g} s are shorter than one cycle at {basis}, a period of "
                f"{period:.1f} s. Within such windows the phase of any slow signal simply advances, "
                f"so unrelated channels give high circular correlation. Use longer windows or a band "
                f"whose low edge is above {1 / L:.3f} Hz, and set edge thresholds from pseudo-dyads "
                f"or surrogates (thresholds.null_model).")

    def prepare(self, ts: np.ndarray, onsets=None):
        x = np.asarray(ts, dtype=float)
        if len(x) < 3 or not np.all(np.isfinite(x)) or np.std(x) == 0:
            return x, None
        if self.sos is not None:
            x = signal.sosfiltfilt(self.sos, x)
        seg = self._windows(x, onsets)
        if seg.shape[0] == 0:
            return x, None
        seg = seg - seg.mean(axis=1, keepdims=True)
        phase = np.angle(signal.hilbert(seg, axis=1))
        centred = phase - np.angle(np.mean(np.exp(1j * phase), axis=1, keepdims=True))
        return x, np.sin(centred)

    def pair(self, pa, pb):
        a, sa = pa
        b, sb = pb
        if len(a) < 3:
            return None
        if sa is None or sb is None:
            return np.nan, np.nan, {}
        k = min(len(sa), len(sb))
        sa, sb = sa[:k], sb[:k]
        with np.errstate(invalid="ignore", divide="ignore"):
            r = np.sum(sa * sb, axis=1) / np.sqrt(np.sum(sa ** 2, axis=1) * np.sum(sb ** 2, axis=1))
        if self.absolute:
            r = np.abs(r)
        return float(np.nanmean(r)), np.nan, {"n_windows": int(k)}


# --------------------------------------------------------------------------- factory

METHOD_LABELS = {
    ("pearson", "none"): "pearson_correlation",
    ("pearson", "effective_df"): "pearson_correlation_effective_df",
    ("wtc", None): "wavelet_transform_coherence",
    ("ccorr", None): "circular_correlation",
}


def method_label(cfg) -> str:
    if cfg is None or cfg.method == "pearson":
        corr = "none" if cfg is None else cfg.autocorrelation_correction
        return METHOD_LABELS[("pearson", corr)]
    return METHOD_LABELS[(cfg.method, None)]


def make_method(cfg):
    """ConnectivityConfig (or None) -> measure object. Validates the configuration."""
    if cfg is None or cfg.method == "pearson":
        corr = "none" if cfg is None else cfg.autocorrelation_correction
        if corr not in ("none", "effective_df"):
            raise ValueError("connectivity.autocorrelation_correction must be 'none' or 'effective_df'")
        if cfg is not None and (cfg.window_seconds is not None or cfg.ccorr_event_column is not None):
            raise ValueError("connectivity.window_seconds and ccorr_event_* apply to method 'ccorr' only")
        return Pearson(corr)
    if cfg.autocorrelation_correction != "none":
        raise ValueError("connectivity.autocorrelation_correction applies to method 'pearson' only")
    band = tuple(cfg.frequency_band) if cfg.frequency_band is not None else None
    if band is not None and len(band) != 2:
        raise ValueError("connectivity.frequency_band must be [low, high]")
    if cfg.method == "wtc":
        if not cfg.sampling_rate or band is None:
            raise ValueError("connectivity.method 'wtc' requires sampling_rate and frequency_band")
        if cfg.window_seconds is not None or cfg.ccorr_event_column is not None:
            raise ValueError("connectivity.window_seconds and ccorr_event_* apply to method 'ccorr' only")
        return WaveletCoherence(float(cfg.sampling_rate), band)
    if cfg.method == "ccorr":
        ev_win = tuple(cfg.ccorr_event_window) if cfg.ccorr_event_window is not None else None
        if ev_win is not None and len(ev_win) != 2:
            raise ValueError("connectivity.ccorr_event_window must be [start, end] seconds")
        return CircularCorrelation(cfg.sampling_rate, band, cfg.window_seconds, bool(cfg.ccorr_absolute),
                                   cfg.ccorr_event_column, cfg.ccorr_event_pattern, ev_win)
    raise ValueError(f"Unknown connectivity.method: {cfg.method!r} (use 'pearson', 'wtc' or 'ccorr')")
