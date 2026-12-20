"""STEP 8 - sensitivity analysis: does the +0.010 s stride-time bias shrink with sub-sample peak interpolation?

The main pipeline (step1) takes the stride time as the autocorrelation peak lag in whole samples, so every
value is a multiple of the sampling period (0.01 s at 100 Hz). This script repeats the stride-time
extraction with exactly the same segments, filters and peak rule, and only refines the chosen peak by a
three-point parabola through the autocorrelation values around it. It then compares both versions with the
walkway stride time. The main results are NOT changed; this is a sensitivity analysis only.

Needs the raw data (the same folder as step1) and step1's output. Run:   python step8_subsample_stride_time.py
Output: T34_subsample_stride_time_sensitivity.csv  and a printed summary.
"""
from __future__ import annotations
import re
import warnings
import numpy as np, pandas as pd
from scipy import stats
from scipy.signal import butter, find_peaks, sosfiltfilt
import common as C

warnings.filterwarnings("ignore")
args = C.parse_args("Sub-sample stride-time sensitivity")
ROOT = C.find_data_root(args.data_root)

SITES = ("L_LatShank", "R_LatShank")           # same as step1 (shank)
MIN_SEG_S, TRIM_S, STRIDE_LAG_RANGE_S = 5.0, 0.5, (0.7, 2.0)   # same as step1


def gyro_columns(header, loc):
    pat = re.compile(rf"^{re.escape(loc)}_?Gyr_?[XYZ]$", re.IGNORECASE)
    return sorted([c for c in header if pat.match(c)], key=lambda c: c[-1].upper())


def parabolic_offset(y0, y1, y2):
    """Offset (in samples, -0.5..0.5) of the vertex of the parabola through three equally spaced values."""
    den = y0 - 2 * y1 + y2
    return 0.0 if den >= 0 or not np.isfinite(den) else float(np.clip(0.5 * (y0 - y2) / den, -0.5, 0.5))


def stride_times(path, loc):
    """Return (integer-lag stride time, interpolated stride time, sampling rate) for one shank, or None."""
    header = list(pd.read_csv(path, nrows=0).columns)
    gcols = gyro_columns(header, loc)
    if len(gcols) < 3 or "Time" not in header or "GeneralEvent" not in header:
        return None
    df = pd.read_csv(path, usecols=["Time", "GeneralEvent"] + gcols, low_memory=False)
    t = C.parse_time_seconds(df["Time"]); dt = np.nanmedian(np.diff(t))
    if not np.isfinite(dt) or dt <= 0:
        return None
    fs = 1.0 / dt
    g = np.array(df[gcols].apply(pd.to_numeric, errors="coerce"), dtype=float)
    walk = np.array(df["GeneralEvent"].astype(str).str.strip().str.lower().eq("walk")) & np.isfinite(g).all(axis=1)
    segs = C.contiguous_segments(walk, int(MIN_SEG_S * fs)); trim = int(TRIM_S * fs)
    segs = [(a + trim, b - trim) for a, b in segs if (b - a + 1) > 2 * trim + int(2 * fs)]
    if not segs:
        return None
    sos_bp = butter(3, [0.5, min(5.0, 0.4 * fs)], btype="band", fs=fs, output="sos")
    axis = int(np.argmax(np.var(np.vstack([g[a:b + 1] for a, b in segs]), axis=0)))
    lo, hi = int(STRIDE_LAG_RANGE_S[0] * fs), int(STRIDE_LAG_RANGE_S[1] * fs)
    rows = []
    for a, b in segs:
        s = sosfiltfilt(sos_bp, g[a:b + 1, axis]); s = s - s.mean(); n = len(s)
        if n < hi + int(fs):
            continue
        ac = np.correlate(s, s, mode="full")[n - 1:]
        ac = ac / ac[0] if ac[0] > 0 else ac
        ac = np.clip(ac / (1.0 - np.arange(n) / n), -1, 1)
        seg = ac[lo:hi + 1]; pk, _ = find_peaks(seg)
        if len(pk) == 0:
            continue
        k = int(next(i for i in pk if seg[i] >= 0.85 * seg[pk].max()))
        off = parabolic_offset(seg[k - 1], seg[k], seg[k + 1]) if 0 < k < len(seg) - 1 else 0.0
        rows.append((n, (lo + k) / fs, (lo + k + off) / fs))
    if not rows:
        return None
    w = np.array([r[0] for r in rows], float)
    return (float(np.average([r[1] for r in rows], weights=w)),
            float(np.average([r[2] for r in rows], weights=w)), fs)


ds = pd.read_csv(C.DATASET_CSV, encoding="utf-8-sig")
index = {}
for p in ROOT.rglob("*.csv"):
    if C.WORK_DIR in p.parents:
        continue
    m = re.match(r"^([^_]+)_SelfPace$", p.stem, re.IGNORECASE)
    if m:
        index.setdefault(C.clean_id(m.group(1)), p)

rows = []
for i, pid in enumerate(ds.participant_id, 1):
    if i % 20 == 0:
        print(f"  {i}/{len(ds)}")
    if pid not in index:
        continue
    res = [stride_times(index[pid], loc) for loc in SITES]
    res = [r for r in res if r is not None]
    if not res:
        continue
    rows.append({"participant_id": pid,
                 "stride_int": np.mean([r[0] for r in res]), "stride_interp": np.mean([r[1] for r in res]),
                 "fs": np.mean([r[2] for r in res])})
R = pd.DataFrame(rows).merge(ds[["participant_id", "stride_time_s_sp", "shank_mean_stride_time_s_sp"]], on="participant_id")

# the integer-lag version must reproduce step1's value; if not, stop and look
mism = (R.stride_int - R.shank_mean_stride_time_s_sp).abs().max()
print(f"\nSampling rate (median): {R.fs.median():.1f} Hz;  max |integer-lag here - step1 value| = {mism:.2e} s")
if mism > 1e-6:
    print("WARNING: the integer-lag values do not reproduce step1; check the folder and settings before using the rest.")

out = []
for lab, col in (("Integer lag (main analysis)", "stride_int"), ("Parabolic sub-sample peak", "stride_interp")):
    d = R[[col, "stride_time_s_sp"]].dropna(); diff = d[col] - d.stride_time_s_sp
    n, bias, sd = len(d), diff.mean(), diff.std(ddof=1); t = stats.t.ppf(.975, n - 1)
    se = sd * np.sqrt(1 / n + 1.96 ** 2 / (2 * (n - 1)))
    out.append({"method": lab, "n": n, "bias_s": bias, "bias_ci_low": bias - t * sd / np.sqrt(n),
                "bias_ci_high": bias + t * sd / np.sqrt(n), "loa_low": bias - 1.96 * sd, "loa_high": bias + 1.96 * sd,
                "loa_low_ci_low": bias - 1.96 * sd - t * se, "loa_low_ci_high": bias - 1.96 * sd + t * se,
                "loa_high_ci_low": bias + 1.96 * sd - t * se, "loa_high_ci_high": bias + 1.96 * sd + t * se,
                "mae_s": diff.abs().mean(), "median_sampling_period_s": 1 / R.fs.median()})
T = pd.DataFrame(out); T.to_csv(C.TABLE_DIR / "T34_subsample_stride_time_sensitivity.csv", index=False, encoding="utf-8-sig")
print(T.round(4).to_string(index=False))
print("\nIf the bias falls well below one sampling period, part of the +0.010 s was quantisation; "
      "if it stays near 0.010 s it is not a sampling artefact. Report either result in one sentence.")
