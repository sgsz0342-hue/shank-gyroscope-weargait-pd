"""STEP 4C - supervisor item 3: between-session reliability of the shank features (WearGait-PD Longitudinal release).

Input : the Longitudinal CSV folder (flat folder with <ID>s1_SelfPace.csv / <ID>s2_SelfPace.csv) and, optionally, the
        longitudinal clinical CSV ("PD - Demographic+Clinical - datasetV2 (Longitudinal) - TEMP.csv").
Method: IDENTICAL feature extraction to step1/step3 (>=5 s walking segments, 0.5 s trimmed, 12 Hz low-pass amplitude,
        band-pass 0.5-5 Hz autocorrelation stride time and regularity, both shanks averaged).  Plain *_SelfPace.csv only
        (the _mat, _matTURN and _doorpat variants are ignored).
Output: ICC(2,1) and ICC(3,1) with bootstrap 95% CIs, mean change (session 2 - 1), paired Wilcoxon p, SEM and minimal
        detectable change, Spearman rho, for all pairs and for a sub-set ON medication in both sessions (needs the clinical CSV).
        Files: outputs/tables/T17_between_session_features.csv, T18_between_session_reliability.csv,
        outputs/figures/F9_between_session.png, between_session_summary.txt
Run:   python step4c_between_session_reliability.py --long-root "D:\\Datasets\\ECG\\Parkinson Data\\WearGait - Longitudinal"
       [--clinical "<path to the longitudinal clinical csv>"] [--n-boot 2000] [--recompute]
Caveat to state in the paper: sessions were 231-794 days apart (median ~16 months), so true change (progression,
medication, ON/OFF) is part of the difference; this is long-interval stability, not short-interval repeatability.
"""
from __future__ import annotations
import re, warnings
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
from scipy import stats
from scipy.signal import butter, find_peaks, sosfiltfilt
import common as C
warnings.filterwarnings("ignore")
SEED, FIG_DPI = 20261115, 400
MIN_SEG_S, TRIM_S, LAG = 5.0, 0.5, (0.7, 2.0)
LOCS = ("L_LatShank", "R_LatShank")
SUMMARY: list[str] = []
def say(s=""): print(s); SUMMARY.append(s)

def _extra(p):
    p.add_argument("--long-root", type=Path, required=True, help="folder with the longitudinal *_SelfPace.csv files")
    p.add_argument("--clinical", type=Path, default=None, help="longitudinal clinical CSV (optional; enables the ON/ON subset)")
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--recompute", action="store_true")
args = C.parse_args("Between-session reliability (supervisor item 3)", _extra)
rng = np.random.default_rng(SEED)
ROOT = args.long_root
if not ROOT.is_dir(): raise SystemExit(f"--long-root is not a folder: {ROOT}")

# ------------------------------------------------------------------ feature extraction (mirrors step1 / step3)
def side(path, loc):
    header = list(pd.read_csv(path, nrows=0).columns)
    pat = re.compile(rf"^{re.escape(loc)}_?Gyr_?[XYZ]$", re.IGNORECASE)
    gcols = sorted([c for c in header if pat.match(c)], key=lambda c: c[-1].upper())
    if len(gcols) < 3 or "Time" not in header or "GeneralEvent" not in header:
        raise ValueError(f"missing columns for {loc}: found {gcols}, Time/GeneralEvent present="
                         f"{'Time' in header and 'GeneralEvent' in header}")
    df = pd.read_csv(path, usecols=["Time", "GeneralEvent"] + gcols, low_memory=False)
    t = C.parse_time_seconds(df["Time"]); dt = np.nanmedian(np.diff(t))
    if not np.isfinite(dt) or dt <= 0: return None
    fs = 1.0 / dt
    g = np.array(df[gcols].apply(pd.to_numeric, errors="coerce"), dtype=float)
    walk = np.array(df["GeneralEvent"].astype(str).str.strip().str.lower().eq("walk")) & np.isfinite(g).all(axis=1)
    segs = C.contiguous_segments(walk, int(MIN_SEG_S * fs)); trim = int(TRIM_S * fs)
    segs = [(a + trim, b - trim) for a, b in segs if (b - a + 1) > 2 * trim + int(2 * fs)]
    if not segs: return None
    sos_lp = butter(4, min(12.0, 0.4 * fs), btype="low", fs=fs, output="sos")
    sos_bp = butter(3, [0.5, min(5.0, 0.4 * fs)], btype="band", fs=fs, output="sos")
    mags = np.concatenate([np.linalg.norm(sosfiltfilt(sos_lp, g[a:b + 1], axis=0), axis=1) for a, b in segs])
    axis = int(np.argmax(np.var(np.vstack([g[a:b + 1] for a, b in segs]), axis=0)))
    lo, hi = int(LAG[0] * fs), int(LAG[1] * fs); rh = []
    for a, b in segs:
        s = sosfiltfilt(sos_bp, g[a:b + 1, axis]); s = s - s.mean(); n = len(s)
        if n < hi + int(fs): continue
        ac = np.correlate(s, s, mode="full")[n - 1:]; ac = ac / ac[0] if ac[0] > 0 else ac
        seg = np.clip(ac / (1.0 - np.arange(n) / n), -1, 1)[lo:hi + 1]; pk, _ = find_peaks(seg)
        if len(pk) == 0: continue
        k = int(next(i for i in pk if seg[i] >= 0.85 * seg[pk].max()))
        rh.append((n, (lo + k) / fs, float(seg[k])))
    out = {"rms": float(np.sqrt(np.mean(mags ** 2))), "p99": float(np.percentile(mags, 99)),
           "walk_s": len(mags) / fs, "stride_time": np.nan, "regularity": np.nan}
    if rh:
        w = np.array([r[0] for r in rh], float)
        out["stride_time"] = float(np.average([r[1] for r in rh], weights=w))
        out["regularity"] = float(np.average([r[2] for r in rh], weights=w))
    return out

def session_features(path):
    r = [side(path, loc) for loc in LOCS]; r = [x for x in r if x]
    if not r: return None
    m = lambda k: float(np.nanmean([x[k] for x in r]))
    st = m("stride_time")
    return {"rms": m("rms"), "p99": m("p99"), "stride_time": st, "regularity": m("regularity"),
            "cadence": 120.0 / st if np.isfinite(st) and st > 0 else np.nan, "walk_s": m("walk_s"), "n_sides": len(r)}

cache = C.TABLE_DIR / "T17_between_session_features.csv"
if cache.exists() and not args.recompute:
    F = pd.read_csv(cache)
else:
    ids = sorted({m.group(1) for p in ROOT.glob("*_SelfPace.csv") if (m := re.match(r"^([A-Za-z]+\d+)s[12]_SelfPace\.csv$", p.name))})
    rows = []
    for i, pid in enumerate(ids, 1):
        p1, p2 = ROOT / f"{pid}s1_SelfPace.csv", ROOT / f"{pid}s2_SelfPace.csv"
        if not (p1.exists() and p2.exists()):
            print(f"  skip {pid}: needs both sessions"); continue
        try: a, b = session_features(p1), session_features(p2)
        except Exception as e: print(f"  WARNING {pid}: {type(e).__name__}: {e}"); continue
        if a is None or b is None: print(f"  skip {pid}: no usable walking segments"); continue
        rows.append({"participant_id": pid, **{f"{k}_s1": v for k, v in a.items()}, **{f"{k}_s2": v for k, v in b.items()}})
        if i % 10 == 0: print(f"  features {i}/{len(ids)}")
    F = pd.DataFrame(rows); F.to_csv(cache, index=False, encoding="utf-8-sig")
say(f"Participants with usable SelfPace recordings in both sessions: {len(F)}")

# ------------------------------------------------------------------ optional clinical info
G = F.copy()
if args.clinical is None:
    hits = [p for p in ROOT.rglob("*.csv") if "Longitudinal" in p.name and "Clinical" in p.name]
    args.clinical = hits[0] if hits else None
on_on = pd.Series(False, index=G.index)
if args.clinical is not None and args.clinical.exists():
    cl = pd.read_csv(args.clinical, header=1)
    cl = cl[cl["Subject ID"].astype(str).str.match(r"^[A-Za-z]+\d+s[12]$")].copy()
    cl["pid"] = cl["Subject ID"].str.replace(r"s[12]$", "", regex=True); cl["sess"] = cl["Subject ID"].str[-1]
    state = cl.set_index(["pid", "sess"])["3b"].astype(str).str.strip().str.upper()
    days = cl[cl.sess == "2"].set_index("pid")["Days since previous session"]
    G["days"] = pd.to_numeric(G.participant_id.map(days), errors="coerce")
    on = lambda p, s: str(state.get((p, s), "")).startswith("ON")
    G["on_s1"] = [on(p, "1") for p in G.participant_id]; G["on_s2"] = [on(p, "2") for p in G.participant_id]
    on_on = G.on_s1 & G.on_s2
    say(f"Clinical file used: {args.clinical.name}; ON in both sessions: {int(on_on.sum())}; "
        f"interval available for {int(G.days.notna().sum())}, median {G.days.median():.0f} days")
else:
    say("No clinical file found: ON/ON subset skipped (use --clinical to add it)")

# ------------------------------------------------------------------ reliability statistics
def icc(a, b, kind="2,1"):
    X = np.column_stack([a, b]).astype(float); n, k = X.shape; gm = X.mean()
    rm, cm = X.mean(1), X.mean(0)
    msr = k * ((rm - gm) ** 2).sum() / (n - 1); msc = n * ((cm - gm) ** 2).sum() / (k - 1)
    mse = ((X - rm[:, None] - cm[None, :] + gm) ** 2).sum() / ((n - 1) * (k - 1))
    if kind == "3,1": return float((msr - mse) / (msr + (k - 1) * mse))
    return float((msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n))

FEATS = {"rms": "RMS angular velocity (rad/s)", "p99": "Peak angular velocity p99 (rad/s)",
         "stride_time": "Stride time (s)", "regularity": "Stride regularity", "cadence": "Cadence (steps/min)"}
B = max(500, args.n_boot); rows = []
for subset, mask in (("All pairs", pd.Series(True, index=G.index)), ("ON medication in both sessions", on_on)):
    if subset != "All pairs" and mask.sum() < 8: continue
    for f, lab in FEATS.items():
        d = G.loc[mask, [f"{f}_s1", f"{f}_s2"]].dropna(); n = len(d)
        if n < 8: continue
        a, b = d.iloc[:, 0].to_numpy(float), d.iloc[:, 1].to_numpy(float)
        bs = []
        for _ in range(B):
            i = rng.integers(0, n, n)
            try: bs.append([icc(a[i], b[i]), icc(a[i], b[i], "3,1")])
            except Exception: pass
        bs = np.array(bs); bs = bs[np.isfinite(bs).all(1)]
        diff = b - a; sd_d = diff.std(ddof=1); sem = sd_d / np.sqrt(2)
        rows.append({"subset": subset, "feature": lab, "n": n, "mean_s1": a.mean(), "mean_s2": b.mean(),
                     "mean_change": diff.mean(), "sd_change": sd_d, "wilcoxon_p": stats.wilcoxon(a, b).pvalue,
                     "ICC21": icc(a, b), "ICC21_lo": np.percentile(bs[:, 0], 2.5), "ICC21_hi": np.percentile(bs[:, 0], 97.5),
                     "ICC31": icc(a, b, "3,1"), "ICC31_lo": np.percentile(bs[:, 1], 2.5), "ICC31_hi": np.percentile(bs[:, 1], 97.5),
                     "spearman_rho": stats.spearmanr(a, b)[0], "SEM": sem, "MDC95": 1.96 * np.sqrt(2) * sem})
R = pd.DataFrame(rows); R.to_csv(C.TABLE_DIR / "T18_between_session_reliability.csv", index=False, encoding="utf-8-sig")
pd.set_option("display.width", 250); pd.set_option("display.float_format", "{:.3f}".format)
say(R.to_string(index=False))
if "days" in G and G.days.notna().any():
    pd.DataFrame([{"n_pairs": len(G), "n_interval": int(G.days.notna().sum()), "days_median": float(G.days.median()),
                   "days_min": float(G.days.min()), "days_max": float(G.days.max()), "n_on_on": int(on_on.sum())}]
                 ).to_csv(C.TABLE_DIR / "T18b_between_session_interval.csv", index=False, encoding="utf-8-sig")
if "days" in G:
    for f in ("rms", "p99", "stride_time"):
        d = G[[f"{f}_s1", f"{f}_s2", "days"]].dropna()
        if len(d) > 8: say(f"|change| in {f} vs days between sessions: Spearman rho = {stats.spearmanr(abs(d.iloc[:,1]-d.iloc[:,0]), d.days)[0]:.2f} (n={len(d)})")

fig, axes = plt.subplots(2, 2, figsize=(8, 7.4))
ax = axes.ravel()
for k, f in enumerate(("rms", "p99", "stride_time", "regularity")):
    d = G[[f"{f}_s1", f"{f}_s2"]].dropna(); a, b = d.iloc[:, 0], d.iloc[:, 1]
    ax[k].scatter(a, b, s=16, alpha=.75, c="#4f81bd"); lim = [min(a.min(), b.min()), max(a.max(), b.max())]
    ax[k].plot(lim, lim, "k--", lw=.8); ax[k].set(xlabel="Session 1", ylabel="Session 2", title=f"{FEATS[f]}\nICC(2,1) = {icc(a, b):.2f}, n={len(d)}")
    ax[k].title.set_fontsize(9)
fig.tight_layout(); fig.savefig(C.FIG_DIR / "F9_between_session.png", dpi=FIG_DPI)
(C.OUT_DIR / "between_session_summary.txt").write_text("\n".join(SUMMARY), encoding="utf-8")
