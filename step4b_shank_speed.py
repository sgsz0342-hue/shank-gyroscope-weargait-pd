"""STEP 4B - supervisor item 1: gait speed estimated from the shank gyroscope, validated against the walkway,
then used to re-test the amplitude / MDS-UPDRS item 3.10 association in the FULL PD sample.

Needs the raw SelfPace sensor files (like step3 part D) + the participant-level CSV from step1.
Run:  python step4b_shank_speed.py [--data-root "<folder>"] [--n-boot 2000] [--recompute]

Stride-level features (per side, then L/R averaged).  Sagittal shank angular velocity w(t) = dominant gyro axis
(same rule as step1), low-passed 12 Hz, sign set so the mid-swing peak is positive.
  * mid-swing peaks = local maxima of w >= 0.5 * (segment 95th pct), >= 0.6 x autocorrelation stride time apart
  * shank angle per stride = integral of w between consecutive mid-swing peaks, with the net angle change forced to
    zero (a cyclic-gait assumption that removes gyro drift)  -> stride ROM (rad)
  * stride time = peak-to-peak interval (also reported: step1's autocorrelation stride time)
Speed models (all fitted ONLY on participants that have both sensor and walkway data, evaluated out-of-fold):
  M1 pendulum : v = a + b * (0.53*H*ROM)/T         [H = height; 0.53*H = standard leg-length proxy; ROM/T from the shank]
  M2 amplitude: v = a + b1*RMS + b2*cadence + b3*H
  M3 combined : v = a + b1*(0.53*H*ROM)/T + b2*RMS + b3*cadence + b4*H
Validation: repeated 10-fold CV in the participants with walkway speed (r, ICC(2,1), bias, 95% limits, MAE, MAPE).
Out-of-fold predictions are used for those participants; the model fitted on all of them is used for the rest.
Then: partial Spearman rho(amplitude, item 3.10 | age, sex, site) without vs with estimated speed (all PD with item 3.10).
CAUTION (state it in the paper): speed estimated from amplitude shares signal with amplitude, so adjusting for it is a
conservative / over-adjusted test, not a clean mediation analysis.
Outputs: outputs/tables/T14_shank_speed_features.csv, T15_shank_speed_validation.csv, T16_speed_adjusted_full_PD.csv,
         outputs/figures/F8_shank_speed_validation.png, shank_speed_summary.txt
"""
from __future__ import annotations
import re, warnings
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
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--recompute", action="store_true")
args = C.parse_args("Shank-based gait speed (supervisor item 1)", _extra)
rng = np.random.default_rng(SEED)

# ----------------------------------------------------------------- stride extraction
def strides_from_signal(w: np.ndarray, fs: float, stride_time_hint: float):
    """w: sagittal angular velocity (rad/s) of ONE walking segment, sign arbitrary. Returns list of (ROM, T, peak)."""
    sos = butter(4, min(12.0, 0.4 * fs), btype="low", fs=fs, output="sos")
    w = sosfiltfilt(sos, w)
    if abs(w.max()) < abs(w.min()):
        w = -w                                              # mid-swing peak positive
    thr = 0.5 * np.percentile(w, 95)
    if thr <= 0:
        return []
    pk, _ = find_peaks(w, height=thr, distance=max(1, int(0.6 * stride_time_hint * fs)))
    out = []
    for i0, i1 in zip(pk[:-1], pk[1:]):
        T = (i1 - i0) / fs
        if not (0.6 <= T <= 2.5):
            continue
        seg = w[i0:i1 + 1]
        ang = np.concatenate([[0.0], np.cumsum((seg[1:] + seg[:-1]) / 2 / fs)])
        ang -= np.linspace(0, ang[-1], len(ang))            # cyclic-gait drift removal
        out.append((float(ang.max() - ang.min()), float(T), float(w[i0:i1 + 1].max())))
    return out

def side_strides(path, loc):
    header = list(pd.read_csv(path, nrows=0).columns)
    pat = re.compile(rf"^{re.escape(loc)}_?Gyr_?[XYZ]$", re.IGNORECASE)
    gcols = sorted([c for c in header if pat.match(c)], key=lambda c: c[-1].upper())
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
    axis = int(np.argmax(np.var(np.vstack([g[a:b + 1] for a, b in segs]), axis=0)))   # same rule as step1
    sos_bp = butter(3, [0.5, min(5.0, 0.4 * fs)], btype="band", fs=fs, output="sos")
    allst = []
    for a, b in segs:
        s = g[a:b + 1, axis]; x = sosfiltfilt(sos_bp, s) - sosfiltfilt(sos_bp, s).mean(); n = len(x)
        lo, hi = int(LAG[0] * fs), int(LAG[1] * fs)
        if n < hi + int(fs):
            continue
        ac = np.correlate(x, x, mode="full")[n - 1:]; ac = ac / ac[0] if ac[0] > 0 else ac
        seg = np.clip(ac / (1 - np.arange(n) / n), -1, 1)[lo:hi + 1]; pk, _ = find_peaks(seg)
        if len(pk) == 0:
            continue
        T0 = (lo + int(next(i for i in pk if seg[i] >= 0.85 * seg[pk].max()))) / fs
        allst += strides_from_signal(s, fs, T0)
    if len(allst) < 5:
        return None
    a = np.array(allst)
    return {"rom": float(np.median(a[:, 0])), "T": float(np.median(a[:, 1])), "peak": float(np.median(a[:, 2])),
            "n": len(a)}

def build_features(root) -> pd.DataFrame:
    index = {}
    for p in root.rglob("*.csv"):
        if C.WORK_DIR in p.parents: continue
        m = re.match(r"^([^_]+)_SelfPace$", p.stem, re.IGNORECASE)
        if m: index.setdefault(C.clean_id(m.group(1)), p)
    rows = []; ids = ds.participant_id.tolist()
    for i, pid in enumerate(ids, 1):
        if i % 20 == 0 or i == len(ids): print(f"  stride features {i}/{len(ids)}")
        if pid not in index: continue
        r = []
        for loc in LOCS:
            try: r.append(side_strides(index[pid], loc))
            except Exception as e: print(f"  WARNING {pid} {loc}: {e}"); r.append(None)
        ok = [q for q in r if q]
        if not ok: continue
        rows.append({"participant_id": pid, "n_strides": sum(q["n"] for q in ok),
                     "rom_rad": np.mean([q["rom"] for q in ok]), "stride_time_pp_s": np.mean([q["T"] for q in ok]),
                     "peak_w_rad_s": np.mean([q["peak"] for q in ok])})
    out = pd.DataFrame(rows); out.to_csv(C.TABLE_DIR / "T14_shank_speed_features.csv", index=False, encoding="utf-8-sig")
    return out

# ----------------------------------------------------------------- statistics helpers
def icc21(a, b):
    X = np.column_stack([a, b]).astype(float); n, k = X.shape; gm = X.mean()
    rm, cm = X.mean(1), X.mean(0)
    msr = k * ((rm - gm) ** 2).sum() / (n - 1); msc = n * ((cm - gm) ** 2).sum() / (k - 1)
    mse = ((X - rm[:, None] - cm[None, :] + gm) ** 2).sum() / ((n - 1) * (k - 1))
    return float((msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n))

def ols_fit(X, y):
    A = np.column_stack([np.ones(len(X)), X]); return np.linalg.lstsq(A, y, rcond=None)[0]
def ols_pred(b, X): return np.column_stack([np.ones(len(X)), X]) @ b

def rank_partial(x, y, Z):
    R = np.column_stack([stats.rankdata(c) for c in np.column_stack([x, y, Z]).T])
    D = np.column_stack([np.ones(len(R)), R[:, 2:]]); res = lambda v: v - D @ np.linalg.lstsq(D, v, rcond=None)[0]
    return float(np.corrcoef(res(R[:, 0]), res(R[:, 1]))[0, 1])

# ----------------------------------------------------------------- main
if not C.DATASET_CSV.exists(): raise SystemExit(f"Run step1 first (missing {C.DATASET_CSV})")
ds = pd.read_csv(C.DATASET_CSV)
SITE = "shank"
cache = C.TABLE_DIR / "T14_shank_speed_features.csv"
feat = pd.read_csv(cache) if cache.exists() and not args.recompute else build_features(C.find_data_root(args.data_root))
d = ds.merge(feat, on="participant_id", how="left")
d["site_va"] = d.site.isin(["WPD", "WHC"]).astype(int); d["is_pd"] = (d.group == "PD").astype(int)
H = d.height_cm / 100.0
d["leg_rom_over_T"] = 0.53 * H * 100 * d.rom_rad / d.stride_time_pp_s            # cm/s (pendulum proxy)
RMS, CAD = "shank_mean_gyr_rms_sp", "shank_cadence_spm_sp"
MODELS = {"M1 pendulum (leg x ROM / T)": ["leg_rom_over_T"],
          "M2 amplitude + cadence + height": [RMS, CAD, "height_cm"],
          "M3 combined": ["leg_rom_over_T", RMS, CAD, "height_cm"]}
REF = "velocity_cm_s_sp"
cal = d.dropna(subset=[REF, RMS, CAD, "height_cm", "leg_rom_over_T"]).reset_index(drop=True)
say(f"Calibration/validation set: n={len(cal)} (PD {int(cal.is_pd.sum())}, controls {int((1-cal.is_pd).sum())}); "
    f"features available for {d.leg_rom_over_T.notna().sum()} of {len(d)} participants")

def cv_predict(X, y, reps=20, folds=10):
    P = np.zeros((reps, len(y)))
    for r in range(reps):
        idx = np.random.default_rng(SEED + r).permutation(len(y))
        for f in np.array_split(idx, folds):
            tr = np.setdiff1d(idx, f); b = ols_fit(X[tr], y[tr]); P[r, f] = ols_pred(b, X[f])
    return P.mean(0)                                    # average of out-of-fold predictions across repeats

rows, oof, final = [], {}, {}
y = cal[REF].to_numpy(float)
for name, cols in MODELS.items():
    X = cal[cols].to_numpy(float); p = cv_predict(X, y); oof[name] = p
    final[name] = ols_fit(X, y); e = p - y; sd = e.std(ddof=1)
    for grp, m in (("all", np.ones(len(y), bool)), ("PD", cal.is_pd.to_numpy() == 1), ("Control", cal.is_pd.to_numpy() == 0)):
        rows.append({"model": name, "subset": grp, "n": int(m.sum()), "pearson_r": np.corrcoef(p[m], y[m])[0, 1],
                     "spearman_rho": stats.spearmanr(p[m], y[m])[0], "ICC21": icc21(p[m], y[m]),
                     "bias_cm_s": e[m].mean(), "loa_low": e[m].mean() - 1.96 * e[m].std(ddof=1),
                     "loa_high": e[m].mean() + 1.96 * e[m].std(ddof=1), "MAE_cm_s": np.abs(e[m]).mean(),
                     "MAPE_pct": 100 * np.mean(np.abs(e[m]) / y[m])})
V = pd.DataFrame(rows); V.to_csv(C.TABLE_DIR / "T15_shank_speed_validation.csv", index=False, encoding="utf-8-sig")
pd.set_option("display.width", 220); pd.set_option("display.float_format", "{:.3f}".format)
say(V.to_string(index=False))

# --- estimated speed for everyone, one column per model
for name, cols in MODELS.items():
    ok = d[cols].notna().all(axis=1); col = "speed_est_" + name[:2]
    d[col] = np.nan
    d.loc[ok, col] = ols_pred(final[name], d.loc[ok, cols].to_numpy(float))
    oofmap = dict(zip(cal.participant_id, oof[name])); m_in = d.participant_id.isin(oofmap)
    d.loc[m_in, col] = d.loc[m_in, "participant_id"].map(oofmap)                # out-of-fold where walkway exists
    say(f"{name}: estimated speed for {d[col].notna().sum()} participants (out-of-fold for {int(m_in.sum())}; final model for the rest)")
PRIMARY = "M1"    # pre-specified: the pendulum model is the least amplitude-circular, so it is the primary adjustment

# --- full-PD re-test of the association with MDS-UPDRS
COV = ["age_years", "sex_male", "site_va"]
B = max(500, args.n_boot); out = []
pdd = d[d.is_pd == 1]
for mk in ("M1", "M2", "M3"):
  sp = "speed_est_" + mk
  for xv, lab in ((RMS, "Angular velocity RMS"), ("shank_mean_gyr_p99_sp", "Peak angular velocity p99")):
    for sc in ("updrs3_gait_item_3_10", "updrs3_gait_posture_sum", "hoehn_yahr"):
        s = pdd[[xv, sc, sp] + COV].dropna()
        if len(s) < 20: continue
        x, yy = s[xv].to_numpy(float), s[sc].to_numpy(float)
        Z0, Z1 = s[COV].to_numpy(float), s[COV + [sp]].to_numpy(float)
        r0, r1 = rank_partial(x, yy, Z0), rank_partial(x, yy, Z1)
        bs = []
        for _ in range(B):
            i = rng.integers(0, len(s), len(s))
            try: bs.append([rank_partial(x[i], yy[i], Z0[i]), rank_partial(x[i], yy[i], Z1[i])])
            except Exception: pass
        bs = np.array(bs); bs = bs[np.isfinite(bs).all(1)]; dif = bs[:, 1] - bs[:, 0]
        dof = len(s) - 2 - Z1.shape[1]; p1 = 2 * stats.t.sf(abs(r1 * np.sqrt(dof / (1 - r1 ** 2))), dof)
        out.append({"speed_model": mk, "primary": mk == PRIMARY, "amplitude": lab, "score": sc, "n": len(s),
                    "rho_no_speed": r0, "rho_est_speed_adj": r1,
                    "ci_low": np.percentile(bs[:, 1], 2.5), "ci_high": np.percentile(bs[:, 1], 97.5),
                    "p_adj": p1, "change": r1 - r0, "change_ci_low": np.percentile(dif, 2.5),
                    "change_ci_high": np.percentile(dif, 97.5),
                    "spearman_est_speed_vs_amplitude": stats.spearmanr(s[sp], s[xv])[0]})
T = pd.DataFrame(out); T.to_csv(C.TABLE_DIR / "T16_speed_adjusted_full_PD.csv", index=False, encoding="utf-8-sig")
say("\nBefore/after adjustment for shank-estimated speed (all PD). M1 = primary; M2/M3 use amplitude to estimate speed, "
    "so adjusting for them is over-adjustment by construction:"); say(T.to_string(index=False))
best = next(m for m in MODELS if m.startswith(PRIMARY))

fig, ax = plt.subplots(1, 2, figsize=(9, 4)); p = oof[best]
for g, c in ((1, "#c0504d"), (0, "#4f81bd")):
    m = cal.is_pd.to_numpy() == g; ax[0].scatter(y[m], p[m], s=16, alpha=.7, c=c, label="PD" if g else "Control")
lim = [min(y.min(), p.min()), max(y.max(), p.max())]; ax[0].plot(lim, lim, "k--", lw=.8)
ax[0].set(xlabel="Walkway speed (cm/s)", ylabel="Shank-estimated speed, out-of-fold (cm/s)", title=best); ax[0].legend(fontsize=8)
mean, diff = (p + y) / 2, p - y; ax[1].scatter(mean, diff, s=16, alpha=.7, c="grey")
for v, ls in ((diff.mean(), "-"), (diff.mean() + 1.96 * diff.std(ddof=1), "--"), (diff.mean() - 1.96 * diff.std(ddof=1), "--")):
    ax[1].axhline(v, ls=ls, c="k", lw=.9)
ax[1].set(xlabel="Mean of methods (cm/s)", ylabel="Estimated - walkway (cm/s)", title="Bland-Altman")
fig.tight_layout(); fig.savefig(C.FIG_DIR / "F8_shank_speed_validation.png", dpi=FIG_DPI)
(C.OUT_DIR / "shank_speed_summary.txt").write_text("\n".join(SUMMARY), encoding="utf-8")
