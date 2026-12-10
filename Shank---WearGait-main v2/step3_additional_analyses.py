"""STEP 3 (ADDITIONAL WORK, OPTIONAL) - robustness analyses that would strengthen the manuscript.

This script does NOT change step1/step2 or the current manuscript numbers.  It only adds checks
that a reviewer is likely to ask for.  Run it after step1 and step2 (it reads the same participant-
level file made by step1).  All p-values are exploratory.  Nothing here uses new data.

  A  Walking-speed adjustment (PD only).  Does the IMU amplitude / MDS-UPDRS association survive
     adjustment for walkway gait speed?  The same participants are used with and without speed, so the
     two estimates are directly comparable.  Bootstrap 95% CIs.
  B  Specificity.  Is the association with item 3.10 (gait) really stronger than with the rest of the
     motor exam (total III, and total III minus item 3.10)?  Paired bootstrap of the difference in
     absolute partial correlations on the same participants.
  C  Agreement of IMU stride time / cadence with the walkway, reported separately for PD and controls
     (bias, limits of agreement, MAE, proportional bias) and tested between groups.
  D  Split-half reliability of the IMU features, using the walking segments (>= 5 s) inside the
     self-paced file: odd vs even segments, and first half vs second half.  ICC(2,1), Spearman
     correlation and Spearman-Brown step-up.  Needs the raw sensor files (re-reads them; cached).

Needs: pandas numpy scipy matplotlib   (same as step2)
Run:   python step3_additional_analyses.py                (optional: --data-root "<folder>")
       --n-boot 2000   number of bootstrap resamples (default 2000)
       --recompute     ignore the split-half cache and re-read the sensor files
       --skip-splithalf  run A-C only (no raw sensor files needed)
Outputs (MyWork/outputs/tables and figures):
       T6_speed_adjusted_associations.csv, T7_specificity_item310_vs_other_scores.csv,
       T8_agreement_by_group.csv, T8b_agreement_group_tests.csv, T9_split_half_reliability.csv,
       splithalf_features_cache.csv, F6_agreement_by_group.png, F7_split_half.png,
       additional_analyses_summary.txt
"""
from __future__ import annotations

import re
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.signal import butter, find_peaks, sosfiltfilt

import common as C

warnings.filterwarnings("ignore")
FIG_DPI = 400
SEED = 20261020


def _extra(p):
    p.add_argument("--n-boot", type=int, default=2000, help="bootstrap resamples (default 2000)")
    p.add_argument("--recompute", action="store_true", help="ignore the split-half cache")
    p.add_argument("--skip-splithalf", action="store_true", help="skip part D (no raw files needed)")


args = C.parse_args("Additional robustness analyses (optional)", _extra)
B = max(200, int(args.n_boot))
rng = np.random.default_rng(SEED)

if not C.DATASET_CSV.exists():
    raise SystemExit(f"Run step1_build_dataset.py first (missing {C.DATASET_CSV})")
ds = pd.read_csv(C.DATASET_CSV)
SITE = next((c.split("_mean_gyr_p99_sp")[0] for c in ds.columns if c.endswith("_mean_gyr_p99_sp")), "shank")
PD, CO = "PD", "Control"
ds["is_pd"] = (ds["group"] == PD).astype(int)
ds["site_va"] = ds["site"].isin(["WPD", "WHC"]).astype(int)
if {"updrs3_total", "updrs3_gait_item_3_10"} <= set(ds.columns):
    ds["updrs3_nongait"] = ds["updrs3_total"] - ds["updrs3_gait_item_3_10"]   # motor exam without item 3.10

SPEED = "velocity_cm_s_sp"
COVARS = ["age_years", "sex_male", "site_va"]          # same adjustment set as step2
IMU_MAIN = {f"{SITE}_mean_gyr_rms_sp": "Angular velocity RMS (rad/s)",
            f"{SITE}_mean_gyr_p99_sp": "Peak angular velocity, p99 (rad/s)"}
IMU_MAIN = {k: v for k, v in IMU_MAIN.items() if k in ds.columns}
SUMMARY: list[str] = []


def say(s: str = ""):
    print(s)
    SUMMARY.append(s)


# ------------------------------------------------------------------ statistical helpers
def _rank_cols(a: np.ndarray) -> np.ndarray:
    return np.column_stack([stats.rankdata(a[:, j]) for j in range(a.shape[1])])


def partial_rho(x, y, Z) -> float:
    """Spearman partial correlation of x and y given covariates Z (n x k): rank everything,
    regress the covariate ranks out of the x and y ranks, correlate the residuals (as in step2)."""
    Z = np.asarray(Z, float).reshape(len(x), -1)
    R = _rank_cols(np.column_stack([x, y, Z]))
    D = np.column_stack([np.ones(len(R)), R[:, 2:]])
    res = lambda v: v - D @ np.linalg.lstsq(D, v, rcond=None)[0]
    rx, ry = res(R[:, 0]), res(R[:, 1])
    if rx.std() == 0 or ry.std() == 0:
        return np.nan
    return float(np.corrcoef(rx, ry)[0, 1])


def rho_pvalue(rho: float, n: int, k: int) -> float:
    dof = n - 2 - k
    if dof < 1 or not np.isfinite(rho):
        return np.nan
    t = rho * np.sqrt(dof / max(1e-12, 1 - rho ** 2))
    return float(2 * stats.t.sf(abs(t), dof))


def bootstrap(fn, n: int, B: int = B) -> np.ndarray:
    """Percentile-bootstrap helper. fn(idx) returns a 1-D array; returns the valid replicates (B' x m)."""
    out = []
    for _ in range(B):
        idx = rng.integers(0, n, n)
        try:
            v = np.atleast_1d(np.asarray(fn(idx), float))
        except Exception:
            continue
        if np.isfinite(v).all():
            out.append(v)
    return np.array(out) if len(out) >= 0.5 * B else np.full((1, 1), np.nan)


def ci(col: np.ndarray) -> tuple[float, float]:
    col = col[np.isfinite(col)]
    return (float(np.percentile(col, 2.5)), float(np.percentile(col, 97.5))) if len(col) > 20 else (np.nan, np.nan)


def boot_p(diffs: np.ndarray) -> float:
    """Two-sided bootstrap p-value for 'difference = 0'."""
    d = diffs[np.isfinite(diffs)]
    if len(d) < 20:
        return np.nan
    return float(min(1.0, 2 * min(np.mean(d <= 0), np.mean(d >= 0))))


def icc_2_1(a: np.ndarray, b: np.ndarray) -> float:
    """ICC(2,1): two-way random effects, absolute agreement, single measurement (k = 2 halves)."""
    X = np.column_stack([a, b]).astype(float)
    n, k = X.shape
    gm = X.mean()
    rm, cm = X.mean(axis=1), X.mean(axis=0)
    msr = k * ((rm - gm) ** 2).sum() / (n - 1)
    msc = n * ((cm - gm) ** 2).sum() / (k - 1)
    sse = ((X - rm[:, None] - cm[None, :] + gm) ** 2).sum()
    mse = sse / ((n - 1) * (k - 1))
    den = msr + (k - 1) * mse + k * (msc - mse) / n
    return float((msr - mse) / den) if den > 0 else np.nan


# ================================================================== A  speed adjustment
def speed_adjustment() -> pd.DataFrame:
    pdd = ds[ds.group == PD]
    scores = {"updrs3_gait_item_3_10": "Item 3.10 gait", "updrs3_total": "MDS-UPDRS III total",
              "updrs3_gait_posture_sum": "Items 3.10-3.13"}
    rows = []
    if SPEED not in pdd.columns:
        return pd.DataFrame()
    for xv, xl in IMU_MAIN.items():
        for sc, scl in scores.items():
            if sc not in pdd.columns:
                continue
            full = pdd[[xv, sc] + COVARS].dropna()                      # reference: all PD, no speed
            d = pdd[[xv, sc] + COVARS + [SPEED]].dropna()               # PD with walkway speed
            if len(d) < 15 or len(full) < 15:
                continue
            x, y = d[xv].to_numpy(float), d[sc].to_numpy(float)
            Z0 = d[COVARS].to_numpy(float)
            Z1 = d[COVARS + [SPEED]].to_numpy(float)
            r0, r1 = partial_rho(x, y, Z0), partial_rho(x, y, Z1)

            def fn(idx):
                a = partial_rho(x[idx], y[idx], Z0[idx])
                b = partial_rho(x[idx], y[idx], Z1[idx])
                return [a, b, b - a]
            bs = bootstrap(fn, len(d))
            rf = partial_rho(full[xv].to_numpy(float), full[sc].to_numpy(float), full[COVARS].to_numpy(float))
            rows.append({
                "imu_outcome": xl, "clinical_score": scl, "score_var": sc, "n_with_speed": len(d),
                "rho_no_speed_same_n": r0, "ci_low_no_speed": ci(bs[:, 0])[0], "ci_high_no_speed": ci(bs[:, 0])[1],
                "rho_speed_adjusted": r1, "ci_low_speed_adj": ci(bs[:, 1])[0], "ci_high_speed_adj": ci(bs[:, 1])[1],
                "p_speed_adjusted": rho_pvalue(r1, len(d), len(COVARS) + 1),
                "change_in_rho": r1 - r0, "ci_low_change": ci(bs[:, 2])[0], "ci_high_change": ci(bs[:, 2])[1],
                "spearman_speed_vs_imu": stats.spearmanr(d[SPEED], d[xv])[0],
                "spearman_speed_vs_score": stats.spearmanr(d[SPEED], d[sc])[0],
                "n_full_pd": len(full), "rho_full_pd_no_speed": rf})
    t = pd.DataFrame(rows)
    if len(t):
        t["p_speed_adjusted_fdr"] = C.bh_fdr(t["p_speed_adjusted"].to_numpy())
    t.to_csv(C.TABLE_DIR / "T6_speed_adjusted_associations.csv", index=False, encoding="utf-8-sig")
    return t


# ================================================================== B  specificity of item 3.10
def specificity() -> pd.DataFrame:
    pdd = ds[ds.group == PD]
    comps = [("updrs3_gait_item_3_10", "updrs3_total", "Item 3.10 vs MDS-UPDRS III total"),
             ("updrs3_gait_item_3_10", "updrs3_nongait", "Item 3.10 vs motor exam without item 3.10")]
    rows = []
    for xv, xl in IMU_MAIN.items():
        for a, b, lab in comps:
            if a not in pdd.columns or b not in pdd.columns:
                continue
            d = pdd[[xv, a, b] + COVARS].dropna()
            if len(d) < 15:
                continue
            x, ya, yb = (d[c].to_numpy(float) for c in (xv, a, b))
            Z = d[COVARS].to_numpy(float)
            ra, rb = partial_rho(x, ya, Z), partial_rho(x, yb, Z)

            def fn(idx):
                p, q = partial_rho(x[idx], ya[idx], Z[idx]), partial_rho(x[idx], yb[idx], Z[idx])
                return [p, q, abs(p) - abs(q)]
            bs = bootstrap(fn, len(d))
            lo, hi = ci(bs[:, 2])
            rows.append({"imu_outcome": xl, "comparison": lab, "n": len(d),
                         "partial_rho_item_3_10": ra, "partial_rho_other_score": rb,
                         "abs_diff_(3.10_minus_other)": abs(ra) - abs(rb),
                         "ci_low": lo, "ci_high": hi, "bootstrap_p": boot_p(bs[:, 2]),
                         "ci_excludes_zero": bool(np.isfinite(lo) and (lo > 0 or hi < 0))})
    t = pd.DataFrame(rows)
    t.to_csv(C.TABLE_DIR / "T7_specificity_item310_vs_other_scores.csv", index=False, encoding="utf-8-sig")
    return t


# ================================================================== C  agreement by group
PAIRS = [(f"{SITE}_mean_stride_time_s_sp", "stride_time_s_sp", "Stride time (s)"),
         (f"{SITE}_cadence_spm_sp", "cadence_spm_sp", "Cadence (steps/min)")]


def agreement_by_group() -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, tests = [], []
    fig, axes = plt.subplots(len(PAIRS), 2, figsize=(10, 4 * len(PAIRS)), squeeze=False)
    for k, (est, ref, lab) in enumerate(PAIRS):
        if est not in ds.columns or ref not in ds.columns:
            continue
        d = ds[["group", est, ref]].dropna()
        d = d.assign(diff=d[est] - d[ref], mean=(d[est] + d[ref]) / 2)
        for g, colr in ((CO, "tab:blue"), (PD, "tab:red")):
            s = d[d.group == g]
            if len(s) < 8:
                continue
            diff = s["diff"].to_numpy(float)
            bias, sd = diff.mean(), diff.std(ddof=1)
            bs = bootstrap(lambda idx: [diff[idx].mean(), np.abs(diff[idx]).mean()], len(s))
            slope = stats.linregress(s["mean"], s["diff"])
            rows.append({"measure": lab, "group": g, "n": len(s), "bias_imu_minus_walkway": bias,
                         "bias_ci_low": ci(bs[:, 0])[0], "bias_ci_high": ci(bs[:, 0])[1],
                         "sd_of_differences": sd, "loa_low": bias - 1.96 * sd, "loa_high": bias + 1.96 * sd,
                         "mae": np.abs(diff).mean(), "mae_ci_low": ci(bs[:, 1])[0], "mae_ci_high": ci(bs[:, 1])[1],
                         "mape_pct": float((np.abs(diff) / s[ref]).mean() * 100),
                         "proportional_bias_slope": slope.slope, "proportional_bias_p": slope.pvalue,
                         "pearson_r": stats.pearsonr(s[est], s[ref])[0],
                         "spearman_rho": stats.spearmanr(s[est], s[ref])[0]})
            ax = axes[k, 0]
            ax.scatter(s[ref], s[est], s=14, alpha=.6, c=colr, label=f"{g} (n={len(s)})")
            ax = axes[k, 1]
            ax.scatter(s["mean"], s["diff"], s=14, alpha=.6, c=colr, label=g)
            for y_, ls in ((bias, "-"), (bias + 1.96 * sd, "--"), (bias - 1.96 * sd, "--")):
                ax.axhline(y_, ls=ls, color=colr, lw=.9)
        a, b = d[d.group == PD]["diff"], d[d.group == CO]["diff"]
        if len(a) >= 8 and len(b) >= 8:
            tests.append({"measure": lab, "n_pd": len(a), "n_control": len(b),
                          "bias_pd": a.mean(), "bias_control": b.mean(),
                          "welch_p_bias_difference": stats.ttest_ind(a, b, equal_var=False).pvalue,
                          "levene_p_spread_difference": stats.levene(a, b).pvalue,
                          "mannwhitney_p_abs_error": stats.mannwhitneyu(a.abs(), b.abs()).pvalue})
        lim = [d[[est, ref]].min().min(), d[[est, ref]].max().max()]
        axes[k, 0].plot(lim, lim, "k--", lw=.8)
        axes[k, 0].set(xlabel=f"Walkway {lab}", ylabel=f"IMU {lab}")
        axes[k, 0].legend(fontsize=8)
        axes[k, 1].set(xlabel="Mean of methods", ylabel="IMU - walkway", title=f"Bland-Altman: {lab}")
        axes[k, 1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / "F6_agreement_by_group.png", dpi=FIG_DPI)
    plt.close(fig)
    t, tt = pd.DataFrame(rows), pd.DataFrame(tests)
    t.to_csv(C.TABLE_DIR / "T8_agreement_by_group.csv", index=False, encoding="utf-8-sig")
    tt.to_csv(C.TABLE_DIR / "T8b_agreement_group_tests.csv", index=False, encoding="utf-8-sig")
    return t, tt


# ================================================================== D  split-half reliability
# Feature extraction below MIRRORS step1_build_dataset.py (same filters, trimming, axis rule and
# autocorrelation peak rule) but keeps the walking segments separate so they can be split in halves.
SITES = {"shank": ("L_LatShank", "R_LatShank"), "ankle": ("L_Ankle", "R_Ankle"),
         "foot": ("L_DorsalFoot", "R_DorsalFoot"), "thigh": ("L_MidLatThigh", "R_MidLatThigh")}
MIN_SEG_S, TRIM_S, STRIDE_LAG_RANGE_S = 5.0, 0.5, (0.7, 2.0)


def segment_level(path, loc: str):
    header = list(pd.read_csv(path, nrows=0).columns)
    pat = re.compile(rf"^{re.escape(loc)}_?Gyr_?[XYZ]$", re.IGNORECASE)
    gcols = sorted([c for c in header if pat.match(c)], key=lambda c: c[-1].upper())
    if len(gcols) < 3 or "Time" not in header or "GeneralEvent" not in header:
        return None
    df = pd.read_csv(path, usecols=["Time", "GeneralEvent"] + gcols, low_memory=False)
    t = C.parse_time_seconds(df["Time"])
    dt = np.nanmedian(np.diff(t))
    if not np.isfinite(dt) or dt <= 0:
        return None
    fs = 1.0 / dt
    g = np.array(df[gcols].apply(pd.to_numeric, errors="coerce"), dtype=float)
    walk = np.array(df["GeneralEvent"].astype(str).str.strip().str.lower().eq("walk")) & np.isfinite(g).all(axis=1)
    segs = C.contiguous_segments(walk, int(MIN_SEG_S * fs))
    trim = int(TRIM_S * fs)
    segs = [(a + trim, b - trim) for a, b in segs if (b - a + 1) > 2 * trim + int(2 * fs)]
    if not segs:
        return None
    sos_lp = butter(4, min(12.0, 0.4 * fs), btype="low", fs=fs, output="sos")
    sos_bp = butter(3, [0.5, min(5.0, 0.4 * fs)], btype="band", fs=fs, output="sos")
    mags = [np.linalg.norm(sosfiltfilt(sos_lp, g[a:b + 1], axis=0), axis=1) for a, b in segs]
    axis = int(np.argmax(np.var(np.vstack([g[a:b + 1] for a, b in segs]), axis=0)))   # from ALL segments, as in step1
    lo, hi = int(STRIDE_LAG_RANGE_S[0] * fs), int(STRIDE_LAG_RANGE_S[1] * fs)
    rhythm = []
    for a, b in segs:
        s = sosfiltfilt(sos_bp, g[a:b + 1, axis])
        s = s - s.mean()
        n = len(s)
        if n < hi + int(fs):
            rhythm.append(None)
            continue
        ac = np.correlate(s, s, mode="full")[n - 1:]
        ac = ac / ac[0] if ac[0] > 0 else ac
        ac = np.clip(ac / (1.0 - np.arange(n) / n), -1, 1)
        seg = ac[lo:hi + 1]
        pk, _ = find_peaks(seg)
        if len(pk) == 0:
            rhythm.append(None)
            continue
        k = int(next(i for i in pk if seg[i] >= 0.85 * seg[pk].max()))
        rhythm.append((n, (lo + k) / fs, float(seg[k])))
    return {"mags": mags, "rhythm": rhythm}


def aggregate(info: dict, idx: list[int]) -> dict:
    allmag = np.concatenate([info["mags"][i] for i in idx])
    r = [info["rhythm"][i] for i in idx if info["rhythm"][i] is not None]
    out = {"rms": float(np.sqrt(np.mean(allmag ** 2))), "p99": float(np.percentile(allmag, 99)),
           "stride_time": np.nan, "regularity": np.nan}
    if r:
        w = np.array([q[0] for q in r], float)
        out["stride_time"] = float(np.average([q[1] for q in r], weights=w))
        out["regularity"] = float(np.average([q[2] for q in r], weights=w))
    return out


def halves(n: int) -> dict[str, tuple[list[int], list[int]]]:
    ix = list(range(n))
    cut = n - n // 2
    return {"oddeven": (ix[0::2], ix[1::2]), "firstsecond": (ix[:cut], ix[cut:])}


def build_split_half_features(root) -> pd.DataFrame:
    index = {}
    for p in root.rglob("*.csv"):
        if C.WORK_DIR in p.parents:
            continue
        m = re.match(r"^([^_]+)_SelfPace$", p.stem, re.IGNORECASE)
        if m:
            index.setdefault(C.clean_id(m.group(1)), p)
    rows = []
    ids = ds["participant_id"].tolist()
    for i, pid in enumerate(ids, 1):
        if i % 20 == 0 or i == len(ids):
            print(f"  split-half features {i}/{len(ids)}")
        if pid not in index:
            continue
        infos = []
        for loc in SITES[SITE]:
            try:
                infos.append(segment_level(index[pid], loc))
            except Exception as exc:
                print(f"  WARNING {pid} {loc}: {type(exc).__name__}: {exc}")
                infos.append(None)
        row = {"participant_id": pid, "n_segments_L": len(infos[0]["mags"]) if infos[0] else 0,
               "n_segments_R": len(infos[1]["mags"]) if infos[1] else 0}
        for scheme in ("oddeven", "firstsecond"):
            for half in (0, 1):
                feats = []
                for info in infos:
                    if info is None or len(info["mags"]) < 2:
                        continue
                    feats.append(aggregate(info, halves(len(info["mags"]))[scheme][half]))
                for f in ("rms", "p99", "stride_time", "regularity"):
                    v = [q[f] for q in feats if np.isfinite(q[f])]
                    row[f"{scheme}_{'AB'[half]}_{f}"] = float(np.mean(v)) if v else np.nan
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(C.TABLE_DIR / "splithalf_features_cache.csv", index=False, encoding="utf-8-sig")
    return out


def split_half_reliability() -> pd.DataFrame:
    cache = C.TABLE_DIR / "splithalf_features_cache.csv"
    if cache.exists() and not args.recompute:
        sh = pd.read_csv(cache)
        print(f"  using cached split-half features: {cache.name} (use --recompute to rebuild)")
    else:
        try:
            root = C.find_data_root(args.data_root)
        except SystemExit as exc:
            print(f"  Part D skipped - dataset folder not found ({exc}). Use --data-root or --skip-splithalf.")
            return pd.DataFrame()
        sh = build_split_half_features(root)
    sh = sh.merge(ds[["participant_id", "group"]], on="participant_id", how="left")
    names = {"rms": "Angular velocity RMS", "p99": "Peak angular velocity p99",
             "stride_time": "Stride time (autocorrelation)", "regularity": "Stride regularity"}
    rows = []
    for scheme, schl in (("oddeven", "odd vs even segments"), ("firstsecond", "first vs second half")):
        for f, fl in names.items():
            for grp in ("All", PD, CO):
                s = sh if grp == "All" else sh[sh.group == grp]
                d = s[[f"{scheme}_A_{f}", f"{scheme}_B_{f}"]].dropna()
                if len(d) < 10:
                    continue
                a, b = d.iloc[:, 0].to_numpy(float), d.iloc[:, 1].to_numpy(float)
                rho = stats.spearmanr(a, b)[0]
                bs = bootstrap(lambda idx: [icc_2_1(a[idx], b[idx])], len(d))
                rows.append({"split": schl, "feature": fl, "group": grp, "n": len(d),
                             "spearman_rho_halves": rho, "spearman_brown": 2 * rho / (1 + rho) if rho > -1 else np.nan,
                             "icc_2_1": icc_2_1(a, b), "icc_ci_low": ci(bs[:, 0])[0], "icc_ci_high": ci(bs[:, 0])[1],
                             "median_abs_diff_between_halves": float(np.median(np.abs(a - b)))})
    t = pd.DataFrame(rows)
    t.to_csv(C.TABLE_DIR / "T9_split_half_reliability.csv", index=False, encoding="utf-8-sig")
    seg_info = sh[["n_segments_L", "n_segments_R"]].describe().loc[["count", "min", "50%", "max"]]
    seg_info.to_csv(C.TABLE_DIR / "T9b_walking_segments_per_participant.csv", encoding="utf-8-sig")

    allr = t[(t.group == "All") & (t.split == "odd vs even segments")]
    if len(allr):
        fig, axes = plt.subplots(1, len(names), figsize=(4 * len(names), 3.8), squeeze=False)
        for ax, (f, fl) in zip(axes[0], names.items()):
            d = sh[["group", f"oddeven_A_{f}", f"oddeven_B_{f}"]].dropna()
            for g, colr in ((CO, "tab:blue"), (PD, "tab:red")):
                s = d[d.group == g]
                ax.scatter(s[f"oddeven_A_{f}"], s[f"oddeven_B_{f}"], s=12, alpha=.6, c=colr, label=g)
            if len(d):
                lim = [d.iloc[:, 1:].min().min(), d.iloc[:, 1:].max().max()]
                ax.plot(lim, lim, "k--", lw=.8)
            r = allr[allr.feature == fl]
            ttl = f"{fl}\nICC(2,1) = {r['icc_2_1'].iloc[0]:.2f}" if len(r) else fl
            ax.set_title(ttl, fontsize=9)
            ax.set_xlabel("Odd segments")
            ax.set_ylabel("Even segments")
        axes[0][0].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(C.FIG_DIR / "F7_split_half.png", dpi=FIG_DPI)
        plt.close(fig)
    return t


# ================================================================== run + plain-language summary
pd.set_option("display.width", 230)
pd.set_option("display.max_columns", 40)
f2 = lambda v: "n/a" if not np.isfinite(v) else f"{v:.2f}"
f3 = lambda v: "n/a" if not np.isfinite(v) else f"{v:.3f}"

say("ADDITIONAL ANALYSES - plain-language summary (numbers come straight from the tables)")
say(f"Sensor site: {SITE}.  Bootstrap resamples: {B}.  Seed: {SEED}.  All results exploratory.\n")

# ---- A
tA = speed_adjustment()
say("A. WALKING-SPEED ADJUSTMENT (PD only; covariates age, sex, site + walkway speed)")
if len(tA):
    for _, r in tA.iterrows():
        holds = bool(np.isfinite(r.ci_low_speed_adj) and (r.ci_high_speed_adj < 0 or r.ci_low_speed_adj > 0))
        say(f"  {r.imu_outcome} vs {r.clinical_score}: n={int(r.n_with_speed)}; rho without speed {f2(r.rho_no_speed_same_n)}, "
            f"with speed {f2(r.rho_speed_adjusted)} (95% CI {f2(r.ci_low_speed_adj)} to {f2(r.ci_high_speed_adj)}); "
            f"CI {'excludes' if holds else 'includes'} 0.")
    say("  -> If the speed-adjusted CI still excludes 0 and rho changes little, the association is not just a walking-speed effect.")
    say("     If it moves towards 0 and the CI includes 0, say so: the association may partly reflect speed (small n).")
else:
    say("  Not run: too few PD participants with walkway speed, or column missing.")

# ---- B
tB = specificity()
say("\nB. SPECIFICITY OF ITEM 3.10 (paired bootstrap of |rho(3.10)| - |rho(other score)|)")
if len(tB):
    for _, r in tB.iterrows():
        say(f"  {r.imu_outcome}, {r.comparison}: n={int(r.n)}; rho {f2(r.partial_rho_item_3_10)} vs {f2(r.partial_rho_other_score)}; "
            f"difference {f2(r['abs_diff_(3.10_minus_other)'])} (95% CI {f2(r.ci_low)} to {f2(r.ci_high)}; bootstrap p {f3(r.bootstrap_p)}).")
    say("  -> A CI that includes 0 means the data do NOT show that item 3.10 is more strongly related than the other score;")
    say("     in that case avoid wording such as 'specific to gait severity'.")
else:
    say("  Not run (score columns missing or n too small).")

# ---- C
tC, tCt = agreement_by_group()
say("\nC. IMU vs WALKWAY AGREEMENT BY GROUP")
if len(tC):
    for _, r in tC.iterrows():
        say(f"  {r.measure}, {r.group} (n={int(r.n)}): bias {f3(r.bias_imu_minus_walkway)} "
            f"(95% CI {f3(r.bias_ci_low)} to {f3(r.bias_ci_high)}), LoA {f3(r.loa_low)} to {f3(r.loa_high)}, MAE {f3(r.mae)}, "
            f"proportional-bias slope {f3(r.proportional_bias_slope)} (p {f3(r.proportional_bias_p)}).")
    for _, r in tCt.iterrows():
        say(f"  {r.measure}: bias difference PD vs control p={f3(r.welch_p_bias_difference)}; "
            f"spread difference p={f3(r.levene_p_spread_difference)}; absolute-error difference p={f3(r.mannwhitney_p_abs_error)}.")
else:
    say("  Not run (IMU or walkway stride-time/cadence columns missing).")

# ---- D
say("\nD. SPLIT-HALF RELIABILITY (walking segments within the self-paced file)")
if args.skip_splithalf:
    say("  Skipped (--skip-splithalf).")
    tD = pd.DataFrame()
else:
    tD = split_half_reliability()
    if len(tD):
        for _, r in tD[tD.group == "All"].iterrows():
            say(f"  {r.split}, {r.feature}: n={int(r.n)}; ICC(2,1) {f2(r.icc_2_1)} "
                f"(95% CI {f2(r.icc_ci_low)} to {f2(r.icc_ci_high)}); Spearman-Brown {f2(r.spearman_brown)}.")
        say("  -> Report these as reliability of the features from ~half the walking data; with only a few segments per person")
        say("     (see T9b) values are conservative estimates for the full-length measure.")
    else:
        say("  Not run (see messages above).")

say("\nFILES")
say(f"  Tables  -> {C.TABLE_DIR}  (T6, T7, T8, T8b, T9, T9b, splithalf_features_cache.csv)")
say(f"  Figures -> {C.FIG_DIR}  (F6_agreement_by_group.png, F7_split_half.png)")
(C.OUT_DIR / "additional_analyses_summary.txt").write_text("\n".join(SUMMARY), encoding="utf-8")
